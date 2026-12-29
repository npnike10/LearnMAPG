"""DAE temporal weighting for MAPPO, with a learned immediate reward ensemble."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from learners.ppo_learner import PPOLearner
from modules.rewards.dae import DAEReward


class DAETargetsMixin:
    """Apply Eq. 18's temporal weighting to each MAPPO target window."""

    def __init__(self, mac, scheme, logger, args):
        if not 0 <= args.dae_beta <= 1:
            raise ValueError("dae_beta must be in [0, 1].")
        super().__init__(mac, scheme, logger, args)

    def nstep_returns(self, rewards, mask, bootstrap_mask, values, nsteps):
        difference = self._difference_rewards(rewards)
        # Start with weight beta at every offset so the shared n-step code
        # handles all bootstraps and both endpoints use its summation order.
        beta = self.args.dae_beta
        blended = torch.lerp(rewards, difference, beta)
        targets = super().nstep_returns(blended, mask, bootstrap_mask, values, nsteps)

        # At offset k > 0 replace beta by beta**(k+1) in r + beta * (D - r).
        # Each slice aligns the same transition with a different target start.
        delta = torch.where(mask.bool(), difference - rewards, 0.0)
        length = rewards.size(1)
        for offset in range(1, min(nsteps, length)):
            adjustment = self.args.gamma**offset * (beta**(offset + 1) - beta)
            targets[:, :length - offset] += adjustment * delta[:, offset:]
        return targets


class DAEMAPPOLearner(DAETargetsMixin, PPOLearner):
    """Fit two recurrent reward models online using the critic's reward units."""

    chunk_length = 10

    def __init__(self, mac, scheme, logger, args):
        if (not args.common_reward or args.action_selector != "soft_policies"
                or not args.mask_before_softmax or "behavior_probs" not in scheme):
            raise ValueError("DAE-MAPPO requires a common reward and a recorded masked policy.")
        super().__init__(mac, scheme, logger, args)
        self.old_mac.read_collection_policy = True
        # Keep the actor/critic initialization and collection RNG paired with MAPPO.
        with torch.random.fork_rng(devices=[]):
            self.reward_models = nn.ModuleList(
                DAEReward(scheme["state"]["vshape"], args.n_agents, args.n_actions)
                for _ in range(2)
            )
        if args.use_cuda:
            self.reward_models.cuda()
        self.reward_optimizers = [
            torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
            for model in self.reward_models
        ]

    @torch.no_grad()
    def _prepare_rollout(self, batch, rewards, mask):
        # One fresh episode per row. No reward weights change during collection,
        # so causal replay from zero reproduces the rollout-time predictions.
        states = batch["state"][:, :-1]
        actions = batch["actions"][:, :-1, :, 0]
        policy = batch["behavior_probs"][:, :-1]
        episodes, time, agents = actions.shape
        width = min(time, self.chunk_length)
        predictions, starts = [], []
        for model in self.reward_models:
            hidden = states.new_zeros(1, episodes * agents, model.rnn.hidden_size)
            outputs, initial = [], []
            for t in range(0, time, width):
                initial.append(hidden.view(episodes, agents, -1))
                window = slice(t, t + width)
                output, hidden = model(states[:, window], actions[:, window], hidden)
                outputs.append(output)
            predictions.append(torch.cat(outputs, dim=1))
            starts.append(torch.stack(initial, dim=1).reshape(1, -1, model.rnn.hidden_size))

        # The predictions already estimate z(r) when PPO standardizes rewards.
        mean = torch.stack(predictions).mean(0)
        self._baseline = (policy * mean).sum(-1)

        def chunks(x):
            # Fold chunks into the batch, keeping short tails and masking padding.
            if time % width:
                x = F.pad(x, (0, 0, 0, width - time % width))
            return x.reshape(-1, width, x.size(-1))

        self._reward_batch = (chunks(states), chunks(actions), chunks(rewards), chunks(mask), starts)

    def _difference_rewards(self, rewards):
        return rewards - self._baseline

    def _fit_rewards(self):
        states, actions, labels, mask, starts = self._reward_batch
        for model, optimizer, hidden in zip(self.reward_models, self.reward_optimizers, starts, strict=True):
            predictions, _ = model(states, actions, hidden)
            taken = predictions.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            loss = 0.5 * ((taken - labels).square() * mask).sum() / mask.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            self._reward_losses.append(loss.detach())

    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask, bootstrap_mask):
        # PPO updates the running statistics once before entering the epoch loop.
        if self._reward_batch is None:
            self._prepare_rollout(batch, rewards, mask)
        result = super().train_critic_sequential(critic, target_critic, batch, rewards, mask, bootstrap_mask)
        # One independent update per model per PPO epoch. Reuse the frozen
        # baseline and the original recurrent chunk starts throughout.
        self._fit_rewards()
        return result

    def train(self, batch, t_env, episode_num):
        self._reward_batch = None
        self._reward_losses = []
        try:
            super().train(batch, t_env, episode_num)
            if self.log_stats_t == t_env:
                loss = torch.stack(self._reward_losses).mean().item()
                self.logger.log_stat("reward_loss", loss, t_env)
        finally:
            self._baseline = self._reward_batch = self._reward_losses = None

    def cuda(self):
        super().cuda()
        self.reward_models.cuda()

    def save_models(self, path):
        super().save_models(path)
        state = {
            "models": self.reward_models.state_dict(),
            "optimizers": [opt.state_dict() for opt in self.reward_optimizers],
            "target_critic": self.target_critic.state_dict(),
            "critic_training_steps": self.critic_training_steps,
            "last_target_update_step": self.last_target_update_step,
            "stats": {key: vars(getattr(self, key)) for key in ("rew_ms", "ret_ms") if hasattr(self, key)},
        }
        torch.save(state, Path(path) / "dae_mappo.th")

    def load_models(self, path):
        super().load_models(path)
        device = next(self.reward_models.parameters()).device
        state = torch.load(Path(path) / "dae_mappo.th", map_location=device, weights_only=True)
        if set(state["stats"]) != {key for key in ("rew_ms", "ret_ms") if hasattr(self, key)}:
            raise ValueError("DAE-MAPPO checkpoint and configuration use different normalization settings.")
        self.reward_models.load_state_dict(state["models"])
        for optimizer, saved in zip(self.reward_optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)
        for key, stats in state["stats"].items():
            vars(getattr(self, key)).update(stats)
        self.target_critic.load_state_dict(state["target_critic"])
        self.critic_training_steps = state["critic_training_steps"]
        self.last_target_update_step = state["last_target_update_step"]
        self.old_mac.load_state(self.mac)
