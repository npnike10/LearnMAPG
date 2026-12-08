"""Learned team reward control variates for the executed agent actions."""
from pathlib import Path

import torch
from torch import nn

from learners.ppo_learner import PPOLearner
from learners.marginal_mappo_learned import exact_marginals
from modules.rewards.dr_reinforceR_centralized_reward import CentralizedRewardNetwork


class SparseProductReward(nn.Module):
    """Sum of state-dependent products. Policy expectations factor over teammates."""
    def __init__(self, state_size, obs_size, agents, actions, rank=8):
        super().__init__()
        self.actions = actions
        self.rank = rank
        self.amount = nn.Sequential(nn.Linear(state_size, 128), nn.ReLU(), nn.Linear(128, rank))
        self.gates = nn.Sequential(nn.Linear(obs_size, 64), nn.ReLU(), nn.Linear(64, actions * rank))
        nn.init.zeros_(self.amount[-1].weight)
        nn.init.zeros_(self.amount[-1].bias)
        nn.init.constant_(self.gates[-1].bias, 2.)
        self.register_buffer("support", torch.zeros(agents, actions, dtype=torch.bool))

    @torch.no_grad()
    def observe_events(self, actions, raw):
        positive_or_negative = actions[raw != 0]
        if len(positive_or_negative):
            self.support.scatter_(1, positive_or_negative.T, True)

    def eligible(self, actions):
        return self.support.gather(1, actions.T).all(0)

    def components(self, states, obs):
        gates = self.gates(obs).reshape(len(obs), obs.size(1), self.actions, self.rank).sigmoid()
        return self.amount(states), gates * self.support[None, :, :, None]

    @staticmethod
    def selected(gates, actions):
        return gates.gather(2, actions[:, :, None, None].expand(-1, -1, 1, gates.size(-1))).squeeze(2)

    def joint(self, states, obs, actions):
        weights, gates = self.components(states, obs)
        return (weights * self.selected(gates, actions).prod(1)).sum(-1)

    def expectations(self, states, obs, actions, probs):
        weights, gates = self.components(states, obs)
        fixed = self.selected(gates, actions)
        avg = (probs[..., None] * gates).sum(2)
        one = torch.ones_like(avg[:, :1])
        left = torch.cat((one, avg[:, :-1].cumprod(1)), 1)
        right = torch.cat((avg[:, 1:].flip((1,)).cumprod(1).flip((1,)), one), 1)
        return (weights[:, None] * fixed * left * right).sum(-1), (weights * fixed.prod(1)).sum(-1)


class DenseReward(nn.Module):
    def __init__(self, scheme, args):
        super().__init__()
        self.net = CentralizedRewardNetwork(scheme, args)
        nn.init.zeros_(self.net.fc3.weight)
        nn.init.zeros_(self.net.fc3.bias)
        self.chunk = args.joint_batch_size

    def observe_events(self, actions, raw):
        pass

    def eligible(self, actions):
        return torch.ones(len(actions), dtype=torch.bool, device=actions.device)

    def joint(self, states, obs, actions):
        return self.net.joint_reward(states, actions)

    def expectations(self, states, obs, actions, probs):
        marginal = exact_marginals(self.net.joint_reward, states, actions, probs, self.chunk)
        return marginal, self.net.joint_reward(states, actions)


class ReplayBank:
    """FIFO ring within a reward stratum. Draw with a separate RNG from the policy."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.data = None

    def add(self, rows):
        count = len(rows[0])
        if not count:
            return
        if self.data is None:
            self.data = tuple(x.new_empty((self.capacity, *x.shape[1:])) for x in rows)
        keep = min(self.capacity, count)
        ids = (torch.arange(count-keep, count, device=rows[0].device) + self.cursor) % self.capacity
        for dest, src in zip(self.data, rows):
            dest[ids] = src[-keep:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def draw(self, count, generator):
        ids = torch.randint(self.size, (count,), device=self.data[0].device, generator=generator)
        return tuple(x[ids] for x in self.data)


MODES = {
    "marginal_mappo_learned_residual_mlp": ("dense", "residual"),
    "marginal_mappo_learned_residual_product": ("product", "residual"),
    "marginal_mappo_learned_adaptive_product": ("product", "adaptive"),
    "marginal_mappo_learned_pure_product": ("product", "pure"),
    "marginal_mappo_learned_pure_mlp_batch": ("dense", "pure"),
}


class OvernightMarginal(PPOLearner):
    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        if not (args.common_reward and args.action_selector == "soft_policies" and args.mask_before_softmax):
            raise ValueError("Recorded independent categorical behavior policies and a team reward are required")
        self.old_mac.read_collection_policy = True
        model, self.mode = MODES[args.name]
        with torch.random.fork_rng(devices=[]):
            self.predictor = (SparseProductReward(scheme["state"]["vshape"], scheme["obs"]["vshape"],
                                                  args.n_agents, args.n_actions) if model == "product"
                              else DenseReward(scheme, args)).to(args.device)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=args.lr_R)
        self.banks = (ReplayBank(16384), ReplayBank(16384))
        self.generator = torch.Generator(device=args.device).manual_seed(args.seed + 48017)
        self.masses = [0., 0.]
        self.covariance = 0.
        self.variance = 0.

    def fit(self, state, obs, actions, raw):
        self.predictor.observe_events(actions, raw)
        eligible = self.predictor.eligible(actions)
        rows = (state, obs, actions, raw)
        for i, selector in enumerate((eligible & (raw == 0), eligible & (raw != 0))):
            selected = tuple(x[selector] for x in rows)
            self.masses[i] = .99 * self.masses[i] + len(selected[0])
            self.banks[i].add(selected)
        if not all(b.size for b in self.banks):
            # The zero-initialized predictor is exact for the observed all-zero regime.
            return
        p = self.masses[1] / sum(self.masses)
        for _ in range(4):
            zero = self.banks[0].draw(64, self.generator)
            event = self.banks[1].draw(64, self.generator)
            x, o, a, y = (torch.cat(pair) for pair in zip(zero, event))
            sq = (self.predictor.joint(x, o, a) - y).square()
            loss = (1-p) * sq[:64].mean() + p * sq[64:].mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(), self.args.grad_norm_)
            self.optimizer.step()

    def prepare_agent_rewards(self, batch, rewards, mask, t_env):
        valid = mask[..., 0].bool() & batch["filled"][:, 1:, 0].bool()
        state = batch["state"][:, :-1][valid]
        obs = batch["obs"][:, :-1][valid]
        actions = batch["actions"][:, :-1, :, 0][valid]
        probs = batch["behavior_probs"][:, :-1][valid]
        raw = batch["reward"][:, :-1, 0][valid]
        result = rewards.clone()
        if not len(raw):
            return result
        with torch.no_grad():
            marginal, executed = self.predictor.expectations(state, obs, actions, probs)
            correction = marginal - executed[:, None]
            scale = self.rew_ms.var.sqrt() if self.args.standardise_rewards else 1.
            beta = min(1., max(0., self.covariance / max(self.variance, 1e-12))) if self.mode == "adaptive" else 1.
            if self.mode == "pure":
                mean = self.rew_ms.mean if self.args.standardise_rewards else 0.
                result[valid] = (marginal - mean) / scale
            else:
                result[valid] = rewards[valid] + beta * correction / scale
            # These observations may affect the next rollout's coefficient only.
            self.covariance = .98 * self.covariance - (raw[:, None] * correction).mean().item()
            self.variance = .98 * self.variance + correction.square().mean().item()
            if t_env - self.log_stats_t >= self.args.learner_log_interval:
                self.logger.log_stat("reward_correction_weight", beta, t_env)
                self.logger.log_stat("prefit_executed_reward_rmse", (executed-raw).square().mean().sqrt().item(), t_env)
                self.logger.log_stat("prefit_correction_rms", correction.square().mean().sqrt().item(), t_env)
                self.logger.log_stat("reward_event_buffer_size", self.banks[1].size, t_env)
        self.fit(state, obs, actions, raw)
        return result

    def save_models(self, path):
        super().save_models(path)
        torch.save(dict(reward=self.predictor.state_dict(), optimizer=self.optimizer.state_dict(),
                        target=self.target_critic.state_dict(), critic_steps=self.critic_training_steps,
                        last_target=self.last_target_update_step,
                        rew_ms=vars(self.rew_ms) if hasattr(self, "rew_ms") else None,
                        masses=self.masses, covariance=self.covariance, variance=self.variance,
                        generator=self.generator.get_state(),
                        banks=[(b.size, b.cursor, tuple(x[:b.size].clone() for x in b.data)
                                if b.data is not None else None) for b in self.banks]),
                   Path(path) / "overnight_reward.th")

    def load_models(self, path):
        super().load_models(path)
        d = torch.load(Path(path)/"overnight_reward.th", map_location=self.args.device, weights_only=True)
        self.predictor.load_state_dict(d["reward"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.target_critic.load_state_dict(d["target"])
        self.critic_training_steps, self.last_target_update_step = d["critic_steps"], d["last_target"]
        if d["rew_ms"] is not None:
            vars(self.rew_ms).update(d["rew_ms"])
        self.masses, self.covariance, self.variance = d["masses"], d["covariance"], d["variance"]
        self.generator.set_state(d["generator"].cpu())
        for bank, (size, cursor, data) in zip(self.banks, d["banks"]):
            if data is not None:
                bank.add(data)
            bank.size, bank.cursor = size, cursor
