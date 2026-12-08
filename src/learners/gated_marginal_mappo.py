"""Train the reward predictor throughout vanilla warm-up and both fork continuations."""
from pathlib import Path

import torch
from learners.marginal_gate import episode_scores, window_decision
from learners.marginal_mappo_learned import MarginalMAPPOLearnedLearner, exact_marginals


class GatedMarginalMAPPOLearner(MarginalMAPPOLearnedLearner):
    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        if not args.batch_size_run == args.buffer_size == args.batch_size:
            raise ValueError("Gate validation requires a single fresh rollout per update")
        if args.gate_window_episodes < 2 or not 0 < args.gate_tolerance < 1:
            raise ValueError("Invalid gate window or calibration tolerance")
        if args.gate_phase not in ("warmup", "vanilla", "marginal"):
            raise ValueError("Unknown gate phase")
        if args.gate_phase != "warmup" and not args.checkpoint_path:
            raise ValueError("A continuation requires the shared gate checkpoint")
        self.pending = torch.empty((0, 7), dtype=torch.float64)
        self.streak = 0
        self.open_step = None

    @torch.no_grad()
    def observe(self, batch, t_env):
        # Score before any fit or normalization update on this batch.
        valid = batch["filled"][:, 1:, 0].bool()
        states = batch["state"][:, :-1][valid]
        actions = batch["actions"][:, :-1, :, 0][valid]
        probs = batch["behavior_probs"][:, :-1][valid]
        m, b = exact_marginals(self.rewards.joint_reward, states, actions, probs,
                               self.args.joint_batch_size, return_baseline=True)
        if self.args.standardise_rewards:
            scale = self.rew_ms.var.sqrt()
            m = m * scale + self.rew_ms.mean
            b = b * scale + self.rew_ms.mean
        marg = m.new_zeros(*valid.shape, self.n_agents, dtype=torch.float64)
        base = marg.new_zeros(*valid.shape, 1)
        marg[valid] = m.double()
        base[valid] = b[:, None].double()
        rows = episode_scores(batch["reward"][:, :-1].double(), marg, base, valid[..., None])
        self.pending = torch.cat((self.pending, rows))
        n = self.args.gate_window_episodes
        while len(self.pending) >= n:
            passed, metrics = window_decision(self.pending[:n], self.args.gate_tolerance,
                                              self.args.gate_min_episodes)
            self.pending = self.pending[n:].clone()
            self.streak = self.streak+1 if passed else 0
            for key, value in dict(metrics, passed=int(passed), streak=self.streak).items():
                self.logger.log_stat("gate_"+key, value, t_env)
            if self.open_step is None and self.streak >= self.args.gate_required_windows:
                self.open_step = t_env
                self.logger.log_stat("gate_open_step", t_env, t_env)

    def train(self, batch, t_env, episode_num):
        self.observe(batch, t_env)
        return super().train(batch, t_env, episode_num)

    def prepare_agent_rewards(self, batch, rewards, mask, t_env):
        marginal = super().prepare_agent_rewards(batch, rewards, mask, t_env)
        switched = self.open_step is not None and t_env > self.open_step
        use_marginals = self.args.gate_phase == "marginal" or (self.args.gate_phase == "warmup" and switched)
        return marginal if use_marginals else rewards

    def save_models(self, path):
        super().save_models(path)
        torch.save(dict(target=self.target_critic.state_dict(), steps=self.critic_training_steps,
                        last=self.last_target_update_step, pending=self.pending, streak=self.streak,
                        open_step=self.open_step), Path(path)/"gate.th")

    def load_models(self, path):
        super().load_models(path)
        data = torch.load(Path(path)/"gate.th", map_location="cpu")
        self.target_critic.load_state_dict(data["target"])
        self.critic_training_steps = data["steps"]
        self.last_target_update_step = data["last"]
        self.pending, self.streak, self.open_step = data["pending"], data["streak"], data["open_step"]
        if self.args.gate_phase != "warmup" and self.open_step != int(Path(path).name):
            raise ValueError("Continuation requires the checkpoint where the gate opened")
