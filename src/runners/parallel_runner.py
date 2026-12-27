from functools import partial

import numpy as np

from components.episode_buffer import EpisodeBatch
from .env_execution import SubprocessBackend, episode_end, episode_reset_kwargs, validate_episode_seeds
from .neural_warmup import warmup_actions


# Based (very) heavily on SubprocVecEnv from OpenAI Baselines
# https://github.com/openai/baselines/blob/master/baselines/common/vec_env/subproc_vec_env.py
class ParallelRunner:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.batch_size = self.args.batch_size_run
        validate_episode_seeds(args)

        backend = getattr(args, "parallel_backend", "subprocess")
        if backend == "subprocess":
            self.backend = SubprocessBackend(args)
        elif backend == "vmas":
            from .vmas_backend import VMASBackend

            self.backend = VMASBackend(args)
        elif backend == "jumanji":
            from .jumanji_backend import JumanjiBackend

            self.backend = JumanjiBackend(args)
        elif backend == "smax":
            from envs.smax_wrapper import SMAXBatch
            from .batch_backend import BatchBackend

            self.backend = BatchBackend(args, SMAXBatch)
        else:
            raise ValueError(f"Unknown parallel_backend: {backend}")
        self.ps = getattr(self.backend, "ps", [])
        self.env_info = self.backend.env_info
        self.episode_limit = self.env_info["episode_limit"]

        self.t = 0

        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        self.log_train_stats_t = -100000

    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac
        self.scheme = scheme
        self.groups = groups
        self.preprocess = preprocess

        self.observation_fields = ["state", "avail_actions", "obs"]
        if "lbf_field" in scheme:
            self.observation_fields.extend([
                "lbf_field", "lbf_agent_positions", "lbf_agent_levels", "lbf_food_spawned",
            ])
        if "reward_oracle_context" in scheme:
            self.observation_fields.append("reward_oracle_context")

    def get_env_info(self):
        return self.env_info

    def save_replay(self):
        self.backend.save_replay()

    def close_env(self):
        self.backend.close()

    def reset(self, test_mode=False):
        self.batch = self.new_batch()
        observations = self.backend.reset(self.observation_fields, **episode_reset_kwargs(self, test_mode))
        self.batch.update(observations, ts=0)
        self.t = 0
        self.env_steps_this_run = 0

    def run(self, test_mode=False):
        self.reset(test_mode)

        if self.args.common_reward:
            episode_returns = [0 for _ in range(self.batch_size)]
        else:
            episode_returns = [
                np.zeros(self.args.n_agents) for _ in range(self.batch_size)
            ]
        episode_lengths = [0 for _ in range(self.batch_size)]
        self.mac.init_hidden(batch_size=self.batch_size)
        selected = list(range(self.batch_size))
        active = selected
        positions = []
        final_env_infos = []

        while selected:
            # Select for every observation just written, including the final one.
            # Only continuing rows take a step or count towards warmup and t_env.
            actions = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, bs=selected, test_mode=test_mode,
            )
            # No gather is needed when all sampled rows continue.
            if len(selected) == len(active):
                positions = slice(None)
            if "warmup_transition" in self.scheme and active:
                chosen, warmup = warmup_actions(
                    actions[positions], self.batch["avail_actions"][active, self.t],
                    self.t_env + self.env_steps_this_run, self.args, test_mode,
                )
                actions = actions.clone()
                actions[positions] = chosen
                self.batch.update(
                    {"warmup_transition": warmup[:, None]}, bs=active, ts=self.t, mark_filled=False
                )

            self.batch.update(
                {"actions": actions.unsqueeze(1)}, bs=selected, ts=self.t, mark_filled=False
            )
            post_transition_data = {"reward": [], "terminated": []}
            if active and not test_mode and "collected_gt_reward" in self.scheme:
                step, post_transition_data["collected_gt_reward"] = self.backend.step_with_oracle(
                    active, actions[positions], self.observation_fields,
                    self.batch["behavior_probs"][active, self.t], self.args.gt_reward,
                )
            elif active:
                step = self.backend.step(active, actions[positions], self.observation_fields)
            if test_mode and self.args.render and 0 in selected:
                self.backend.render()
            if not active:
                break

            continuing = []
            positions = []
            rows = zip(active, step.rewards, step.terminated, step.truncated, step.infos, strict=True)
            for pos, (idx, reward, terminated, truncated, info) in enumerate(rows):
                episode_done, terminal = episode_end(
                    terminated, truncated, info, self.args.truncation_as_termination
                )
                post_transition_data["reward"].append((reward,))
                post_transition_data["terminated"].append((terminal,))
                episode_returns[idx] += reward
                episode_lengths[idx] += 1
                if episode_done:
                    final_env_infos.append(info)
                else:
                    positions.append(pos)
                    continuing.append(idx)

            if not test_mode:
                self.env_steps_this_run += len(active)
            self.batch.update(post_transition_data, bs=active, ts=self.t, mark_filled=False)
            self.t += 1
            self.batch.update(step.observations, bs=active, ts=self.t)
            selected, active = active, continuing

        if not test_mode:
            self.t_env += self.env_steps_this_run

        self.backend.get_stats()
        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        infos = [cur_stats] + final_env_infos
        cur_stats.update(
            {
                k: sum(d.get(k, 0) for d in infos)
                for k in set.union(*[set(d) for d in infos])
            }
        )
        cur_stats["n_episodes"] = self.batch_size + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = sum(episode_lengths) + cur_stats.get("ep_length", 0)

        cur_returns.extend(episode_returns)

        n_test_runs = (
            max(1, self.args.test_nepisode // self.batch_size) * self.batch_size
        )
        if test_mode and (len(self.test_returns) == n_test_runs):
            self._log(cur_returns, cur_stats, log_prefix)
        elif not test_mode and self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat(
                    "epsilon", self.mac.action_selector.epsilon, self.t_env
                )
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns, stats, prefix):
        if self.args.common_reward:
            self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
            self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        else:
            for i in range(self.args.n_agents):
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_mean",
                    np.array(returns)[:, i].mean(),
                    self.t_env,
                )
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_std",
                    np.array(returns)[:, i].std(),
                    self.t_env,
                )
            total_returns = np.array(returns).sum(axis=-1)
            self.logger.log_stat(
                prefix + "total_return_mean", total_returns.mean(), self.t_env
            )
            self.logger.log_stat(
                prefix + "total_return_std", total_returns.std(), self.t_env
            )
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(
                    prefix + k + "_mean", v / stats["n_episodes"], self.t_env
                )
        stats.clear()
