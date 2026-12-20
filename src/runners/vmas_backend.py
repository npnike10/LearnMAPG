"""One native VMAS batch per parallel runner, using the public simulator API."""

from contextlib import contextmanager
import random

from gym.spaces import flatdim
import gymnasium
import numpy as np
import torch
from vmas.simulator.environment import Environment

from envs.gymma import action_mask, reward_aggregation
from envs.vmas_wrapper import compress_info, make_discrete_vmas
from .env_execution import EnvStep


def _flatten(space, observation):
    # Follow the space's key order, as Gymma's FlattenObservation does.
    if isinstance(observation, dict):
        return torch.cat([_flatten(space[k], observation[k]) for k in space.spaces], dim=1)
    return observation.reshape(observation.shape[0], -1).float()


class VMASBackend:
    def __init__(self, args):
        options = args.env_args.copy()
        key = options.pop("key", None)
        if args.env != "gymma" or not key or not key.startswith("vmas-"):
            raise ValueError("parallel_backend=vmas requires Gymma with a vmas-<scenario> key")
        scenario = gymnasium.spec(key).kwargs["env_name"]
        self.batch_size = args.batch_size_run
        self.all_rows = list(range(self.batch_size))
        self.device = args.device
        self.limit = options.pop("time_limit")
        seed = options.pop("seed")
        if options.pop("pretrained_wrapper", None) or options.pop("neural_reward_context", False):
            raise ValueError("Native VMAS does not support pretrained wrappers or neural reward contexts")
        if options.get("multidiscrete_actions") or options.get("grad_enabled"):
            raise ValueError("Native VMAS requires flat discrete actions and grad_enabled=False")
        if options.keys() & {"num_envs", "wrapper", "wrapper_kwargs", "continuous_actions",
                             "dict_spaces", "terminated_truncated", "env_name"}:
            raise ValueError("Native VMAS controls the batch size, wrapper and space options")
        if torch.device(options.get("device", "cpu")).type != "cpu":
            raise ValueError("Native VMAS currently supports CPU simulation only")

        self.aggregate = reward_aggregation(args.reward_scalarisation) if args.common_reward else None
        # VMAS 1.5.2 uses a class-wide mutable RNG list, even for make_world
        # (which runs before the simulator applies its seed to the first reset).
        self.rng = [
            torch.Generator().manual_seed(seed).get_state(),
            np.random.RandomState(seed).get_state(),
            random.Random(seed).getstate(),
        ]
        with self._simulator_rng(seeding=True):
            self.env = make_discrete_vmas(scenario, self.batch_size, seed=seed, **options)
        self.oracle = None
        self._oracle_params = (scenario, seed, options)

        self.width = max(flatdim(space) for space in self.env.observation_space)
        counts = [int(space.n) for space in self.env.action_space]
        self.availability = torch.tensor(
            [action_mask(n, max(counts)) for n in counts], dtype=torch.int, device=self.device,
        )
        self.env_info = {
            "n_agents": self.env.n_agents,
            "n_actions": max(counts),
            "obs_shape": self.width,
            "state_shape": self.env.n_agents * self.width,
            "episode_limit": self.limit,
        }

    @contextmanager
    def _simulator_rng(self, seeding=False, advance=True):
        shared = Environment.vmas_random_state
        previous = shared.copy()
        python_state, numpy_state = random.getstate(), np.random.get_state()
        # VMAS seeds all CUDA devices via torch.manual_seed even on a CPU world.
        devices = list(range(torch.cuda.device_count())) if seeding else []
        with torch.random.fork_rng(devices=devices):
            shared[:] = self.rng
            try:
                yield
                if advance:
                    self.rng = shared.copy()
            finally:
                shared[:] = previous
                # VMAS's own RNG context may exit early on simulator errors.
                random.setstate(python_state)
                np.random.set_state(numpy_state)

    def _observations(self, observations, rows):
        padded = []
        for space, observation in zip(self.env.observation_space, observations):
            flat = _flatten(space, observation)
            if flat.shape[1] < self.width:
                flat = torch.nn.functional.pad(flat, (0, self.width - flat.shape[1]))
            padded.append(flat)
        obs = torch.stack(padded, dim=1)[rows].to(self.device)
        return {
            "obs": obs,
            "state": obs.flatten(1),
            "avail_actions": self.availability.expand(obs.shape[0], -1, -1),
        }

    def reset(self, fields):
        if set(fields) != {"state", "obs", "avail_actions"}:
            raise ValueError(f"Unsupported native VMAS observation fields: {fields}")
        self.elapsed = 0
        with self._simulator_rng():
            observations, _ = self.env.reset(return_info=True)
        return self._observations(observations, slice(None))

    def step_with_oracle(self, active, actions, fields, probabilities, method):
        # The live environment, simulator RNG and policy RNG must advance
        # exactly as in a team-reward rollout. Evaluation never enters here.
        with self._simulator_rng(seeding=self.oracle is None, advance=False):
            if self.oracle is None:
                from utils.reward_oracles.vmas import VMASRewardOracle

                self.oracle = VMASRewardOracle(self.env, *self._oracle_params, self.aggregate)
            per_agent, executed = self.oracle.rewards(active, actions, probabilities, method)
        step = self.step(active, actions, fields)
        observed = torch.tensor(step.rewards, dtype=torch.double)
        if not torch.allclose(executed, observed, rtol=1e-6, atol=1e-6):
            raise RuntimeError("VMAS oracle disagrees with the executed team reward")
        return step, per_agent.to(device=self.device, dtype=torch.float32)

    def step(self, active, actions, fields):
        # Discrete VMAS spaces are zero-based. Completed worlds must still
        # advance, but their sampled final actions never reach the simulator.
        # The common case needs no gather or scatter.
        if active == self.all_rows:
            rows = slice(None)
            joint = actions.to(device="cpu", dtype=torch.long)
        else:
            rows = active
            joint = torch.zeros(self.batch_size, self.env.n_agents, dtype=torch.long)
            joint[rows] = actions.cpu()
        with self._simulator_rng():
            obs, rewards, terminated, truncated, infos = self.env.step(list(joint.split(1, dim=1)))

        self.elapsed += 1
        # Gymma's outer TimeLimit adds a cutoff without erasing a simultaneous goal.
        terminated = terminated[rows]
        truncated = truncated[rows] | (self.elapsed >= self.limit)
        done = (terminated | truncated).tolist()
        if self.aggregate:
            # Gymnasium converts agent rewards to Python floats before summation.
            reward = self.aggregate([r.double() for r in rewards])
        else:
            reward = torch.stack(rewards, dim=1)
        # Only final info contributes to ParallelRunner's statistics.
        final_infos = [{} for _ in active]
        if any(done):
            metrics = compress_info({agent.name: info for agent, info in zip(self.env.agents, infos)})
            for pos, idx in enumerate(active):
                if done[pos]:
                    final_infos[pos] = {key: value[idx].numpy() for key, value in metrics.items()}
        return EnvStep(
            self._observations(obs, rows), reward[rows].tolist(),
            terminated.tolist(), truncated.tolist(), final_infos,
        )

    def render(self):
        self.env.render(mode="human", env_index=0)

    def close(self):
        if self.env.viewer is not None:
            self.env.viewer.close()

    def save_replay(self):
        pass  # As in GymmaWrapper.

    def get_stats(self):
        return [{} for _ in range(self.batch_size)]
