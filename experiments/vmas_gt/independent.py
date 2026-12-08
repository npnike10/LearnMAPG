"""Literal one-world native simulator rollouts for collision-sensitive VMAS tasks."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import cached_property
import multiprocessing

import cloudpickle
from itertools import product

import numpy as np
import torch
from vmas.simulator.environment.environment import Environment

from oracle import isolated_simulator_rng, shared_team_reward


def enumerate_one(world, rng_state, actions):
    values = []
    with isolated_simulator_rng():
        for action in actions:
            Environment.vmas_random_state[:] = rng_state
            branch = deepcopy(world)
            _, rewards, _, _, _ = branch.step(list(action))
            values.append(shared_team_reward(rewards, 1).item())
    return values


def enumerate_serialized(data):
    return enumerate_one(*cloudpickle.loads(data))


class IndependentWorlds:
    def __init__(self, make_world, task, batch, seed):
        self.envs = [make_world(task, 1, seed + index) for index in range(batch)]
        first = self.envs[0]
        self.n_agents = first.n_agents
        self.action_space = first.action_space
        self.observation_space = first.observation_space
        self.sizes = tuple(space.n for space in first.action_space)
        self.lane_rng = []
        self.workers = task.get('native_workers', 1)
        self.pool = None

    @cached_property
    def actions(self):
        # Unshaped evaluation needs only the sampled moves. The full table is
        # materialized when a literal GT training comparison requests it.
        return [tuple(torch.tensor([a], dtype=torch.long) for a in joint)
                for joint in product(*(range(n) for n in self.sizes))]

    def reset(self, seed):
        self.lane_rng.clear()
        result = []
        for index, env in enumerate(self.envs):
            lane_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            with isolated_simulator_rng():
                result.append(env.reset(seed=lane_seed))
                self.lane_rng.append(list(Environment.vmas_random_state))
        return [torch.cat(by_agent, 0) for by_agent in zip(*result)]

    def step(self, actions):
        result = []
        for i, world in enumerate(self.envs):
            with isolated_simulator_rng():
                Environment.vmas_random_state[:] = self.lane_rng[i]
                result.append(world.step([a[i:i+1] for a in actions]))
                self.lane_rng[i] = list(Environment.vmas_random_state)
        observations, rewards, terminated, truncated, _ = zip(*result)
        return ([torch.cat(xs, 0) for xs in zip(*observations)],
                [torch.cat([x.reshape(1) for x in xs], 0) for xs in zip(*rewards)],
                torch.cat(terminated), torch.cat(truncated), {})

    @torch.no_grad()
    def table(self):
        items = [(world, self.lane_rng[i], self.actions) for i, world in enumerate(self.envs)]
        if self.workers == 1:
            rows = [enumerate_one(*item) for item in items]
        else:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context('fork'))
            rows = list(self.pool.map(enumerate_serialized, (cloudpickle.dumps(item) for item in items)))
        return torch.tensor(rows).reshape(len(self.envs), *self.sizes)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None
