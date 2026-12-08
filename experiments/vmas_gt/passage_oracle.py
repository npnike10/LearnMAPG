"""Native reward terms and exact conditional action averages for VMAS Passage."""
from dataclasses import dataclass

import torch
from vmas.simulator.core import Agent, Box, Sphere

from oracle import isolated_simulator_rng, tensor_fork
from target_oracle import TargetRewardRunner


@dataclass
class PassageFactors:
    progress: torch.Tensor  # [world, agent, action], original potential difference
    walls: torch.Tensor  # number of walls overlapped at that position
    overlaps: torch.Tensor  # [world, pair, left action, right action]
    pairs: torch.Tensor
    rollout_lanes: int
    lane_ids: torch.Tensor

    def rows(self, indices):
        return PassageFactors(self.progress[indices], self.walls[indices], self.overlaps[indices],
                              self.pairs, self.rollout_lanes, self.lane_ids[indices])

    def native_order_team(self, choices):
        """Match per-agent snapshots of Passage's shared reward and the rollout team mean."""
        lanes, alternatives, n = choices.shape
        lane = torch.arange(lanes)[:, None, None]
        agents = torch.arange(n)
        chosen_progress = self.progress[lane, agents, choices]
        base = torch.zeros_like(chosen_progress[:, :, 0])
        for i in range(n):
            base += chosen_progress[:, :, i]
        left, right = self.pairs
        hits = self.overlaps[lane, torch.arange(len(left)), choices[:, :, left], choices[:, :, right]].long()
        penalties = self.walls[lane, agents, choices]
        penalties.index_add_(2, left, hits)
        penalties.index_add_(2, right, hits)
        count = penalties.cumsum(2)
        levels = [base]
        for _ in range(int(count.max())):
            levels.append(levels[-1] - 10.)
        returned = torch.stack(levels, dim=2).gather(2, count)
        native = returned.new_zeros(alternatives, n, self.rollout_lanes)
        native[:, :, self.lane_ids] = returned.permute(1, 2, 0)
        # The collection code reduces a contiguous [agents, actual rollout lanes] tensor.
        return native.mean(1)[:, self.lane_ids].T


@torch.no_grad()
def conditional_passage(factors, actions, probabilities, method):
    p = probabilities.detach().double()
    p = p / p.sum(-1, keepdim=True)
    lanes, n, na = p.shape
    realized = factors.native_order_team(actions[:, None, :])[:, 0]
    if method == 'difference':
        alternatives = actions[:, None, None, :].expand(-1, n, na, -1).clone()
        agents = torch.arange(n)
        alternatives[:, agents, :, agents] = torch.arange(na)
        native = factors.native_order_team(alternatives.reshape(lanes, n * na, n)).reshape(lanes, n, na)
        return (realized[:, None].double() - (native * p).sum(-1)).float(), realized
    if method != 'marginal':
        raise ValueError(method)
    # The native reward function keeps subtracting penalties from a shared buffer.
    # The environment copies that buffer after each agent, then the collector takes
    # their mean. A penalty introduced by i therefore affects (n-i)/n of that mean.
    weight = torch.arange(n, 0, -1, dtype=torch.double) / n
    fixed = torch.nn.functional.one_hot(actions, na).double()
    q = torch.where(torch.eye(n, dtype=torch.bool)[None, :, :, None], fixed[:, None], p[:, None])
    individual = factors.progress.double() - 10. * weight[None, :, None] * factors.walls
    expected = (q * individual[:, None]).sum((2, 3))
    left, right = factors.pairs
    pair_probability = (q[:, :, left, :, None] * q[:, :, right, None, :] * factors.overlaps[:, None]).sum((-1, -2))
    expected -= 10. * (pair_probability * (weight[left] + weight[right])).sum(-1)
    return expected.float(), realized


class NativePassageOracle:
    def __init__(self, env, schema, task):
        self.env, self.schema = env, schema
        n = len(env.agents)
        if (task['scenario'] != 'passage' or not env.scenario.shared_reward or env.world._substeps != 1
                or env.world.joints or any(a.action_script is not None or not a.collide
                                           or not isinstance(a.shape, Sphere) for a in env.agents)
                or any(v.movable for v in env.world.landmarks)
                or any(not isinstance(v.shape, Box) for v in env.world.landmarks[n:])):
            raise ValueError('The Passage calculation requires native one-substep spheres and fixed passage walls.')
        self.size = env.action_space[0].n
        if any(s.n != self.size for s in env.action_space):
            raise ValueError('Passage requires equal native discrete action spaces.')

    @torch.no_grad()
    def factors(self):
        env, size = self.env, self.size
        lanes, n = env.num_envs, len(env.agents)
        with isolated_simulator_rng():
            fork = tensor_fork(env, self.schema, size)
            wall_counts = torch.zeros((lanes * size, n), dtype=torch.long)
            wall_queries = [0] * n
            agent_ids = {a: i for i, a in enumerate(fork.agents)}
            original = fork.world.is_overlapping

            def record_wall(first, second, env_index=None):
                overlap = original(first, second, env_index)
                if first in agent_ids and not isinstance(second, Agent) and isinstance(second.shape, Box):
                    if env_index is not None:
                        raise ValueError('Expected a vectorized native reward query.')
                    i = agent_ids[first]
                    wall_queries[i] += 1
                    wall_counts[:, i] += overlap.long()
                return overlap

            fork.world.is_overlapping = record_wall
            try:
                labels = torch.arange(size).repeat(lanes)
                fork.step([labels.clone() for _ in env.agents])
            finally:
                del fork.world.is_overlapping
            if wall_queries != [sum(v.collide for v in fork.world.landmarks[n:])] * n:
                raise ValueError('Native wall-overlap queries differ from the Passage reward definition.')
        progress = torch.stack([a.global_shaping[:, None] - b.global_shaping.reshape(lanes, size)
                                for a, b in zip(env.agents, fork.agents)], dim=1)
        positions = torch.stack([a.state.pos.reshape(lanes, size, 2) for a in fork.agents], dim=1)
        pairs = torch.triu_indices(n, n, offset=1)
        left, right = pairs
        distances = torch.linalg.vector_norm(positions[:, left, :, None] - positions[:, right, None, :], dim=-1)
        radii = torch.tensor([a.shape.radius for a in env.agents])
        overlaps = distances - radii[left][None, :, None, None] - radii[right][None, :, None, None] < 0
        walls = wall_counts.reshape(lanes, size, n).transpose(1, 2)
        return PassageFactors(progress, walls, overlaps, pairs, lanes, torch.arange(lanes))


class PassageRewardRunner(TargetRewardRunner):
    oracle_class = NativePassageOracle
    calculate_rewards = staticmethod(conditional_passage)
