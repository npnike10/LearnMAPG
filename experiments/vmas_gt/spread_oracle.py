"""Exact nearest-landmark and collision expectations for native MPE Simple Spread."""
from dataclasses import dataclass

import torch

from oracle import isolated_simulator_rng, tensor_fork
from target_oracle import TargetRewardRunner, teammates_product


@dataclass
class SpreadFactors:
    distances: torch.Tensor  # [world, agent, action, landmark]
    overlaps: torch.Tensor  # [world, pair, left action, right action]
    pairs: torch.Tensor
    rollout_lanes: int
    lane_ids: torch.Tensor

    def rows(self, indices):
        return SpreadFactors(self.distances[indices], self.overlaps[indices], self.pairs, self.rollout_lanes, self.lane_ids[indices])

    def native_order_team(self, choices):
        """Evaluate the chosen joints using the native loop's float32 addition order."""
        lanes, alternatives, n = choices.shape
        lane = torch.arange(lanes)[:, None, None]
        agents = torch.arange(n)
        chosen = self.distances[lane, agents, choices]
        nearest = chosen.amin(2)
        left, right = self.pairs
        pids = torch.arange(len(left))
        collided = self.overlaps[lane, pids, choices[:, :, left], choices[:, :, right]]
        index = torch.empty(n, n, dtype=torch.long)
        index[left, right] = index[right, left] = pids
        value = nearest.new_zeros(lanes, alternatives)
        for i in range(n):
            for landmark in range(nearest.shape[-1]):
                value -= nearest[:, :, landmark]
            for j in range(n):
                if j != i:
                    value -= collided[:, :, index[i, j]].float()
        # The experimental team scalar is the mean of the repeated native shared rewards.
        # Reduce across agents with the same contiguous [agents, real worlds]
        # layout used at collection, separately for each alternative. A change
        # of reduction layout can change tiny difference rewards by a few ULPs.
        native = value.new_zeros(alternatives, n, self.rollout_lanes)
        native[:, :, self.lane_ids] = value.T[:, None, :]
        reduced = torch.stack([batch.mean(0) for batch in native])
        return reduced[:, self.lane_ids].T


def conditional_spread(factors, actions, probabilities, method):
    with torch.no_grad():
        p = probabilities.detach().double()
        p = p / p.sum(-1, keepdim=True)
        lanes, n, na = p.shape
        real = factors.native_order_team(actions[:, None, :])[:, 0]
        if method == 'difference':
            # The own-policy baseline only needs the nine focal alternatives, even
            # for ten agents. Keep the native floating-point aggregation order.
            alternatives = actions[:, None, None, :].expand(-1, n, na, -1).clone()
            ids = torch.arange(n)
            alternatives[:, ids, :, ids] = torch.arange(na)
            native = factors.native_order_team(alternatives.reshape(lanes, n * na, n)).reshape(lanes, n, na)
            selected = native.gather(2, actions[:, :, None]).squeeze(2)
            return (selected.double() - (native * p).sum(-1)).float(), real
        if method != 'marginal':
            raise ValueError(method)
        distances = factors.distances
        # The survival function of a nonnegative minimum is the probability
        # that all distances exceed the threshold. Integrate this step function
        # using its exact, sorted native action distances as interval endpoints.
        levels = distances.permute(0, 3, 1, 2).flatten(2).sort(-1).values
        gaps = torch.diff(levels.double(), dim=-1, prepend=torch.zeros_like(levels[:, :, :1]).double())
        at_least = distances[..., None] >= levels[:, None, None, :, :]
        chance = (p[..., None, None] * at_least).sum(2)
        own = at_least[torch.arange(lanes)[:, None], torch.arange(n), actions]
        expected_minimum = (own * teammates_product(chance) * gaps[:, None]).sum((-1, -2))
        fixed = torch.nn.functional.one_hot(actions, na).double()
        q = torch.where(torch.eye(n, dtype=torch.bool)[None, :, :, None], fixed[:, None], p[:, None])
        left, right = factors.pairs
        weights = q[:, :, left, :, None] * q[:, :, right, None, :]
        expected_overlaps = (weights * factors.overlaps[:, None]).sum((2, 3, 4))
        # Native VMAS subtracts all landmark minima once per agent and penalizes
        # each overlapping pair from both endpoints in its shared reward.
        return (-n * expected_minimum - 2 * expected_overlaps).float(), real


class NativeSpreadOracle:
    def __init__(self, env, schema, task):
        self.env, self.schema = env, schema
        if (task['scenario'] != 'simple_spread' or env.world._substeps != 1 or env.world.joints or
            any(a.action_script is not None or not a.collide for a in env.agents) or
            any(l.movable or l.collide for l in env.world.landmarks)):
            raise ValueError('The native Simple Spread expectation requires one physics substep and static landmarks.')
        self.size = env.action_space[0].n
        assert all(s.n == self.size for s in env.action_space)

    @torch.no_grad()
    def factors(self):
        env, size = self.env, self.size
        lanes, n = env.num_envs, len(env.agents)
        with isolated_simulator_rng():
            fork = tensor_fork(env, self.schema, size)
            labels = torch.arange(size).repeat(lanes)
            fork.step([labels.clone() for a in env.agents])
        pos = torch.stack([a.state.pos.reshape(lanes, size, 2) for a in fork.agents], dim=1)
        landmarks = torch.stack([l.state.pos for l in env.world.landmarks], dim=1)
        distances = torch.linalg.vector_norm(pos[:, :, :, None] - landmarks[:, None, None], dim=-1)
        pairs = torch.triu_indices(n, n, offset=1)
        left, right = pairs
        distances_between = torch.linalg.vector_norm(pos[:, left, :, None] - pos[:, right, None, :], dim=-1)
        radii = torch.tensor([a.shape.radius for a in env.agents])
        # Same two subtractions as World.get_distance for a pair of spheres.
        overlap = (distances_between - radii[left][None, :, None, None] - radii[right][None, :, None, None]) < 0
        return SpreadFactors(distances, overlap, pairs, lanes, torch.arange(lanes))


class SpreadRewardRunner(TargetRewardRunner):
    oracle_class = NativeSpreadOracle
    calculate_rewards = staticmethod(conditional_spread)
