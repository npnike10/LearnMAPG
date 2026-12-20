"""Conditional policy expectations using public, discrete VMAS 1.5.2 steps."""

from importlib.metadata import version
import math

import torch

from envs.vmas_wrapper import make_discrete_vmas
from .vmas_fork import tensor_fork


# New tasks require a check that regrouping worlds preserves one-step rewards.
# In particular, some VMAS geometries can couple different rows of the batch.
SUPPORTED = {
    "dispersion", "dropout", "simple", "simple_adversary", "simple_crypto",
    "simple_push", "simple_reference", "simple_speaker_listener", "simple_spread",
    "simple_tag", "simple_world_comm",
}


class VMASRewardOracle:
    """Run under the backend's isolated RNG context, always before the live step."""

    def __init__(self, env, scenario, seed, options, aggregate):
        if version("vmas") != "1.5.2" or scenario not in SUPPORTED:
            raise ValueError(f"No verified VMAS ground-truth oracle for {scenario} on VMAS {version('vmas')}")
        if any(a.action_script or a.u_noise or a.c_noise for a in env.world.agents):
            raise ValueError("VMAS ground-truth rewards require deterministic, policy-controlled actions")
        self.env = env
        self.scenario = scenario
        self.aggregate = aggregate
        self.sizes = torch.tensor([s.n for s in env.action_space])
        # A single reference identifies the shapes of tensors populated on step.
        self.schema = make_discrete_vmas(scenario, env.num_envs + 1, seed=seed, **options)
        self.schema.step([torch.zeros(self.schema.num_envs, 1, dtype=torch.long)
                          for _ in env.agents])

    def _simulate(self, rows, joint):
        fork = tensor_fork(self.env, self.schema, rows=rows)
        _, rewards, _, _, _ = fork.step(list(joint.split(1, dim=1)))
        return fork, rewards

    def _team(self, rows, joint):
        _, rewards = self._simulate(rows, joint)
        return self.aggregate([reward.double() for reward in rewards])

    @torch.no_grad()
    def rewards(self, active, actions, probabilities, method):
        """Return per-agent training rewards and the executed team reward for checking."""
        rows = torch.as_tensor(active, dtype=torch.long)
        actions = actions.detach().long().cpu()
        p = probabilities.detach().double().cpu()
        total = p.sum(-1, keepdim=True)
        padded = torch.arange(p.size(-1)) >= self.sizes[:, None]
        if (not torch.isfinite(p).all() or (p < 0).any() or p[:, padded].any()
                or (total - 1).abs().max() > 1e-6
                or (p.gather(2, actions[..., None]) <= 0).any()):
            raise ValueError("Invalid masked VMAS collection policy or sampled action")
        p = p / total
        if method == "difference":
            return self._difference(rows, actions, p)
        if method != "marginal":
            raise ValueError(f"Unknown GT method {method}")
        if self.scenario in {"dispersion", "dropout", "simple_spread", "simple_world_comm"}:
            return self._independent_motion(rows, actions, p)
        return self._marginal(rows, actions, p)

    def _difference(self, rows, actions, p):
        # All other actions stay fixed. Work with changes so constant payoffs
        # cancel exactly even for nonuniform policies and large team returns.
        world, agent, label = (p > 0).nonzero(as_tuple=True)
        joint = actions[world]
        joint[torch.arange(len(world)), agent] = label
        values = torch.zeros_like(p)
        values[world, agent, label] = self._team(rows[world], joint)
        realized = values.gather(2, actions[..., None])
        change = ((realized - values) * p).sum(-1)
        return change, realized[:, 0, 0]

    def _marginal(self, rows, actions, p):
        """For each focal agent hold its sampled action fixed and sum over all others.

        Each row can have different policy supports. Use mixed-radix indexing
        to stream their Cartesian products in bounded batches of simulator rows.
        Column zero of the result is the unmodified joint action.
        """
        batch, n = actions.shape
        variable = torch.cat((torch.zeros(1, n, dtype=torch.bool), ~torch.eye(n, dtype=torch.bool)))
        support = p > 0
        labels = support.int().argsort(dim=-1, descending=True)
        sizes = torch.where(variable, support.sum(-1)[:, None], 1).reshape(-1, n)
        if sizes.double().prod(-1).sum() >= 2**63:
            raise ValueError("VMAS joint policy too large to enumerate. Supply a factored oracle.")
        counts = sizes.prod(-1)
        ends = counts.cumsum(0)
        starts = ends - counts
        result = p.new_zeros(len(counts))
        agents = torch.arange(n)
        chunk = 16384
        for start in range(0, int(ends[-1]), chunk):
            query = torch.arange(start, min(start + chunk, int(ends[-1])))
            group = torch.searchsorted(ends, query, right=True)
            world, condition = group // (n + 1), group % (n + 1)
            shape = sizes[group]
            stride = shape.cumprod(-1) // shape
            indices = ((query - starts[group])[:, None] // stride) % shape
            alternatives = labels[world[:, None], agents, indices]
            joint = torch.where(variable[condition], alternatives, actions[world])
            weight = torch.where(variable[condition], p[world[:, None], agents, joint], 1.).prod(-1)
            result.index_add_(0, group, weight * self._team(rows[world], joint))
        result = result.reshape(batch, n + 1)
        return result[:, 1:], result[:, 0]

    def _independent_motion(self, rows, actions, p):
        # VMAS computes contact forces from the positions BEFORE integration.
        # With one substep, each resulting position depends on just that
        # agent's action. Sweep every label of every agent in the same fork.
        if self.env.world._substeps != 1 or self.env.world.joints:
            raise ValueError("Independent VMAS motion requires one substep and no joints")
        batch, n, width = p.shape
        labels = torch.arange(width).repeat(batch)[:, None] % self.sizes
        fork, rewards = self._simulate(rows.repeat_interleave(width), labels)
        positions = torch.stack([a.state.pos for a in fork.agents], dim=1)
        positions = positions.reshape(batch, width, n, -1).transpose(1, 2)
        if self.scenario == "simple_spread":
            return self._spread(rows, positions, actions, p)
        if self.scenario == "simple_world_comm":
            if not fork.scenario.adversaries():
                # Each forager is rewarded only for its own distances to food.
                individual = torch.stack(rewards, 1).reshape(batch, width, n).transpose(1, 2)
                actual = individual.gather(2, actions[..., None]).squeeze(2).double()
                expected = (individual * p).sum(-1)
                return self._additive(actual, expected), self.aggregate(actual.unbind(1))
            p = self._world_comm_policy(positions, p)
        else:
            foods = self.env.world.landmarks
            centers = torch.stack([food.state.pos[rows] for food in foods], dim=1)
            available = ~torch.stack([food.eaten[rows] for food in foods], dim=1)
            radii = torch.tensor([[a.shape.radius + food.shape.radius for food in foods]
                                  for a in self.env.agents])
            distance = torch.linalg.vector_norm(positions[..., None, :] - centers[:, None, None], dim=-1)
            contacts = (distance < radii[:, None]) & available[:, None, None]
            if self.scenario == "dropout":
                return self._dropout(fork, contacts[..., 0], actions, p)
            # Preserve the full vector, including foods above index seven.
            # The native simulator still applies fractional splits and time penalties.
            p = _combine_equivalent(p, contacts)
        return self._marginal(rows, actions, p)

    def _spread(self, rows, positions, actions, p):
        """Integrate nearest-agent distances and both directions of each collision."""
        batch, n, width = p.shape
        goals = torch.stack([goal.state.pos[rows] for goal in self.env.world.landmarks], 1)
        distances = torch.linalg.vector_norm(positions[..., None, :] - goals[:, None, None], dim=-1)
        # For each landmark integrate P(all distances >= x) over the intervals
        # between possible distances. Avoid dividing by zero for certain hits.
        levels = distances.permute(0, 3, 1, 2).flatten(2).sort(-1).values.double()
        gaps = torch.diff(levels, dim=-1, prepend=torch.zeros_like(levels[..., :1]))
        above = distances[..., None] >= levels[:, None, None]
        chance = (p[..., None, None] * above).sum(2)
        one = torch.ones_like(chance[:, :1])
        left = torch.cat((one, chance.cumprod(1)[:, :-1]), dim=1)
        right = torch.cat((chance.flip(1).cumprod(1).flip(1)[:, 1:], one), dim=1)
        fixed = above[torch.arange(batch)[:, None], torch.arange(n), actions]
        minimum = (fixed * left * right * gaps[:, None]).sum((-1, -2))

        i, j = torch.triu_indices(n, n, offset=1)
        delta = positions[:, i, :, None] - positions[:, j, None, :]
        radius = self.env.agents[0].shape.radius
        # Native World.get_distance subtracts the two radii in sequence.
        overlap = (torch.linalg.vector_norm(delta, dim=-1) - radius - radius) < 0
        chosen = torch.nn.functional.one_hot(actions, width).double()
        policy = torch.where(torch.eye(n, dtype=torch.bool)[None, :, :, None], chosen[:, None], p[:, None])
        weights = policy[:, :, i, :, None] * policy[:, :, j, None, :]
        collisions = (weights * overlap[:, None]).sum((2, 3, 4))
        # Native Simple Spread repeats the landmark term once per agent and
        # returns the same scalar for every agent. Preserve Gymma's aggregation.
        conditional = -n * minimum - 2 * collisions
        return self.aggregate([conditional] * n), self._team(rows, actions)

    def _world_comm_policy(self, positions, p):
        # In VMAS 1.5.2 an adversary affects the team payoff only through
        # contacts with good agents. Its own shaping distance is to itself.
        # Compare against every possible good-agent action before merging.
        agents = self.env.agents
        adversaries = [i for i, a in enumerate(agents) if a.adversary]
        good = [i for i, a in enumerate(agents) if not a.adversary]
        delta = positions[:, adversaries, :, None, None] - positions[:, None, None, good]
        distance = torch.sqrt(torch.square(delta).sum(-1))
        radii = torch.tensor([[agents[i].shape.radius + agents[j].shape.radius
                               for j in good] for i in adversaries])
        contacts = distance < radii[:, None, :, None]
        p[:, adversaries] = _combine_equivalent(p[:, adversaries], contacts.flatten(3))
        return p

    def _additive(self, actual, expected):
        # Apply the configured Gymma sum or mean to individual contributions.
        fixed = torch.eye(actual.size(1), dtype=torch.bool)
        return self.aggregate(torch.where(fixed, actual[:, None], expected[:, None]).unbind(2))

    def _dropout(self, fork, hits, actions, p):
        # All agents receive the same success indicator minus total effort.
        # The team succeeds if the focal agent hits or any teammate hits.
        batch, n, width = p.shape
        hit = hits.gather(2, actions[..., None]).squeeze(-1)
        miss = (p * ~hits).sum(-1)
        others_miss = torch.where(torch.eye(n, dtype=torch.bool), 1., miss[:, None]).prod(-1)
        success = torch.where(hit, 1., 1. - others_miss)
        effort = torch.stack([
            torch.linalg.vector_norm(a.action.u, dim=-1)
            / math.sqrt(fork.world.dim_p * (a.u_range * a.u_multiplier) ** 2)
            for a in fork.agents
        ], dim=1).reshape(batch, width, n).transpose(1, 2)
        actual = effort.gather(2, actions[..., None]).squeeze(2)
        expected = (p * effort).sum(-1)
        energy = expected.sum(-1, keepdim=True) - expected + actual
        coeff = fork.scenario.energy_coeff
        conditional = success - coeff * energy
        executed = hit.any(-1).float() - coeff * actual.sum(-1)
        return self.aggregate([conditional] * n), self.aggregate([executed.double()] * n)


def _combine_equivalent(p, outcomes):
    """Sum policy mass by equal outcome, retaining one native label per class."""
    same = (outcomes.unsqueeze(2) == outcomes.unsqueeze(3)).all(-1)
    first = same.int().argmax(-1)
    return torch.zeros_like(p).scatter_add_(2, first, p)
