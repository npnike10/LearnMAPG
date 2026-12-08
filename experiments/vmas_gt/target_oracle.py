"""Exact policy expectations for native VMAS scenarios with independently moving agents."""
from dataclasses import dataclass
import math

import torch

from collector import VectorRunner, make_world
from oracle import isolated_simulator_rng, tensor_fork


@dataclass
class TargetFactors:
    # entries are indexed by rollout, agent, native action and target.
    hits: torch.Tensor
    additive: torch.Tensor
    requires_all: bool
    event_reward: float

    def rows(self, indices):
        return TargetFactors(self.hits[indices], self.additive[indices], self.requires_all, self.event_reward)


def teammates_product(values):
    """Product over every teammate without dividing by potentially zero probabilities."""
    one = torch.ones_like(values[:, :1])
    before = torch.cat((one, values.cumprod(1)[:, :-1]), dim=1)
    after = torch.cat((values.flip(1).cumprod(1).flip(1)[:, 1:], one), dim=1)
    return before * after


@torch.no_grad()
def conditional_rewards(factors, actions, probabilities, method):
    probabilities = probabilities.detach().double()
    probabilities = probabilities / probabilities.sum(-1, keepdim=True)
    hits = factors.hits
    selected = actions[..., None, None].expand(-1, -1, 1, hits.shape[-1])
    executed_hit = hits.gather(2, selected).squeeze(2)
    hit_probability = (probabilities[..., None] * hits).sum(2)
    executed_add = factors.additive.gather(2, actions[..., None]).squeeze(2).double()
    expected_add = (probabilities * factors.additive).sum(2)
    if factors.requires_all:
        realized_event = executed_hit.all(1)
        marginal_event = executed_hit * teammates_product(hit_probability)
        failures = (~executed_hit).long()
        teammates_succeeded = failures.sum(1, keepdim=True) == failures
        own_baseline_event = teammates_succeeded * hit_probability
    else:
        realized_event = executed_hit.any(1)
        teammates_miss = teammates_product((1 - hit_probability).clamp(0, 1))
        marginal_event = torch.where(executed_hit, 1., 1. - teammates_miss)
        teammate_hit = executed_hit.long().sum(1, keepdim=True) > executed_hit.long()
        own_baseline_event = torch.where(teammate_hit, 1., hit_probability)
    realized_events = realized_event.sum(-1) * factors.event_reward
    realized = realized_events + executed_add.sum(1)
    if method == 'marginal':
        other_add = expected_add.sum(1, keepdim=True) - expected_add
        per_agent = marginal_event.sum(-1) * factors.event_reward + executed_add + other_add
    elif method == 'difference':
        per_agent = (realized_events[:, None] - own_baseline_event.sum(-1) * factors.event_reward
                     + executed_add - expected_add)
    else:
        raise ValueError(method)
    return per_agent.float(), realized.float()


class NativeTargetOracle:
    """Derive per-agent outcomes for each action by stepping the actual native simulator."""
    def __init__(self, env, schema, task):
        self.env = env
        self.schema = schema
        self.name = task['scenario']
        scenario = env.scenario
        sizes = [space.n for space in env.action_space]
        if len(set(sizes)) != 1:
            raise ValueError('Target expectations require equal native action spaces.')
        self.n_actions = sizes[0]
        if (any(a.collide or a.action_script is not None for a in env.world.agents)
                or any(target.movable for target in env.world.landmarks) or env.world.joints):
            raise ValueError('The target factorization requires uncoupled motions and fixed landmarks.')
        if self.name == 'dispersion':
            if not scenario.share_reward or scenario.penalise_by_time:
                raise ValueError('Use native shared Dispersion collection rewards without a time penalty.')
        elif self.name == 'navigation':
            if scenario.collisions or not scenario.shared_rew:
                raise ValueError('Navigation requires collision-free independent agents and native shared rewards.')
        elif self.name != 'dropout':
            raise ValueError(f'No verified target factorization for {self.name}.')

    @torch.no_grad()
    def factors(self):
        lanes = self.env.num_envs
        n = len(self.env.agents)
        size = self.n_actions
        # In these collision-free scenarios each agent's next position and applied
        # force depend on its own action. Nine native joint steps cover all nine
        # choices for each agent while preserving the complete pre-action state.
        with isolated_simulator_rng():
            fork = tensor_fork(self.env, self.schema, size)
            labels = torch.arange(size).repeat(lanes)
            fork.step([labels.clone() for _ in range(n)])
        agents = fork.agents
        def per_agent(values):
            return torch.stack([v.reshape(lanes, size) for v in values], dim=1)
        if self.name == 'navigation':
            hits = per_agent([a.on_goal for a in agents]).unsqueeze(-1)
            progress = per_agent([a.pos_rew for a in agents])
            return TargetFactors(hits, progress, True, float(fork.scenario.final_reward))
        targets = fork.world.landmarks
        positions = torch.stack([a.state.pos for a in agents], 1)
        centers = torch.stack([v.state.pos for v in targets], 1)
        distances = torch.linalg.vector_norm(positions[:, :, None, :] - centers[:, None, :, :], dim=-1)
        radii = torch.tensor([[a.shape.radius + t.shape.radius for t in targets] for a in agents],
                             dtype=distances.dtype)
        hits = (distances < radii).reshape(lanes, size, n, len(targets)).transpose(1, 2)
        available = ~torch.stack([t.eaten for t in self.env.world.landmarks], dim=1)
        hits = hits & available[:, None, None, :]
        if self.name == 'dropout':
            effort = [torch.linalg.vector_norm(a.action.u, dim=-1) /
                      math.sqrt(fork.world.dim_p * (a.u_range * a.u_multiplier) ** 2) for a in agents]
            additive = -float(fork.scenario.energy_coeff) * per_agent(effort)
        else:
            additive = torch.zeros((lanes, n, size), dtype=distances.dtype)
        return TargetFactors(hits, additive, False, 1.)


class TargetRewardRunner(VectorRunner):
    """Use the archived runner and store just the exact per-agent training rewards."""
    oracle_class=NativeTargetOracle
    calculate_rewards=staticmethod(conditional_rewards)

    def __init__(self, args, logger, task, method):
        super().__init__(args, logger, task, 'team')
        self.method = method
        with isolated_simulator_rng():
            schema = make_world(task, self.batch_size + 1, args.seed)
            schema.step([torch.zeros(schema.num_envs, dtype=torch.long) for _ in range(self.n)])
        self.target_oracle = self.oracle_class(self.env, schema, task)

    def dispatch(self):
        if self.testing or next(iter(self.pending.values()))[0] != 'step':
            return super().dispatch()
        indices = list(self.pending)
        actions = torch.stack([torch.as_tensor(self.pending[i][1],dtype=torch.long) for i in indices])
        probabilities = self.batch['behavior_probs'][indices, self.t]
        factors = self.target_oracle.factors().rows(indices)
        per_agent, realized = self.calculate_rewards(factors, actions, probabilities, self.method)
        super().dispatch()
        native = torch.tensor([self.messages[i]['reward'] for i in indices])
        torch.testing.assert_close(realized, native, rtol=2e-5, atol=2e-5)
        self.batch.update({'collected_gt_reward': per_agent}, bs=indices, ts=self.t, mark_filled=False)
