"""Exact native Discovery rewards with two physics substeps and spherical contacts."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from vmas.scenarios.discovery import Scenario
from vmas.simulator.core import Sphere

from oracle import isolated_simulator_rng, tensor_fork
from target_oracle import TargetRewardRunner


def native_positions(env, actions, substeps):
    """Advance a disposable native fork, stopping before target removal or respawn."""
    if substeps not in (1, 2) or env.world._substeps != 2:
        raise ValueError("Discovery needs its two original physics substeps.")
    # The existing _sub_dt specifies the duration of each native substep.
    env.world._substeps = substeps
    for agent, labels in zip(env.agents, actions.T, strict=True):
        env._set_action(labels.reshape(-1, 1), agent)
    for agent in env.world.agents:
        env.scenario.env_process_action(agent)
    env.scenario.pre_step()
    env.world.step()
    env.scenario.post_step()
    return torch.stack([a.state.pos for a in env.agents], dim=1)


@lru_cache(maxsize=128)
def coloring(neighborhoods):
    """Give different labels to every pair that must be varied independently."""
    conflicts = [set() for _ in neighborhoods]
    for members in neighborhoods:
        for agent in members:
            conflicts[agent].update(i for i in members if i != agent)
    colors = [-1] * len(neighborhoods)
    for i in sorted(range(len(colors)), key=lambda j: -len(conflicts[j])):
        used = {colors[j] for j in conflicts[i]}
        colors[i] = next(c for c in range(len(colors)) if c not in used)
    return tuple(colors)


def remove_constant_axes(values, scope):
    """Remove a variable only when all its choices have identical outcomes."""
    ids = list(scope)
    for axis in reversed(range(len(ids))):
        first = values.take(0, axis=axis)
        if np.all(values == np.expand_dims(first, axis)):
            values = first
            ids.pop(axis)
    return tuple(ids), values


def target_tables(hits, threshold, n_actions):
    """Count simultaneous visitors, preserving dependence between their hits."""
    tables = []
    fixed_total = 0.
    for t in range(hits[0][1].shape[-1]):
        fixed_count = 0
        varying = []
        for scope, values in hits:
            ids, event = remove_constant_axes(values[..., t], scope)
            if ids:
                varying.append((ids, event))
            else:
                fixed_count += int(event)
        if fixed_count + len(varying) < threshold:
            continue
        if not varying:
            fixed_total += fixed_count / 2
            continue
        ids = tuple(sorted({i for subset, _ in varying for i in subset}))
        count = np.full((n_actions,) * len(ids), fixed_count, dtype=np.int16)
        for subset, event in varying:
            shape = tuple(n_actions if i in subset else 1 for i in ids)
            count += event.reshape(shape)
        payoff = np.where(count >= threshold, count * .5, 0.)
        subset, payoff = remove_constant_axes(payoff, ids)
        if subset:
            tables.append((subset, payoff))
        else:
            fixed_total += float(payoff)
    return fixed_total, tables


@dataclass
class DiscoveryFactors:
    lanes: list

    def rows(self, indices):
        return DiscoveryFactors([self.lanes[i] for i in indices])


def contract(values, scope, probs):
    for axis in reversed(range(len(scope))):
        values = np.tensordot(values, probs[scope[axis]], axes=(axis, 0))
    return float(values)


@torch.no_grad()
def conditional_discovery(factors, actions, probabilities, method):
    if method not in ('marginal', 'difference'):
        raise ValueError(method)
    p = probabilities.detach().double().numpy()
    p = p / p.sum(axis=-1, keepdims=True)
    fixed = actions.numpy()
    values = np.zeros(fixed.shape)
    realized = np.empty(len(factors.lanes))
    for lane, (constant, targets) in enumerate(factors.lanes):
        real = constant
        out = values[lane]
        if method == 'marginal':
            out[:] = constant
        for scope, target in targets:
            chosen = tuple(fixed[lane, i] for i in scope)
            observed = target[chosen]
            real += observed
            if method == 'marginal':
                mean = contract(target, scope, p[lane])
                out += mean
                for axis, i in enumerate(scope):
                    conditional = target.take(chosen[axis], axis=axis)
                    teammates = scope[:axis] + scope[axis+1:]
                    out[i] += contract(conditional, teammates, p[lane]) - mean
            else:
                for axis, i in enumerate(scope):
                    change_own = chosen[:axis] + (slice(None),) + chosen[axis+1:]
                    out[i] += observed - np.dot(target[change_own], p[lane, i])
        realized[lane] = real
    return torch.from_numpy(values).float(), torch.from_numpy(realized).float()


class NativeDiscoveryOracle:
    def __init__(self, env, schema, task):
        sc = env.scenario
        if (sc.reward.__code__ != Scenario.reward.__code__ or env.world._substeps != 2 or env.world.joints
                or not sc.shared_reward or sc.covering_rew_coeff != 1 or sc.time_penalty != 0
                or sc.agent_collision_penalty != 0 or len(sc._targets) != len(env.world.landmarks)
                or any(x.movable or not isinstance(x.shape, Sphere) for x in sc._targets)
                or any(not isinstance(a.shape, Sphere) or a.action_script or a.action.u_noise
                       for a in env.agents)):
            raise ValueError('Unvalidated simulator settings for Discovery expectations.')
        sizes = tuple(int(space.n) for space in env.action_space)
        if len(set(sizes)) != 1:
            raise ValueError('Discovery requires equal native action spaces.')
        self.env = env
        self.schema = schema
        self.size = sizes[0]
        self.threshold = sc._agents_per_target

    def neighborhoods(self):
        env = self.env
        lanes, n, size = env.num_envs, env.n_agents, self.size
        same = torch.arange(size).repeat(lanes)
        probe = tensor_fork(env, self.schema, size)
        first = native_positions(probe, same[:, None].expand(-1, n), 1)
        pos = first.reshape(lanes, size, n, 2).transpose(1, 2)
        # First-substep contact forces use the original positions. Every agent's
        # intermediate position is therefore indexed by its own native action.
        delta = pos[:, :, None, :, None, :] - pos[:, None, :, None, :, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        radii = torch.tensor([a.shape.circumscribed_radius() for a in env.agents])
        # An outward allowance can only cause extra enumeration near the boundary.
        coupled = (distance <= (radii[:, None] + radii[None, :] + 1e-6)[..., None, None]).any(dim=(-2, -1))
        return [tuple(tuple(np.flatnonzero(row).tolist()) for row in lane)
                for lane in coupled.numpy()]

    @torch.no_grad()
    def factors(self):
        with isolated_simulator_rng():
            return self._factors()

    def _factors(self):
        env = self.env
        lanes, n, size = env.num_envs, env.n_agents, self.size
        targets = torch.stack([target.state.pos for target in env.scenario._targets], dim=1)
        neighborhoods = self.neighborhoods()
        colors = [coloring(nb) for nb in neighborhoods]
        groups = defaultdict(list)
        for lane, color in enumerate(colors):
            groups[1+max(color)].append(lane)
        all_hits = [None] * lanes
        for num_colors, group in groups.items():
            total = size ** num_colors
            lane_colors = torch.tensor([colors[i] for i in group])
            group_ids = torch.tensor(group)
            strides = torch.tensor([size**j for j in reversed(range(num_colors))])
            panels = np.empty((len(group), total, n, targets.shape[1]), dtype=bool)
            # Each clone contains all robots and all targets. Distinct colors
            # cover the full joint action table in every relevant neighborhood.
            chunk = max(1, 1536 // len(group))
            for start in range(0, total, chunk):
                labels = (torch.arange(start, min(total, start+chunk))[:, None] // strides) % size
                copies = len(labels)
                rows = group_ids.repeat_interleave(copies)
                joint = labels[:, lane_colors].permute(1, 0, 2).reshape(-1, n)
                probe = tensor_fork(env, self.schema, copies, rows=rows)
                end = native_positions(probe, joint, 2)
                # Match the native scenario's own distance call and strict cutoff.
                hit = torch.cdist(end, targets.index_select(0, rows)) < env.scenario._covering_range
                panels[:, start:start+copies] = hit.reshape(len(group), copies, n, -1).numpy()
            for g, lane in enumerate(group):
                result = []
                for i, scope in enumerate(neighborhoods[lane]):
                    axes = [colors[lane][j] for j in scope]
                    cube = panels[g, :, i].reshape((size,)*num_colors + (-1,))
                    keep = tuple(slice(None) if c in axes else 0 for c in range(num_colors))
                    local = cube[keep]
                    ordered = sorted(axes)
                    perm = [ordered.index(c) for c in axes] + [len(axes)]
                    result.append((scope, local.transpose(perm)))
                all_hits[lane] = target_tables(result, self.threshold, size)
        return DiscoveryFactors(all_hits)


class DiscoveryRewardRunner(TargetRewardRunner):
    oracle_class = NativeDiscoveryOracle
    calculate_rewards = staticmethod(conditional_discovery)
