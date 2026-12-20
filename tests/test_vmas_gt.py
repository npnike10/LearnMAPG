"""Check native VMAS ground-truth rewards against independent simulator calls."""

from copy import deepcopy
from itertools import product

import pytest
import torch

vmas = pytest.importorskip("vmas")

from envs.gymma import reward_aggregation
from utils.reward_oracles.vmas import VMASRewardOracle
from utils.reward_oracles.vmas_fork import tensor_fork


SCENARIOS = (
    "dispersion", "dropout", "simple", "simple_adversary", "simple_crypto",
    "simple_push", "simple_reference", "simple_speaker_listener", "simple_spread",
    "simple_tag", "simple_world_comm",
)


def native(name, size, **options):
    env = vmas.make_env(
        name, num_envs=size, seed=42, device="cpu", continuous_actions=False,
        dict_spaces=False, terminated_truncated=True, **options,
    )
    env.reset()
    return env


def step(env, actions):
    return env.step([a[:, None].clone() for a in actions.T])


@pytest.mark.parametrize("name", SCENARIOS)
def test_fork_preserves_live_state_and_static_dimensions(name):
    env = native(name, 2)
    schema = native(name, 3)
    for world in (env, schema):
        step(world, torch.zeros(world.num_envs, world.n_agents, dtype=torch.long))
    original = deepcopy(env)
    sizes = torch.tensor([s.n for s in env.action_space])
    choices = torch.arange(2 * env.n_agents).reshape(2, -1) % sizes
    rows = torch.tensor([1, 0, 1, 0, 1])
    fork = tensor_fork(env, schema, rows=rows)
    actual = step(fork, choices[rows])
    expected = step(original, choices)
    for batch, reference in zip(actual[:2], expected[:2], strict=True):
        for values, source in zip(batch, reference, strict=True):
            torch.testing.assert_close(values, source[rows], rtol=0, atol=0)
    torch.testing.assert_close(step(env, choices), expected, rtol=0, atol=0)


def place_contacts(env, name):
    """Make rewards sensitive to movement, including shared and opposing contacts."""
    if name in {"dispersion", "dropout"}:
        for agent in env.agents:
            agent.state.pos.zero_()
        for target in env.world.landmarks:
            target.state.pos.fill_(0.5)
        last = env.world.landmarks[-1]
        last.state.pos[:, 0] = env.agents[0].shape.radius + last.shape.radius
        last.state.pos[:, 1] = 0
        if name == "dispersion":
            env.world.landmarks[0].state.pos.copy_(-last.state.pos)
            env.world.landmarks[0].eaten[1] = True
    if name in {"simple_world_comm", "simple_tag", "simple_spread"}:
        for obj in env.world.landmarks:
            obj.state.pos.fill_(-0.55)
        positions = {
            "simple_world_comm": [[.12, 0], [.4, .119], [-.121, 0], [.4, -.118], [0, 0], [.4, 0]],
            "simple_tag": [[.125, 0], [0, .126], [-.121, 0], [0, 0]],
            "simple_spread": [[.30, 0], [-.301, 0], [0, 0]],
        }
        for agent, position in zip(env.agents, positions[name]):
            agent.state.pos[:] = torch.tensor(position)


def native_expectations(env, actions, prob, aggregation):
    """Brute force on unchanged native batch sizes, independent of the fork helper."""
    n = env.n_agents
    p = prob.double()
    p /= p.sum(-1, keepdim=True)
    supports = [agent.nonzero().flatten().tolist() for agent in p.any(0)]
    marginal = torch.zeros_like(actions, dtype=torch.double)
    baseline = torch.zeros_like(marginal)
    real = torch.zeros(env.num_envs, dtype=torch.double)
    for choice in product(*supports):
        joint = torch.tensor(choice).expand_as(actions)
        values = step(deepcopy(env), joint)[1]
        team = sum(value.double() for value in values)
        if aggregation == "mean":
            team /= n
        equal = actions == joint
        weights = p[:, torch.arange(n), list(choice)]
        real[equal.all(1)] = team[equal.all(1)]
        for focal in range(n):
            others = torch.arange(n) != focal
            marginal[:, focal] += team * equal[:, focal] * weights[:, others].prod(-1)
            baseline[:, focal] += team * weights[:, focal] * equal[:, others].all(-1)
    return real, marginal, real[:, None] - baseline


@pytest.mark.parametrize("name,options,aggregation", [
    *((name, {}, "sum") for name in SCENARIOS),
    ("dispersion", {"n_agents": 3, "n_food": 10, "penalise_by_time": True}, "sum"),
    ("dispersion", {"n_agents": 3, "share_reward": True, "penalise_by_time": True}, "mean"),
    ("dropout", {"n_agents": 2, "energy_coeff": 0.3, "start_same_point": True}, "mean"),
    ("simple_world_comm", {"num_adversaries": 0, "num_good_agents": 3}, "mean"),
])
def test_conditional_rewards_against_full_native_joint_support(name, options, aggregation):
    env = native(name, 2, **options)
    oracle = VMASRewardOracle(env, name, 42, options, reward_aggregation(aggregation))
    place_contacts(env, name)
    # Two non-uniform, non-contiguous choices per agent. Enumerate all their
    # combinations with separate VMAS calls at the original batch size.
    counts = torch.tensor([space.n for space in env.action_space])
    probs = torch.zeros(2, env.n_agents, counts.max())
    probs[:, :, 0] = torch.linspace(.1, .8, env.n_agents)
    probs[1, :, 0] = 1 - probs[0, :, 0]
    probs[:, torch.arange(env.n_agents), counts - 1] = 1 - probs[:, :, 0]
    executed = torch.arange(2 * env.n_agents).reshape(2, -1) % 2 * (counts - 1)
    if name in {"dispersion", "dropout"}:
        # One agent can make or break success, then several share the food.
        executed[0, 1:] = 0
        executed[0, 0] = counts[0] - 1
        executed[1] = counts - 1
    team, marginal, difference = native_expectations(env, executed, probs, aggregation)
    for method, expected in (("marginal", marginal), ("difference", difference)):
        values, actual = oracle.rewards([0, 1], executed, probs.requires_grad_(), method)
        assert not values.requires_grad
        torch.testing.assert_close(actual, team, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(values, expected, atol=1e-6, rtol=1e-6)
        selected, _ = oracle.rewards([1], executed[1:], probs[1:], method)
        torch.testing.assert_close(selected, expected[1:], atol=1e-6, rtol=1e-6)
    if name in {"dispersion", "dropout", "simple_spread", "simple_world_comm", "simple_tag"}:
        assert difference.abs().max() > 1e-5, "contact test failed to exercise alternative actions"


def test_reject_unsupported_scenarios_and_invalid_policies():
    env = native("balance", 1)
    with pytest.raises(ValueError, match="No verified VMAS"):
        VMASRewardOracle(env, "balance", 42, {}, sum)
    env = native("simple_speaker_listener", 1)
    oracle = VMASRewardOracle(env, "simple_speaker_listener", 42, {}, sum)
    actions = torch.zeros(1, 2, dtype=torch.long)
    p = torch.zeros(1, 2, 27)
    p[:, :, 0] = 1
    for bad in (p * 0, p.roll(1, -1), p * float("nan"), 0.5 * (p + p.roll(-1, -1))):
        with pytest.raises(ValueError, match="Invalid masked"):
            oracle.rewards([0], actions, bad, "marginal")
