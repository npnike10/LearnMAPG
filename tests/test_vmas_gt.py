"""Check native VMAS ground-truth rewards against independent simulator calls."""

from copy import deepcopy

import pytest
import torch

vmas = pytest.importorskip("vmas")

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
