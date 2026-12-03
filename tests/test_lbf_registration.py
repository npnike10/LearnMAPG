from dataclasses import replace

import pytest

pytest.importorskip("lbforaging")

from gymnasium.envs.registration import registry

from envs.gymma import GymmaWrapper


@pytest.mark.parametrize("coop", [False, True])
def test_full_sight_five_food_default_overrides_installed_cap(monkeypatch, coop):
    env_id = "Foraging-15x15-3p-5f" + ("-coop" if coop else "") + "-v3"
    installed_spec = registry[env_id]
    incorrect_kwargs = dict(installed_spec.kwargs, max_num_food=3)
    monkeypatch.setitem(registry, env_id, replace(installed_spec, kwargs=incorrect_kwargs))

    env = GymmaWrapper(key=f"lbforaging:{env_id}", time_limit=50,
                       pretrained_wrapper=None, seed=1, common_reward=True,
                       reward_scalarisation="sum")
    try:
        native = env._env.unwrapped
        assert native.spec.kwargs["max_num_food"] == native.max_num_food == 5
        assert native.force_coop == coop
        assert env.get_obs_size() == 24
        obs, _ = env.reset(seed=1)
        assert len(obs[0]) == 24
    finally:
        env.close()
