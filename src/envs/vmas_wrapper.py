from pathlib import Path

import gymnasium as gym

import vmas


def make_discrete_vmas(env_name, num_envs, **kwargs):
    return vmas.make_env(
        env_name, num_envs=num_envs, continuous_actions=False,
        dict_spaces=False, terminated_truncated=True, **kwargs,
    )


def compress_info(info):
    if any(isinstance(i, dict) for i in info.values()):
        return {f"{key}/{k}": v for key, i in info.items() for k, v in i.items()}
    return info


class VMASWrapper(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10,
    }

    def __init__(self, env_name, render_mode=None, wrapper_kwargs=None, **kwargs):
        # VMAS' Gymnasium wrapper owns the render mode.
        options = dict(wrapper_kwargs or {})
        if render_mode is not None:
            options["render_mode"] = render_mode
        self._env = make_discrete_vmas(
            env_name, 1, wrapper="gymnasium", wrapper_kwargs=options, **kwargs,
        )

        self.n_agents = self._env.unwrapped.n_agents

        self.action_space = self._env.action_space
        self.observation_space = self._env.observation_space

    def reset(self, *args, **kwargs):
        obss, info = self._env.reset(*args, **kwargs)
        return obss, compress_info(info)

    def render(self):
        # VMAS' gymnasium wrapper renders in the mode set on construction (e.g.
        # by adding `render_mode` to `env_args`, default "human")
        return self._env.render()

    def step(self, actions):
        obss, rews, done, truncated, info = self._env.step(actions)
        return obss, rews, done, truncated, compress_info(info)

    def close(self):
        return self._env.close()


# import all files within the pettingzoo library that match "**/*_v?.py" underneath library of pettingzoo
envs = Path(vmas.__path__[0]).glob("scenarios/**/*.py")
for env in envs:
    if "__" in env.stem:
        continue
    name = env.stem
    gym.register(
        f"vmas-{name}",
        entry_point="envs.vmas_wrapper:VMASWrapper",
        kwargs={
            "env_name": name,
        },
    )
