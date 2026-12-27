"""Environment execution for ParallelRunner. All step outputs follow active row order."""

from functools import partial
from multiprocessing import Pipe, Process
from typing import NamedTuple

from envs import REGISTRY as env_REGISTRY
from envs import register_smac, register_smacv2


class EnvStep(NamedTuple):
    observations: dict
    rewards: list
    terminated: list
    truncated: list
    infos: list


def episode_end(terminated, truncated, info, truncation_as_termination):
    """Return whether to stop collection and whether to stop bootstrapping."""
    done = terminated or truncated
    if truncation_as_termination:
        return done, done
    # Older EPyMARL adapters return a single done flag and mark a timeout
    # in info. Explicit simultaneous Gymnasium flags always retain the goal.
    if terminated and not truncated and info.get("episode_limit") is True:
        return True, False
    return done, terminated


# Reserve the lowest block for evaluation and one block per training seed.
_SEED_BLOCK = 1 << 30


def validate_episode_seeds(args):
    base = getattr(args, "test_seed", None)
    if base is None:
        return
    if (args.env != "pogema" or args.env_args.get("map_generator") != "toolbox_random"
            or args.env_args.get("on_target") != "restart"):
        raise ValueError("test_seed requires fixed-length POGEMA Lifelong Random episodes")
    if (type(args.test_nepisode) is not int or type(args.batch_size_run) is not int
            or args.batch_size_run <= 0 or args.test_nepisode <= 0
            or args.test_nepisode % args.batch_size_run):
        raise ValueError("Seeded test_nepisode must be a positive multiple of batch_size_run")
    if type(base) is not int or base < 0 or base + args.test_nepisode > _SEED_BLOCK:
        raise ValueError("Evaluation seeds must be integers in [0, 2**30)")
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError("Training seed must be an integer in [0, 2**32)")


def episode_reset_kwargs(runner, test_mode):
    """The first seed of a batch. The subprocess backend adds the row index."""
    base = getattr(runner.args, "test_seed", None)
    if base is None:
        return {}
    if test_mode:
        # Both runners clear the list after each complete evaluation.
        return {"seed": base + len(runner.test_returns)}
    # Lifelong episodes always reach the limit, including on checkpoint resume.
    episode, remainder = divmod(runner.t_env, runner.episode_limit)
    if remainder or episode + runner.batch_size > _SEED_BLOCK:
        raise ValueError("Cannot determine the training episode from t_env")
    return {"seed": (runner.args.seed + 1) * _SEED_BLOCK + episode}


class SubprocessBackend:
    """One Gymma or other MultiAgentEnv per worker, as in the original runner."""

    def __init__(self, args):
        self.batch_size = args.batch_size_run
        # Make subprocesses for the envs
        self.parent_conns, self.worker_conns = zip(
            *[Pipe() for _ in range(self.batch_size)]
        )

        # registering both smac and smacv2 causes a pysc2 error
        # --> dynamically register the needed env
        if args.env == "sc2":
            register_smac()
        elif args.env == "sc2v2":
            register_smacv2()
        elif args.env == "pogema" and args.env_args.get("map_generator") is not None:
            from envs.pogema_wrapper import PogemaWrapper

            PogemaWrapper.validate_config(**args.env_args)

        env_fn = env_REGISTRY[args.env]
        env_args = [args.env_args.copy() for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            env_args[i]["seed"] += i
            env_args[i]["common_reward"] = args.common_reward
            env_args[i]["reward_scalarisation"] = args.reward_scalarisation
        self.ps = [
            Process(
                target=env_worker,
                args=(worker_conn, CloudpickleWrapper(partial(env_fn, **env_arg))),
            )
            for env_arg, worker_conn in zip(env_args, self.worker_conns)
        ]

        for p in self.ps:
            p.daemon = True
            p.start()

        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()

    def reset(self, fields, seed=None):
        for row, conn in enumerate(self.parent_conns):
            conn.send(("reset", None if seed is None else seed + row))
        return self._observations([conn.recv() for conn in self.parent_conns], fields)

    @staticmethod
    def _observations(rows, fields):
        return {key: [row[key] for row in rows] for key in fields}

    def step(self, active, actions, fields):
        for idx, action in zip(active, actions.cpu().numpy()):
            self.parent_conns[idx].send(("step", action))
        rows = [self.parent_conns[idx].recv() for idx in active]
        return EnvStep(
            self._observations(rows, fields),
            [row["reward"] for row in rows],
            [row["terminated"] for row in rows],
            [row["truncated"] for row in rows],
            [row["info"] for row in rows],
        )

    def render(self):
        self.parent_conns[0].send(("render", None))

    def save_replay(self):
        self.parent_conns[0].send(("save_replay", None))

    def close(self):
        for conn in self.parent_conns:
            conn.send(("close", None))

    def get_stats(self):
        for conn in self.parent_conns:
            conn.send(("get_stats", None))
        return [conn.recv() for conn in self.parent_conns]


def env_worker(remote, env_fn):
    # Make environment
    env = env_fn.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            actions = data
            # Take a step in the environment
            _, reward, terminated, truncated, env_info = env.step(actions)
            # Return the observations, avail_actions and state to make the next action
            state = env.get_state()
            avail_actions = env.get_avail_actions()
            obs = env.get_obs()
            step_payload = {
                # Data for the next timestep needed to pick an action
                "state": state,
                "avail_actions": avail_actions,
                "obs": obs,
                # Rest of the data for the current timestep
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": env_info,
            }
            if hasattr(env, "get_lbf_ground_truth_state"):
                lbf_data = env.get_lbf_ground_truth_state()
                if lbf_data is not None:
                    step_payload.update(lbf_data)
            if hasattr(env, 'get_reward_oracle_context'):
                context = env.get_reward_oracle_context()
                if context is not None: step_payload['reward_oracle_context'] = context
            remote.send(step_payload)
        elif cmd == "reset":
            if data is None:
                env.reset()
            else:
                env.reset(seed=data)
            reset_payload = {
                "state": env.get_state(),
                "avail_actions": env.get_avail_actions(),
                "obs": env.get_obs(),
            }
            if hasattr(env, "get_lbf_ground_truth_state"):
                lbf_data = env.get_lbf_ground_truth_state()
                if lbf_data is not None:
                    reset_payload.update(lbf_data)
            if hasattr(env, 'get_reward_oracle_context'):
                context = env.get_reward_oracle_context()
                if context is not None: reset_payload['reward_oracle_context'] = context
            remote.send(reset_payload)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_env_info":
            remote.send(env.get_env_info())
        elif cmd == "get_stats":
            remote.send(env.get_stats())
        elif cmd == "render":
            env.render()
        elif cmd == "save_replay":
            env.save_replay()
        else:
            raise NotImplementedError


class CloudpickleWrapper:
    """
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)
