from contextlib import ExitStack
import datetime
import os
from os.path import dirname, abspath
import pprint
import shutil
import time
import threading
from types import SimpleNamespace as SN

import numpy as np
import torch as th

from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from utils.general_reward_support import test_alg_config_supports_reward
from utils.logging import Logger, safe_filename
from utils.run_control import RunControl
from utils.timehelper import time_left, time_str


def run(_run, _config, _log):
    # check args sanity
    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = "cuda" if args.use_cuda else "cpu"
    assert test_alg_config_supports_reward(
        args
    ), "The specified algorithm does not support the general reward setup. Please choose a different algorithm or set `common_reward=True`."

    # setup loggers
    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config, indent=4, width=1)
    _log.info("\n\n" + experiment_params + "\n")

    # configure tensorboard logger
    # unique_token = "{}__{}".format(args.name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    try:
        map_name = _config["env_args"]["map_name"]
    except:
        map_name = _config["env_args"]["key"]
    # the token names folders (models, tensorboard logs), so it must be a valid
    # folder name on every platform: Windows refuses the colons of an environment
    # key and of the time
    unique_token = safe_filename(
        f"{_config['name']}_seed{_config['seed']}_{map_name}_{datetime.datetime.now()}"
    )

    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(
            dirname(dirname(abspath(__file__))), "results", "tb_logs"
        )
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    if args.use_wandb:
        logger.setup_wandb(
            _config, args.wandb_team, args.wandb_project, args.wandb_mode
        )

    # sacred is on by default
    logger.setup_sacred(_run)

    # Run and train
    run_sequential(args=args, logger=logger)

    # Finish logging
    logger.finish()

    # Clean up after finishing
    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")

    # Making sure framework really exits
    # os._exit(os.EX_OK)


def _run_evaluation_batches(args, runner):
    """Each runner call completes one batch of episodes."""
    seed = getattr(args, "test_seed", None)
    # MAPPO samples even in test mode. Seed the evaluation once, then restore
    # the training policy's CPU and (when used) current CUDA generator.
    devices = [th.cuda.current_device()] if seed is not None and args.use_cuda else []
    with th.random.fork_rng(devices=devices, enabled=seed is not None):
        if seed is not None:
            th.random.default_generator.manual_seed(seed)
            if devices:
                th.cuda.manual_seed(seed)
        for _ in range(max(1, args.test_nepisode // runner.batch_size)):
            runner.run(test_mode=True)


def evaluate_sequential(args, runner):
    _run_evaluation_batches(args, runner)

    if args.save_replay:
        runner.save_replay()

    runner.close_env()


def run_sequential(args, logger):
    with ExitStack() as resources:
        return _run_sequential(args, logger, resources)


def _run_sequential(args, logger, resources):
    learned_dae = args.learner == "dae_mappo"
    if learned_dae:
        if args.mac != "recorded_mappo_mac" or args.agent_output_type != "pi_logits":
            raise ValueError("DAE-MAPPO requires a recorded categorical policy")
        if (getattr(args, "gt_reward", None) or getattr(args, "ground_truth_reward_oracle", None)
                or getattr(args, "use_lbf_ground_truth_reward", False)):
            raise ValueError("Learned DAE-MAPPO does not use a reward oracle")
        if not args.batch_size_run == args.batch_size == args.buffer_size:
            raise ValueError("DAE-MAPPO requires fresh rollouts (batch_size_run = batch_size = buffer_size)")
    dae_gt = args.learner == "dae_mappo_gt"
    backend = getattr(args, "parallel_backend", "subprocess")
    collected_gt = args.learner == "collected_mappo_gt" or (dae_gt and backend == "vmas")
    replay_gt = args.learner == "drmappo_gt" or (dae_gt and not collected_gt)
    if replay_gt:
        # Older LBF run configs predate named oracle selection.
        oracle_name = getattr(args, "ground_truth_reward_oracle", None)
        if not oracle_name and not dae_gt and getattr(args, "use_lbf_ground_truth_reward", False):
            oracle_name = args.ground_truth_reward_oracle = "lbf"
        if not oracle_name:
            raise ValueError(f"{args.learner} requires a ground_truth_reward_oracle.")
        args.use_lbf_ground_truth_reward = oracle_name == "lbf"
        if oracle_name == "rware":
            args.env_args["neural_reward_context"] = True

    env = getattr(args, "env", None)
    native_batches = {"jumanji", "smax"}
    if env in native_batches or backend in native_batches:
        if env != backend:
            expected = env if env in native_batches else backend
            raise ValueError(f"Use env={expected} with parallel_backend={expected}")
    elif backend != "subprocess" and args.runner != "parallel":
        raise ValueError("A custom parallel_backend requires runner=parallel")

    if dae_gt or collected_gt:
        if args.mac != "mappo_gt_mac" or args.agent_output_type != "pi_logits":
            raise ValueError("MAPPO-GT requires a recorded categorical policy")
    if collected_gt:
        if backend != "vmas" or not args.common_reward:
            raise ValueError("Collected MAPPO-GT requires native VMAS and a common reward")
        if dae_gt and (getattr(args, "gt_reward", None) != "difference"
                       or getattr(args, "ground_truth_reward_oracle", None)):
            raise ValueError("Native DAE requires gt_reward=difference and no replay oracle")
        if getattr(args, "gt_reward", None) not in {"marginal", "difference"}:
            raise ValueError("Collected MAPPO-GT requires gt_reward=marginal or difference")

    # Init runner so we can get env info
    control = RunControl.from_env(args, resources)
    runner = r_REGISTRY[args.runner](args=args, logger=logger)
    if control is not None:
        resources.callback(runner.close_env)

    # Set up schemes and groups here
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.episode_limit = env_info["episode_limit"]
    if getattr(args, "use_lbf_ground_truth_reward", False):
        assert env_info.get(
            "lbf_gt_reward_available", False
        ), "LBF ground-truth reward requires an LBF env exposing internal state."
        args.lbf_field_shape = tuple(env_info["lbf_field_shape"])
        args.lbf_reward_penalty = env_info["lbf_penalty"]
        args.lbf_normalize_reward = env_info["lbf_normalize_reward"]

    # Default/Base scheme
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.int,
        },
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    # For individual rewards in gymmai reward is of shape (1, n_agents)
    if args.common_reward:
        scheme["reward"] = {"vshape": (1,)}
    else:
        scheme["reward"] = {"vshape": (args.n_agents,)}
    if getattr(args, "use_lbf_ground_truth_reward", False):
        field_flat = int(np.prod(args.lbf_field_shape))
        scheme.update(
            {
                "lbf_field": {"vshape": (field_flat,), "dtype": th.int32},
                "lbf_agent_positions": {
                    "vshape": (args.n_agents, 2),
                    "dtype": th.int32,
                },
                "lbf_agent_levels": {"vshape": (args.n_agents,), "dtype": th.int32},
                "lbf_food_spawned": {"vshape": (1,)},
            }
        )
    if args.learner == "learnmaa2c_neural_gt_learner":
        scheme["warmup_transition"] = {"vshape": (1,), "dtype": th.uint8}
    if replay_gt or collected_gt or learned_dae:
        scheme["behavior_probs"] = {"vshape": (args.n_actions,), "group": "agents"}
    if collected_gt:
        scheme["collected_gt_reward"] = {"vshape": (args.n_agents,)}
    if replay_gt or args.learner == "learnmaa2c_neural_gt_learner" or (
        args.learner == "drmaa2c_gt_learner"
        and getattr(args, "ground_truth_reward_oracle", None) in {"rware", "lbf"}
    ):
        args.reward_oracle_spec = env_info.get("reward_oracle_spec")
        args.reward_oracle_limit = env_info.get("reward_oracle_limit")
        if args.reward_oracle_spec:
            scheme["reward_oracle_context"] = {"vshape": (args.reward_oracle_spec['length'],), "dtype": th.float64}
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

    buffer = ReplayBuffer(
        scheme,
        groups,
        args.buffer_size,
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device="cpu" if args.buffer_cpu_only else args.device,
    )

    # Setup multiagent controller here
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

    # Give runner the scheme
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    # Learner
    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
    if hasattr(learner, "close"):
        resources.callback(learner.close)

    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path != "":
        timesteps = []
        timestep_to_load = 0

        if not os.path.isdir(args.checkpoint_path):
            logger.console_logger.info(
                "Checkpoint directiory {} doesn't exist".format(args.checkpoint_path)
            )
            return

        # Go through all files in args.checkpoint_path
        for name in os.listdir(args.checkpoint_path):
            full_name = os.path.join(args.checkpoint_path, name)
            # Check if they are dirs the names of which are numbers
            if os.path.isdir(full_name) and name.isdigit():
                timesteps.append(int(name))

        if args.load_step == 0:
            # choose the max timestep
            timestep_to_load = max(timesteps)
        else:
            # choose the timestep closest to load_step
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))

        model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        runner.t_env = getattr(learner, "restored_t_env", timestep_to_load)

        if args.evaluate or args.save_replay:
            runner.log_train_stats_t = runner.t_env
            evaluate_sequential(args, runner)
            logger.log_stat("episode", runner.t_env, runner.t_env)
            logger.print_recent_stats()
            logger.console_logger.info("Finished Evaluation")
            return

    # start training
    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    start_time = time.time()
    last_time = start_time

    limit = control.limit if control is not None else args.t_max
    logger.console_logger.info("Beginning training for {} timesteps".format(limit))

    if getattr(args, "test_initial", False) and runner.t_env == 0:
        _run_evaluation_batches(args, runner)
        last_test_T = 0
        if control is not None:
            control.evaluated(runner.t_env, logger)

    # Ordinary runs retain the original inclusive stopping condition.
    while (runner.t_env < limit if control is not None else runner.t_env <= limit):
        # Run for a whole episode at a time
        episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(args.batch_size):
            episode_sample = buffer.sample(args.batch_size)

            # Truncate batch to only filled timesteps
            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]

            if episode_sample.device != args.device:
                episode_sample.to(args.device)

            learner.train(episode_sample, runner.t_env, episode)

        # Execute test runs once in a while
        due = (control.due(runner.t_env) if control is not None else
               (runner.t_env - last_test_T) / args.test_interval >= 1.0)
        if due:
            logger.console_logger.info(
                "t_env: {} / {}".format(runner.t_env, limit)
            )
            logger.console_logger.info(
                "Estimated time left: {}. Time passed: {}".format(
                    time_left(last_time, last_test_T, runner.t_env, limit),
                    time_str(time.time() - start_time),
                )
            )
            last_time = time.time()

            last_test_T = runner.t_env
            _run_evaluation_batches(args, runner)
            if control is not None and not control.evaluated(runner.t_env, logger):
                logger.console_logger.info("Stopped at evaluation requested by parent")
                return

        if args.save_model and (
            runner.t_env - model_save_time >= args.save_model_interval
            or model_save_time == 0
        ):
            model_save_time = runner.t_env
            save_path = os.path.join(
                args.local_results_path, "models", args.unique_token, str(runner.t_env)
            )
            # "results/models/{}".format(unique_token)
            os.makedirs(save_path, exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))

            # learner should handle saving/loading -- delegate actor save/load to mac,
            # use appropriate filenames to do critics, optimizer states
            learner.save_models(save_path)

            if args.use_wandb and args.wandb_save_model:
                wandb_save_dir = os.path.join(
                    logger.wandb.dir, "models", args.unique_token, str(runner.t_env)
                )
                os.makedirs(wandb_save_dir, exist_ok=True)
                for f in os.listdir(save_path):
                    shutil.copyfile(
                        os.path.join(save_path, f), os.path.join(wandb_save_dir, f)
                    )

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    if getattr(args, "test_final", False):
        logger.log_stat("training_elapsed_seconds", time.time() - start_time, runner.t_env)
    if getattr(args, "test_final", False) and last_test_T != runner.t_env:
        _run_evaluation_batches(args, runner)

    if control is None:
        runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):
    # set CUDA flags
    # config["use_cuda"] = True # Use cuda whenever possible!
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning(
            "CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!"
        )

    if config.get("test_seed") is not None:
        # Seeded runners validate the exact budget before starting any workers.
        return config
    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (
            config["test_nepisode"] // config["batch_size_run"]
        ) * config["batch_size_run"]

    return config
