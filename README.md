# LearnMAA2C

LearnMAA2C trains cooperative multi-agent policies with per-agent potential-based reward shaping. The tabular learner solves a generalized eigenvalue problem for each agent using an exact dynamics model. StageGate and Micro-LBF provide examples with known dynamics and reward oracles.

| Branch | Experiment |
| --- | --- |
| `main` | Exact tabular LearnMAA2C and the comparison learners |
| `feat/learnmaa2c-non-tabular-variant` | Neural potentials with model-based sampled expectations or exact StageGate expectations |
| `feat/learnmaa2c-feature-rep` | Neural variants plus a GEP on raw state features or a learned predictive representation |

The project builds on [EPyMARL](https://github.com/uoe-agents/epymarl) and PyMARL. Hamid Osooli and Niket Parikh contributed the project code and experiments in the source repository. See [LICENSE](LICENSE), [NOTICE](NOTICE), and the [upstream citation guidance](https://github.com/uoe-agents/epymarl/tree/d9785f99ab8ded97d90be651d34b3b973ccc92dd#citing-epymarl-and-pymarl).

## Quick start

After installing the dependencies below, run a small StageGate experiment on CPU from the repository root.

```sh
python src/main.py --config=learnmaa2c_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with \
  env_args.n_agents=3 env_args.time_limit=8 t_max=16 batch_size_run=2 batch_size=2 \
  buffer_size=2 test_nepisode=2 use_cuda=False use_wandb=False save_model=False seed=7
```

## Installing Dependencies

To install the dependencies for the codebase, clone this repo and run:
```sh
pip install -r requirements.txt
```

To install a set of supported environments, you can use the provided `env_requirements.txt`:
```sh
pip install -r env_requirements.txt
```
This will automatically install all of the environments supported by epymarl plus the dev branch from gym_multigrid. For other branches use the following example:

```sh
pip install --force-reinstall --no-cache-dir git+https://github.com/LIRA-illinois/gym-multigrid.git@152-dev-cm-update
```
**Note**: In our experiments (Python v3.12.8 for reference), we found it necessary to reinstall rtree and upgrade protobuf (for wandb) after these steps for the experiments to run successfully. It can be done via the line
```sh
pip install --force-reinstall rtree
pip install protobuf==4.22.0
```
We recommend using Python 3.10. If you face an error regarding pkg_resources import failure, try
```sh
python -m pip install "setuptools<81" wheel
```

## Run instructions

As an example, to run an experiment with mappo in team navigation task for the gym multigrid and seed 9405 use the following command:

gym_multigrid:
```sh
python3 src/main.py --config=mappo --env-config=gym_multigrid with env_args.key="multigrid-team-navigation-5-task-v0" seed=9405
```
For further control over the environment parameters or trying with a gym_multigrid environment other than team navigation, edit them in the following:

`src/config/envs/gym_multigrid.yaml`

Similarly for different algorithms such as mappo edit the following:

`src/config/algs/mappo.yaml`

# Points on running experiments

When running an experiment make sure to change the `save_model` in `src/config/default.yaml` to `True`. To enable W&B, load your local settings as described below. Also make sure to change `save_replay_` in `src/config/envs/gym_multigrid.yaml` to `False` for faster computation.

# Saving replay videos for gym_multigrid

After saving a model it will be saved in an address such as `results/models/mappo_seed21490400_multigrid-team-navigation-5-task-v0_2025-05-12 15:11:53.637391`. To save replays from model change the `checkpoint_path` to the saved model directory, and the values for `evaluate`and `render` in `src/config/default.yaml`  and `save_replay_` to `True`, then use the following command:

```sh
python3 src/main.py --config=mappo --env-config=gym_multigrid with env_args.key="multigrid-team-navigation-5-task-v0"
```

## Experiment Configurations

EPyMARL defines yaml configuration files for algorithms and environments under `src/config`. `src/config/default.yaml` defines default values for a range of configuration options, including experiment information (`t_max` for number of timesteps of training etc.) and algorithm hyperparameters.

Further environment configs (provided to the main script via `--env-config=...`) can be found in `src/config/envs`. Algorithm configs specifying algorithms and their hyperparameters (provided to the main script via `--config=...`) can be found in `src/config/algs`. To change hyperparameters or define a new algorithm, you can modify these yaml config files or create new ones.

For instructions on making a new environment compatible with the ground-truth
reward oracle used by `drmaa2c_gt`, see
[`docs/DRMAA2C_GT_ENV_GUIDE.md`](docs/DRMAA2C_GT_ENV_GUIDE.md).

For LearnMAA2C-GT usage, supported environments, and assumptions, see
[`docs/LEARNMAA2C_GT.md`](docs/LEARNMAA2C_GT.md). Its complete algorithm
specification is in [`docs/LEARNMAA2C_GT_SPEC.md`](docs/LEARNMAA2C_GT_SPEC.md).

For exact-reference policy-gradient MSE, bias, and variance logging across
MAA2C, DRMAA2C-GT, and LearnMAA2C-GT, see
[`docs/PG_DIAGNOSTICS.md`](docs/PG_DIAGNOSTICS.md).

## Run a hyperparameter search using wandb sweep

The DrMAA2C StageGate sweep uses the search space and evaluation metric in its YAML file.
```sh
wandb sweep --project your_project_name src/search.config.wandb.drmaa2c_gt_stage_gate_mmdp.yaml
```
## Cheatsheet for running experiments in different environments

You can choose between available GPUs by adding `CUDA_VISIBLE_DEVICES=#` in the beginning of your command. `nohup` will save logs into `nohup.out`, and `&` runs it in the background.

# MPE
```sh
nohup python3 src/main.py --config=qmix --env-config=gymma with env_args.time_limit=25 env_args.key="pz-mpe-simple-spread-v3" &
```

```sh
CUDA_VISIBLE_DEVICES=2 nohup python3 src/main.py --config=mappo --env-config=gymma with env_args.time_limit=25 env_args.key=pz-mpe-simple-spread-v3 &
```

```sh
CUDA_VISIBLE_DEVICES=0 nohup python3 src/main.py --config=drreinforcer --env-config=gymma with env_args.time_limit=25 env_args.key=pz-mpe-simple-spread-v3 &
```

# MATRIX GAMES
```sh
nohup python3 src/main.py --config=mappo --env-config=gymma with env_args.time_limit=25 env_args.key="matrixgames:penalty-100-nostate-v0" &
```

The local sequential matrix game is registered as `NStepMatrixGame-v0` and is
separate from the external `matrixgames:*` environments:
```sh
python3 src/main.py --config=mappo --env-config=n_step_matrix_game
```

# STAGE-GATE MMDP

The local stage-gate MMDP is registered as `StageGateMMDP-v0`. It has one
active agent per stage, advances only when that agent selects the matching
stage action, and otherwise stalls:
```sh
python3 src/main.py --config=mappo --env-config=stage_gate_mmdp with seed=1
```

To train with the exact ground-truth difference-reward oracle:
```sh
python3 src/main.py --config=drmaa2c_gt_stage_gate_mmdp \
  --env-config=stage_gate_mmdp with seed=1
```

The default Stage-Gate configuration uses 16 agents and a 50-step limit. The
`time_limit` argument is the single episode-horizon setting; Gymma passes it
to both the environment and its outer time-limit wrapper.
`reward_scalarisation=mean` can be supplied to use a unit team reward for a
successful final-stage transition instead of a reward of 16 under `sum`.
Stages are indexed `0` through `N - 1`; stage `N` is the terminal state, not
an agent or action index. The DRMAA2C-GT oracle safely assigns zero reward to
terminal and replay-padding rows; its full input contract is documented in
[`docs/DRMAA2C_GT_ENV_GUIDE.md`](docs/DRMAA2C_GT_ENV_GUIDE.md).

# SMAC

```sh
python src/main.py --config=qmix --env-config=sc2 with env_args.map_name=3m
python src/main.py --config=qmix --env-config=smaclite with env_args.map_name=10m_vs_11m env_args.time_limit=150
python src/main.py --config=qmix --env-config=sc2v2 with env_args.map_name=protoss_5_vs_5
```

## Other functionalities of the original repository

To use the other functionalities of the original repository please follow the instructions on [epymarl](https://github.com/uoe-agents/epymarl) repository.

## Reproducing tuning analysis and paper plots

See [the reproduction guide](docs/reproduction.md) and [the plotting guide](docs/wandb_plots.md). Historical sweep records are kept locally.

## Local configuration

Copy `local.env.example` to `local.env`, fill in your W&B and Slurm settings, and run `source local.env` before training or submitting campaigns. Set `MAPG_USE_WANDB=true` to enable logging. Sacred command-line overrides take precedence. For direct sbatch submissions, supply your account and partition with `--account` and `--partition`.
