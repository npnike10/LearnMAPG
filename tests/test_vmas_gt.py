"""Check native VMAS ground-truth rewards against independent simulator calls."""

from copy import deepcopy
from itertools import product
import logging

import pytest
import torch

vmas = pytest.importorskip("vmas")

from components.standarize_stream import RunningMeanStd
from envs.gymma import reward_aggregation
from learners.dae_mappo_gt import DAEMAPPOGTLearner
from learners.ppo_learner import PPOLearner
from run import run_sequential
from runners.parallel_runner import ParallelRunner
from runners.vmas_backend import VMASBackend
from test_parallel_runner import config
from utils.logging import Logger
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


PRESETS = ("marginal_mappo_gt_vmas", "drmappo_gt_vmas", "dae_mappo_gt_vmas")


@pytest.mark.parametrize("preset", PRESETS)
def test_oracle_reaches_every_critic_epoch_after_early_finish(preset, monkeypatch):
    args = config(preset, "vmas-dropout", size=2, limit=2, n_agents=2)
    args.save_model = False
    reset = VMASBackend.reset
    oracle_step = VMASBackend.step_with_oracle
    critic_step = PPOLearner.train_critic_sequential
    dae_returns = DAEMAPPOGTLearner.nstep_returns
    oracle_calls = []
    critic_calls = []
    expected = torch.zeros(2, 2, 2)
    team = torch.zeros(2, 2, 1)

    def start(self, fields):
        reset(self, fields)
        goal = self.env.world.landmarks[0]
        # World zero finishes immediately, the other runs to the limit.
        for agent in self.env.agents:
            agent.state.pos[0] = goal.state.pos[0]
            agent.state.pos[1] = goal.state.pos[1] + 0.5
        obs = [self.env.scenario.observation(a) for a in self.env.agents]
        return self._observations(obs, slice(None))

    def collect(self, active, actions, fields, probabilities, method):
        t = len(oracle_calls)
        oracle_calls.append(active)
        joint = torch.zeros(2, 2, dtype=torch.long)
        joint[active] = actions
        p = torch.zeros(2, 2, 9)
        p[:, :, 0] = 1
        p[active] = probabilities
        actual, marginal, difference = native_expectations(self.env, joint, p, "sum")
        team[active, t, 0] = actual[active].float()
        reference = marginal if preset == "marginal_mappo_gt_vmas" else difference
        expected[active, t] = reference[active].float()
        return oracle_step(self, active, actions, fields, probabilities, method)

    def weighted_returns(self, rewards, mask, bootstrap_mask, values, nsteps):
        actual = dae_returns(self, rewards, mask, bootstrap_mask, values, nsteps)
        # Independent simulator expectations are D = r - b. World 0 ends
        # immediately, while world 1 bootstraps from its own final observation.
        beta, gamma = args.dae_beta, args.gamma
        baseline = (team - expected - self.rew_ms.mean) / self.rew_ms.var.sqrt()
        ref = (rewards - beta * baseline) * mask
        ref[1, 0] += gamma * (rewards[1, 1] - beta**2 * baseline[1, 1]) + gamma**2 * values[1, 2]
        ref[1, 1] += gamma * values[1, 2]
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-6)
        return actual

    def critic(self, current, target, batch, rewards, mask, bootstrap_mask):
        # Check inputs before each real optimizer step, including reuse of
        # the collection policy and the baseline's running team statistics.
        torch.testing.assert_close(batch["reward"][:, :-1], team)
        torch.testing.assert_close(batch["collected_gt_reward"][:, :-1], expected)
        assert not batch["collected_gt_reward"][:, -1].any()
        assert mask[:, :, 0].tolist() == [[1, 0], [1, 1]]
        assert bootstrap_mask[:, :, 0].tolist() == [[0, 0], [1, 1]]
        for t in range(2):
            torch.testing.assert_close(self.old_mac.forward(batch, t), batch["behavior_probs"][:, t])
        stats = RunningMeanStd(shape=(1,))
        stats.update(team)
        if preset == "dae_mappo_gt_vmas":
            centered = (team - stats.mean).expand_as(expected)
        else:
            centered = expected - stats.mean if preset == "marginal_mappo_gt_vmas" else expected
        torch.testing.assert_close(rewards, centered / stats.var.sqrt(), atol=2e-6, rtol=1e-6)
        critic_calls.append(1)
        return critic_step(self, current, target, batch, rewards, mask, bootstrap_mask)

    monkeypatch.setattr(VMASBackend, "reset", start)
    monkeypatch.setattr(VMASBackend, "step_with_oracle", collect)
    monkeypatch.setattr(DAEMAPPOGTLearner, "nstep_returns", weighted_returns)
    monkeypatch.setattr(PPOLearner, "train_critic_sequential", critic)
    torch.manual_seed(42)
    logger = Logger(logging.getLogger(__name__))
    run_sequential(args, logger)
    assert oracle_calls == [[0, 1], [1]]
    assert len(critic_calls) == args.epochs == 4
    assert len(logger.stats["test_return_mean"]) == 1
    assert logger.stats["test_ep_length_mean"] == [(3, 1.5)]


@pytest.mark.parametrize("preset", PRESETS)
def test_native_gt_matches_vanilla_sampling_and_evaluates_team_only(preset, monkeypatch, tmp_path):
    # Heterogeneous legal action counts and a goal randomized by the simulator.
    args = config(preset, "vmas-simple_speaker_listener", size=2, limit=3)
    vanilla = config("mappo_vmas", "vmas-simple_speaker_listener", size=2, limit=3)
    for key in set(vars(vanilla)) - {"mac", "learner", "name"}:
        assert getattr(args, key) == getattr(vanilla, key)
    assert args.name == preset.removesuffix("_vmas")
    args.local_results_path = str(tmp_path)
    vanilla.save_model = False
    rollout = ParallelRunner.run
    records = []
    train = {}
    rng_states = []

    def record(self, test_mode=False):
        rng = torch.get_rng_state()
        batch = rollout(self, test_mode)
        data = batch.data.transition_data
        if test_mode:
            if "collected_gt_reward" in data:
                assert not data["collected_gt_reward"].any()
                assert not data["behavior_probs"].any()
            records.append((data["reward"].sum((1, 2)), data["obs"][:, 0],
                            [p.detach().clone() for p in self.mac.parameters()]))
        elif "collected_gt_reward" not in data:
            train.update(data)
            rng_states.extend([rng, torch.get_rng_state()])
        else:
            for key in train:
                assert torch.equal(data[key], train[key]), key
            assert torch.equal(rng, rng_states[0])
            assert torch.equal(torch.get_rng_state(), rng_states[1])
            assert not data["behavior_probs"][~data["avail_actions"].bool()].any()
            torch.testing.assert_close(data["behavior_probs"].sum(-1),
                                       torch.ones_like(data["actions"][..., 0]).float())
        return batch

    monkeypatch.setattr(ParallelRunner, "run", record)
    for configuration in (vanilla, args):
        records.clear()
        torch.manual_seed(42)
        logger = Logger(logging.getLogger(__name__))
        run_sequential(configuration, logger)
        assert len(records) == 2
        score = torch.cat([r[0] for r in records]).mean().item()
        assert logger.stats["test_return_mean"][0][1] == pytest.approx(score)
        assert len(logger.stats["pg_loss"]) == 1
        if configuration is vanilla:
            next_observations = [r[1] for r in records]
        else:
            for expected, (_, actual, _) in zip(next_observations, records, strict=True):
                assert torch.equal(actual, expected)

    saved = records[0][2]
    records.clear()
    args.checkpoint_path = str(tmp_path / "models/test")
    args.evaluate = True
    monkeypatch.setattr(VMASBackend, "step_with_oracle", lambda *a: pytest.fail("oracle in evaluation"))
    logger = Logger(logging.getLogger(__name__))
    run_sequential(args, logger)
    assert len(records) == 2 and not logger.stats["pg_loss"]
    for _, _, loaded in records:
        torch.testing.assert_close(loaded, saved, atol=0, rtol=0)
    score = torch.cat([r[0] for r in records]).mean().item()
    assert logger.stats["test_return_mean"][0][1] == pytest.approx(score)
