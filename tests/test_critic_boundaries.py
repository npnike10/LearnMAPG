"""Numerical checks for terminal rewards, short cutoffs and real learner updates."""

from types import SimpleNamespace

import pytest
import torch as th

from controllers import REGISTRY as controllers
from learners import REGISTRY as learners
from test_learnmaa2c_gt import Logger, mixed_batch
from test_parallel_runner import config
from utils.rl_utils import build_masks, discount_rewards


@pytest.mark.parametrize("name", ["actor_critic_learner", "ppo_learner", "drmappo_learner", "coma_learner"])
@pytest.mark.parametrize("nsteps", [0, 1, 2, 4, 7])
@pytest.mark.parametrize("add_last", [True, False])
def test_targets_match_individual_episodes(name, nsteps, add_last):
    """Compare the batched calculation with each episode's discounted sum."""
    gamma = 0.99
    args = SimpleNamespace(gamma=gamma, add_value_last_step=add_last)
    episodes = [(length, terminal) for length in (1, 2, 4) for terminal in (True, False)]
    filled = th.zeros(len(episodes), 5, 1)
    terminated = th.zeros_like(filled)
    values = th.full((len(episodes), 5, 2), float("nan"))
    rewards = th.full((len(episodes), 4, 1 if name == "coma_learner" else 2), float("nan"))
    expected = th.zeros_like(values[:, :-1])
    for row, (length, terminal) in enumerate(episodes):
        filled[row, :length + 1] = 1
        terminated[row, length - 1] = terminal
        # A terminal prediction and any padding are deliberately invalid.
        values[row, :length + int(not terminal)] = th.tensor([2., -2.])
        rewards[row, :length] = 0
        rewards[row, length - 1] = 1
        for t in range(length):
            end = min(length, t + nsteps)
            for j in range(t, end):
                expected[row, t] += gamma ** (j - t) * rewards[row, j]
            if end < length or (add_last and not terminal):
                expected[row, t] += gamma ** (end - t) * values[row, end]

    mask, bootstrap = build_masks({"filled": filled, "terminated": terminated})
    if name != "coma_learner":
        mask, bootstrap = mask.expand_as(rewards), bootstrap.expand_as(rewards)
    targets = learners[name].nstep_returns(
        SimpleNamespace(args=args), rewards, mask, bootstrap, values, nsteps
    )
    th.testing.assert_close(targets, expected)


@pytest.mark.parametrize("algorithm", ["maa2c", "mappo", "coma", "qmix", "vdn", "iql", "maddpg"])
def test_mixed_length_update_keeps_the_winning_reward(algorithm):
    """Zero predictions isolate the last reward and the loss denominator."""
    args = config(algorithm, "StageGateMMDP-v0", size=3, limit=4, n_agents=3)
    args.n_agents = args.n_actions = 3
    args.state_shape = 12
    args.standardise_rewards = args.standardise_returns = False
    args.epochs = args.q_nstep = 1
    batch = mixed_batch(args)
    logger = Logger()
    mac = controllers[args.mac](batch.scheme, {"agents": 3}, args)
    learner = learners[args.learner](mac, batch.scheme, logger, args)
    with th.no_grad():
        for network in (mac, getattr(learner, "target_mac", None),
                        getattr(learner, "critic", None), getattr(learner, "target_critic", None),
                        getattr(learner, "mixer", None), getattr(learner, "target_mixer", None)):
            if network is not None:
                for param in network.parameters():
                    param.zero_()
    learner.train(batch, t_env=9, episode_num=3)
    # The only nonzero target is +3 for a true terminal. COMA sums over
    # agents and uses the number of team transitions as its denominator.
    loss_key = "loss" if args.learner == "q_learner" else "critic_loss"
    assert logger.stats[loss_key] == pytest.approx(3.0 if algorithm == "coma" else 1.0)
    optimizer = learner.optimiser if args.learner == "q_learner" else learner.critic_optimiser
    parameters = [p.detach() for group in optimizer.param_groups for p in group["params"]]
    assert all(th.isfinite(p).all() for p in parameters)
    assert any(p.abs().any() for p in parameters)


def test_discounted_rewards_do_not_include_padding_after_a_cutoff():
    rewards = th.tensor([[[1.], [2.], [100.], [100.]]])
    mask = th.tensor([[[1.], [1.], [0.], [0.]]])
    returns = discount_rewards(rewards, th.zeros_like(mask), mask, 1, 0.5)
    th.testing.assert_close(returns.flatten(), th.tensor([2., 2., 0., 0.]))
