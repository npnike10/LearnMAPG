"""Independent checks of estimators, native reward fidelity, and training lifecycle."""
import copy
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch as th
import yaml
from utils.neural_learnability import action_moments, Potential, DeltaModel, TransitionReplay
from utils.neural_reward_oracles import context_spec, capture_context, evaluate_context
from runners.neural_warmup import warmup_actions
from test_learnmaa2c_gt import arguments, replay_scheme, Logger
from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from learners.learnmaa2c_neural_gt_learner import LearnMAA2CNeuralGTLearner

def learner_and_batch(exact=False, use_rnn=False, architecture=None):
    cfg = yaml.safe_load(Path('src/config/algs/learnmaa2c_neural_gt_stage_gate_mmdp.yaml').read_text())
    args = arguments(**{**cfg, 'n_agents': 3, 'n_actions': 3, 'batch_size': 2, 'buffer_size': 2, 'batch_size_run': 2, 'potential_hidden_dim': 8, 'transition_hidden_dim': 8, 'potential_update_steps': 1, 'transition_update_steps': 1, 'transition_warmup_update_steps': 1, 'potential_state_batch_size': 4, 'transition_batch_size': 4, 'transition_buffer_size': 20, 'transition_warmup_steps': 0, 'potential_expectation_mode': 'exact' if exact else 'sampled'})
    if architecture is not None:
        args.potential_architecture = architecture
        args.feature_dim = 8
        args.gep_eps = 1e-6
    args.use_rnn = use_rnn
    scheme = replay_scheme(3)
    scheme['warmup_transition'] = {'vshape': (1,), 'dtype': th.uint8}
    batch = EpisodeBatch(scheme, {'agents': 3}, 2, 4, preprocess={'actions': ('actions_onehot', [OneHot(3)])})
    for t in range(4):
        obs = th.nn.functional.one_hot(th.tensor([min(t, 3)] * 2), 4).float()[:, None].expand(-1, 3, -1)
        batch.update({'state': obs.reshape(2, -1), 'obs': obs, 'avail_actions': th.ones(2, 3, 3)}, ts=t)
        if t < 3:
            batch.update({'actions': th.full((2, 3, 1), t), 'reward': th.full((2, 1), 3.0 if t == 2 else 0.0), 'terminated': th.full((2, 1), t == 2)}, ts=t, mark_filled=False)
    learner = LearnMAA2CNeuralGTLearner(BasicMAC(batch.scheme, {'agents': 3}, args), batch.scheme, Logger(), args)
    return (learner, batch)

def test_pair_estimator_matches_nested_definition_and_gradients():
    th.manual_seed(3)
    values = th.randn(3, 4, dtype=th.double, requires_grad=True)
    p = th.tensor([0.2, 0.3, 0.5], dtype=th.double)
    q = th.tensor([0.1, 0.2, 0.3, 0.4], dtype=th.double)
    exact_s = sum((p[a] * p[b] * q[u] * (values[a, u] - values[b, u]) ** 2 for a, b, u in product(range(3), range(3), range(4))))
    exact_n = sum((p[a] * q[u] * q[v] * (values[a, u] - values[a, v]) ** 2 for a, u, v in product(range(3), range(4), range(4))))
    s = n = 0
    for u, v in product(range(4), repeat=2):
        si, ni = action_moments(th.stack((values[:, u], values[:, v]))[None], p)
        s = s + q[u] * q[v] * si
        n = n + q[u] * q[v] * ni
    th.testing.assert_close(s, exact_s)
    th.testing.assert_close(n, exact_n)
    expected = th.autograd.grad(exact_s / (exact_n + 1e-06), values, retain_graph=True)[0]
    actual = th.autograd.grad(s / (n + 1e-06), values)[0]
    th.testing.assert_close(actual, expected)

@pytest.mark.parametrize('architecture', ['shared', 'independent'])
@pytest.mark.parametrize('use_rnn', [False, True])
def test_chunk_gradient_and_isolation(use_rnn, architecture):
    learner, batch = learner_and_batch(use_rnn=use_rnn, architecture=architecture)
    valid = batch['filled'][:, :-1, 0].bool()
    learner.mac.init_hidden(2)
    with th.no_grad():
        policy = th.stack([learner.mac.forward(batch, t) for t in range(3)], 1)
    chunks = list(learner._query_chunks(learner._sampled_chunks(batch, valid, policy)))
    learner.oracle_seconds = 0.0
    learner.query_count = 0
    s, n = learner._chunk_moments(sum(chunks, []))
    loss = -(s / (n + 1e-06)).mean()
    loss.backward()
    full = [p.grad.clone() for p in learner.potential.parameters()]
    learner.potential.zero_grad()
    alpha = 1 / (n.detach() + 1e-06)
    beta = -s.detach() * alpha.square()
    for chunk in chunks:
        si, ni = learner._chunk_moments(chunk)
        (-(alpha * si + beta * ni).mean()).backward()
    for p, g in zip(learner.potential.parameters(), full):
        th.testing.assert_close(p.grad, g, rtol=0.0001, atol=1e-05)
    assert all((p.grad is None for p in learner.transition_model.parameters()))
    assert all((p.grad is None for p in learner.mac.parameters()))

@pytest.mark.parametrize('exact,use_rnn', [(False, False), (False, True), (True, False)])
def test_training_and_checkpoint(tmp_path, exact, use_rnn):
    learner, batch = learner_and_batch(exact, use_rnn)
    before = [p.clone() for p in learner.mac.parameters()]
    learner.train(batch, 6, 0)
    assert learner.main_updates == 1
    assert any((not th.equal(x, y) for x, y in zip(before, learner.mac.parameters())))
    learner.save_models(tmp_path)
    restored, _ = learner_and_batch(exact, use_rnn)
    restored.load_models(tmp_path)
    for x, y in zip(learner.potential.parameters(), restored.potential.parameters()):
        th.testing.assert_close(x, y)
    assert restored.transition_replay.size == learner.transition_replay.size
    assert restored.restored_t_env == 6
    rng = th.get_rng_state()
    learner.train(batch, 12, 2)
    th.set_rng_state(rng)
    restored.train(batch, 12, 2)
    for x, y in zip(learner.potential.parameters(), restored.potential.parameters()):
        th.testing.assert_close(x, y)

    for x, y in zip(learner.mac.parameters(), restored.mac.parameters()):
        th.testing.assert_close(x, y)

@pytest.mark.parametrize('use_rnn', [False, True])
def test_warmup_updates_only_transition(use_rnn, monkeypatch):
    learner, batch = learner_and_batch(use_rnn=use_rnn)
    monkeypatch.setattr(learner, '_rollout_policy_probabilities',
                        lambda batch: pytest.fail('Warmup must skip policy replay'))
    batch['warmup_transition'][:, 0] = 1
    before = [p.clone() for p in learner.potential.parameters()]
    actor = [p.clone() for p in learner.mac.parameters()]
    transition = [p.clone() for p in learner.transition_model.parameters()]
    learner.train(batch, 6, 0)
    assert learner.main_updates == 0
    assert all((th.equal(x, y) for x, y in zip(before, learner.potential.parameters())))
    assert all((th.equal(x, y) for x, y in zip(actor, learner.mac.parameters())))
    assert any((not th.equal(x, y) for x, y in zip(transition, learner.transition_model.parameters())))
    assert learner.transition_replay.size == 4

def test_warmup_threshold_masks():
    args = NS(learner='learnmaa2c_neural_gt_learner', transition_warmup_steps=3)
    actions = th.zeros(3, 2, dtype=th.long)
    available = th.zeros(3, 2, 4)
    available[:, :, 2] = 1
    actual, flags = warmup_actions(actions, available, 2, args, False)
    assert flags.tolist() == [1, 0, 0]
    assert actual[0].tolist() == [2, 2]
    th.testing.assert_close(actual[1:], actions[1:])
    th.testing.assert_close(warmup_actions(actions, available, 2, args, True)[0], actions)

def test_replay_wrap_and_model_shape():
    replay = TransitionReplay(3)
    s = th.arange(10.0).reshape(5, 2)
    a = th.zeros(5, 2, dtype=th.long)
    replay.append(s, a, s + 1)
    other = TransitionReplay(3)
    other.load_state_dict(replay.state_dict())
    assert other.size == 3 and other.cursor == 2
    th.testing.assert_close(other.data[0], replay.data[0])
    model = DeltaModel(2, 2, 3, 8)
    th.testing.assert_close(model.predict_next_state(s, a, 2), s[:, None].expand(-1, 2, -1))

@pytest.mark.parametrize('kind', ['lbf', 'rware'])
def test_oracles_match_native_rollouts(kind):
    import gymnasium as gym
    import lbforaging, rware
    key = 'lbforaging:Foraging-8x8-2p-2f-v3' if kind == 'lbf' else 'rware:rware-tiny-2ag-v2'
    env = gym.make(key).unwrapped
    rng = np.random.default_rng(4)
    try:
        for episode in range(8):
            env.reset(seed=episode)
            spec = context_spec(env)
            for _ in range(80):
                context = capture_context(env, spec)
                state_rng = copy.deepcopy(env.np_random.bit_generator.state)
                actions = rng.integers(6 if kind == 'lbf' else 5, size=2)
                expected = evaluate_context(context, actions, spec)
                assert state_rng == env.np_random.bit_generator.state
                _, rewards, done, truncated, _ = env.step(actions)
                assert expected == pytest.approx(sum(rewards))
                if done or truncated:
                    break
    finally:
        env.close()

def test_rware_simultaneous_delivery_expectation():
    import gymnasium as gym
    import rware
    from rware.warehouse import Direction
    env = gym.make('rware:rware-tiny-2ag-v2').unwrapped
    try:
        env.reset(seed=3)
        for agent, shelf, (x, y) in zip(env.agents, env.shelfs, env.goals):
            agent.x = shelf.x = x
            agent.y = shelf.y = y - 1
            agent.dir = Direction.DOWN
            agent.carrying_shelf = shelf
        env.request_queue = [env.shelfs[0]]
        env._recalc_grid()
        spec = context_spec(env)
        context = capture_context(env, spec)
        assert evaluate_context(context, [1, 1], spec) == pytest.approx(1 + 1 / (len(env.shelfs) - 1))
    finally:
        env.close()


def test_lbf_ambiguous_loading_order():
    import gymnasium as gym
    import lbforaging
    env = gym.make('lbforaging:Foraging-8x8-3p-2f-v3').unwrapped
    try:
        env.reset(seed=3)
        for actions in product(range(6), repeat=3):
            env.field[:] = 0
            env.field[2, 3], env.field[3, 2] = 2, 1
            env._food_spawned, env.current_step = 3, 0
            for p, pos in zip(env.players, [(2, 2), (2, 4), (4, 2)]):
                p.position, p.level = pos, 1
            env._gen_valid_moves()
            spec = context_spec(env)
            expected = evaluate_context(capture_context(env, spec), actions, spec)
            _, rewards, _, _, _ = env.step(actions)
            assert expected == pytest.approx(sum(rewards))
    finally:
        env.close()


def test_occupancy_mass_not_renormalized():
    learner, batch = learner_and_batch()
    learner.args.potential_state_batch_size = 100
    valid = batch['filled'][:, :-1, 0].bool()
    policy = th.full((2, 3, 3, 3), 1 / 3)
    groups = list(learner._sampled_chunks(batch, valid, policy))
    mass = sum(g[4] for g in groups) / 3
    gamma = learner.args.gamma
    assert float(mass) == pytest.approx((1-gamma)*(1+gamma+gamma**2))


@pytest.mark.parametrize('mode_name', ['GLOBAL', 'INDIVIDUAL', 'TWO_STAGE'])
def test_rware_reward_expectation_matches_enumerated_native_outcomes(mode_name):
    import gymnasium as gym
    import rware
    from rware.warehouse import Direction, RewardType
    env = gym.make('rware:rware-tiny-2ag-v2').unwrapped
    try:
        env.reset(seed=3)
        env.reward_type = getattr(RewardType, mode_name)
        for agent, shelf, (x, y) in zip(env.agents, env.shelfs, env.goals):
            agent.x = shelf.x = x
            agent.y = shelf.y = y - 1
            agent.dir = Direction.DOWN
            agent.carrying_shelf = shelf
        env.request_queue = [env.shelfs[0]]
        env._recalc_grid()
        spec = context_spec(env)
        expected = evaluate_context(capture_context(env, spec), [1, 1], spec)
        rewards = []
        class FixedReplacement:
            def __init__(self, shelf_id): self.shelf_id, self.used = shelf_id, False
            def choice(self, candidates):
                if self.used: return candidates[0]
                self.used = True
                return next(s for s in candidates if s.id == self.shelf_id)
        for shelf in env.shelfs[1:]:
            reference = copy.deepcopy(env)
            reference._np_random = FixedReplacement(shelf.id)
            _, reward, _, _, _ = reference.step([1, 1])
            rewards.append(sum(reward))
        assert expected == pytest.approx(np.mean(rewards))
    finally:
        env.close()


def test_public_termination_and_context_isolation():
    learner, batch = learner_and_batch()
    states = batch['state'][:, 2]
    actions = th.full((2, 3), 2)
    assert learner._terminal(states, actions, th.zeros(2), th.zeros(2), th.zeros(2)).all()
    learner.spec = {'kind': 'lbf'}
    learner.args.episode_limit = 50
    learner.args.reward_oracle_limit = 50
    done = learner._terminal(states, actions, th.tensor([.25, 0.]), th.tensor([0, 49]), th.tensor([.75, 0.]))
    assert done.all()
    learner.spec = {'kind': 'rware'}
    done = learner._terminal(states, actions, th.ones(2), th.tensor([48, 49]), th.zeros(2))
    assert done.tolist() == [False, True]


def test_exact_neural_mode_still_rejects_recurrence():
    with pytest.raises(ValueError, match='use_rnn=False'):
        learner_and_batch(exact=True, use_rnn=True)


@pytest.mark.parametrize('use_rnn', [False, True])
def test_policy_replay_preserves_history_and_live_memory(use_rnn, monkeypatch):
    th.manual_seed(23)
    learner, batch = learner_and_batch(use_rnn=use_rnn)
    # Same current observation/state, different earlier observations.
    batch['obs'][1, 0] = batch['obs'][1, 0].roll(1, dims=-1)
    learner.mac.init_hidden(batch.batch_size)
    with th.no_grad():
        expected = th.stack([learner.mac.forward(batch, t) for t in range(3)], 1)
    live_hidden = learner.mac.hidden_states
    saved_hidden = live_hidden.clone()
    policy = learner._rollout_policy_probabilities(batch)
    assert learner.mac.hidden_states is live_hidden
    th.testing.assert_close(live_hidden, saved_hidden)
    th.testing.assert_close(policy, expected)
    assert not policy.requires_grad
    th.testing.assert_close(batch['obs'][0, 2], batch['obs'][1, 2])
    assert th.allclose(policy[0, 2], policy[1, 2]) == (not use_rnn)

    # Query construction must retain both histories, not average by state.
    learner.args.potential_state_batch_size = 100
    valid = batch['filled'][:, :-1, 0].bool()
    monkeypatch.setattr(learner.mac, 'forward',
                        lambda *a, **kw: pytest.fail('Counterfactuals must use cached policies'))
    groups = list(learner._sampled_chunks(batch, valid, policy))
    focal = [g[3] for g in groups if g[2] == 0 and int(g[5]) == 2]
    assert len(focal) == 2
    for probabilities in focal:
        assert any(th.equal(probabilities, policy[e, 2, 0]) for e in range(2))
    assert th.allclose(focal[0], focal[1]) == (not use_rnn)
    learner.oracle_seconds, learner.query_count = 0., 0
    with th.no_grad():
        for chunk in learner._query_chunks(groups):
            learner._chunk_moments(chunk)
    assert learner.mac.hidden_states is live_hidden
    th.testing.assert_close(live_hidden, saved_hidden)


def test_policy_replay_restores_memory_on_error(monkeypatch):
    learner, batch = learner_and_batch(use_rnn=True)
    learner.mac.init_hidden(batch.batch_size)
    live_hidden = learner.mac.hidden_states
    forward = learner.mac.forward

    def fail_mid_episode(batch, t):
        if t == 1:
            raise RuntimeError('test replay failure')
        return forward(batch, t)

    monkeypatch.setattr(learner.mac, 'forward', fail_mid_episode)
    with pytest.raises(RuntimeError, match='test replay failure'):
        learner._rollout_policy_probabilities(batch)
    assert learner.mac.hidden_states is live_hidden


@pytest.mark.parametrize('runner_name', ['episode', 'parallel'])
def test_recurrent_replay_matches_collected_probabilities(runner_name, monkeypatch):
    from envs import REGISTRY
    from envs.gymma import GymmaWrapper
    from runners.episode_runner import EpisodeRunner
    from runners.parallel_runner import ParallelRunner

    class MaskedStageGate(GymmaWrapper):
        """Test-only masks and unequal collection cutoffs, using real runners."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._env.unwrapped.time_limit = 2 if kwargs['seed'] % 2 else 4

        def get_avail_actions(self):
            masks = np.ones((self.n_agents, self.n_agents), dtype=int)
            # Keep stage zero so the native cutoff determines episode length.
            masks[0, 0] = 0
            masks[1:, self._env.unwrapped.steps % self.n_agents] = 0
            return masks.tolist()

    monkeypatch.setitem(REGISTRY, 'gymma', MaskedStageGate)
    th.manual_seed(17)
    learner, _ = learner_and_batch(use_rnn=True)
    args = learner.args
    args.batch_size_run = args.batch_size = args.buffer_size = 1 if runner_name == 'episode' else 2
    args.env_args['time_limit'] = 4
    runner = (EpisodeRunner if runner_name == 'episode' else ParallelRunner)(args, Logger())
    scheme = replay_scheme(3)
    scheme['warmup_transition'] = {'vshape': (1,), 'dtype': th.uint8}
    runner.setup(scheme, {'agents': 3}, {'actions': ('actions_onehot', [OneHot(3)])}, learner.mac)
    forward = learner.mac.forward
    captured = {}
    recording = False

    def record_policy(batch, t, test_mode=False):
        probabilities = forward(batch, t, test_mode=test_mode)
        if recording:
            captured[t] = probabilities.detach().clone()
        return probabilities

    monkeypatch.setattr(learner.mac, 'forward', record_policy)
    try:
        first = None
        for _ in range(2):
            captured.clear()
            recording = True
            with th.no_grad():
                batch = runner.run()
            recording = False
            live_hidden = learner.mac.hidden_states
            policy = learner._rollout_policy_probabilities(batch)
            assert learner.mac.hidden_states is live_hidden
            valid = batch['filled'][:, :-1, 0].bool() & batch['filled'][:, 1:, 0].bool()
            assert valid.sum(1).tolist() == ([2] if runner_name == 'episode' else [2, 4])
            expected = th.zeros_like(policy)
            for timestep, probabilities in captured.items():
                if timestep < policy.shape[1]:
                    expected[:, timestep] = probabilities
            th.testing.assert_close(policy[valid], expected[valid])
            masks = batch['avail_actions'][:, :-1]
            assert (policy[valid][masks[valid] == 0] == 0).all()
            if first is not None:
                # A fresh rollout resets memory even after the preceding replay.
                th.testing.assert_close(policy[:, 0], first)
            first = policy[:, 0].clone()
            learner.args.potential_state_batch_size = 100
            for group in learner._sampled_chunks(batch, valid, policy):
                timestep = int(group[5])
                episode = int(valid[:, timestep].nonzero()[0, 0])
                available = masks[episode, timestep].bool()
                actions = group[1].reshape(-1, 3)
                for agent in range(3):
                    assert available[agent, actions[:, agent]].all()
    finally:
        runner.close_env()
        if runner_name == 'parallel':
            for process in runner.ps:
                process.join(timeout=5)

@pytest.mark.parametrize('basis',['raw_state','predictive_encoder'])
def test_feature_checkpoint_and_recurrent_update(tmp_path,basis):
    learner,batch = learner_and_batch(use_rnn=True,architecture=basis)
    learner.train(batch,6,0)
    learner.save_models(tmp_path)
    restored,_ = learner_and_batch(use_rnn=True,architecture=basis)
    restored.load_models(tmp_path)
    rng = th.get_rng_state()
    learner.train(batch,12,2)
    th.set_rng_state(rng)
    restored.train(batch,12,2)
    for key,value in learner.potential.state_dict().items():
        th.testing.assert_close(value,restored.potential.state_dict()[key])
    for left,right in zip(learner.mac.parameters(),restored.mac.parameters()):
        th.testing.assert_close(left,right)


def test_zero_feature_shaping_matches_maa2c(monkeypatch):
    from learners.actor_critic_learner import ActorCriticLearner
    from copy import deepcopy
    feature, batch = learner_and_batch(architecture='raw_state')
    vanilla = ActorCriticLearner(deepcopy(feature.mac), batch.scheme, Logger(), deepcopy(feature.args))
    vanilla.critic.load_state_dict(feature.critic.state_dict())
    vanilla.target_critic.load_state_dict(feature.target_critic.state_dict())
    monkeypatch.setattr(feature, '_update_potential', lambda *args: None)
    feature.train(batch,6,0)
    vanilla.train(batch,6,0)
    for left,right in [(feature.mac,vanilla.mac),(feature.critic,vanilla.critic)]:
        for a,b in zip(left.parameters(),right.parameters()):
            th.testing.assert_close(a,b,rtol=0,atol=0)


def test_raw_reward_control_still_solves_and_matches_vanilla():
    from learners.actor_critic_learner import ActorCriticLearner
    from copy import deepcopy
    th.manual_seed(17)
    feature, batch = learner_and_batch(architecture='raw_state')
    feature.args.gep_apply_shaping = False
    feature.args.gep_reward_stratified = True
    feature.args.gep_shaping_rms_cap = 1.
    vanilla = ActorCriticLearner(deepcopy(feature.mac), batch.scheme, Logger(), deepcopy(feature.args))
    vanilla.critic.load_state_dict(feature.critic.state_dict())
    vanilla.target_critic.load_state_dict(feature.target_critic.state_dict())
    feature.train(batch, 6, 0)
    vanilla.train(batch, 6, 0)
    assert feature.potential_updates == 1 and feature.transition_updates == 1
    assert feature.potential.coefficients.abs().max() > 0
    for left,right in [(feature.mac,vanilla.mac),(feature.critic,vanilla.critic)]:
        for a,b in zip(left.parameters(),right.parameters()):
            th.testing.assert_close(a,b,rtol=0,atol=0)
