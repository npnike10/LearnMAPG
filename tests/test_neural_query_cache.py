"""Compare cached queries with the original per-pass evaluation."""
import copy

import pytest
import torch as th

from test_neural_learnability import learner_and_batch
from utils.neural_learnability import action_moments
from utils.reward_oracle_executor import RewardOracleExecutor


@th.no_grad()
def uncached_queries(learner, groups):
    # Original implementation evaluates one complete chunk, without deduplication.
    states, actions, identities, steps, totals, contexts = [], [], [], [], [], []
    for state, action, agent, p, w, step, total, context in groups:
        action = action.reshape(-1, learner.n_agents)
        states.append(state.expand(len(action), -1))
        actions.append(action)
        identities.append(th.full((len(action),), agent, device=state.device))
        steps.append(step.expand(len(action)))
        totals.append(total.expand(len(action)))
        if context is not None:
            contexts.append(context.expand(len(action), -1))
    states, actions = th.cat(states), th.cat(actions)
    reward = (learner.reward_oracle.evaluate(states, actions, th.cat(contexts))
              if contexts else learner.reward_oracle.evaluate(states, actions))
    done = learner._terminal(states, actions, reward, th.cat(steps), th.cat(totals))
    following = learner.transition_model.predict_next_state(states, actions)[:, 0]
    return reward, done, following, th.cat(identities)


def reference_moments(learner, groups, prepared=None):
    reward, done, following, identities = uncached_queries(learner, groups) if prepared is None else prepared
    values = reward + learner.args.gamma * ~done * learner.potential(following, identities)
    signals, noises, agents = [], [], []
    offset = 0
    for group in groups:
        shape = group[1].shape[:-1]
        size = group[1].numel() // learner.n_agents
        signal, noise = action_moments(values[offset:offset + size].reshape(shape), group[3])
        signals.append(signal * group[4])
        noises.append(noise * group[4])
        agents.append(group[2])
        offset += size
    index = th.tensor(agents, device=values.device)
    return (values.new_zeros(learner.n_agents).index_add(0, index, th.stack(signals)),
            values.new_zeros(learner.n_agents).index_add(0, index, th.stack(noises)))


@pytest.mark.parametrize('deterministic', [False, True])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('workers', [0, 2])
@pytest.mark.parametrize('reference_mode', ['uncached', 'cached'])
def test_cached_optimizer_matches_uncached_and_preserves_rng(deterministic, device, workers, reference_mode, request):
    if device == 'cuda' and not th.cuda.is_available():
        pytest.skip('CUDA unavailable')
    th.manual_seed(13)
    learner, batch = learner_and_batch()
    learner.args.potential_update_steps = 3
    learner.args.potential_query_chunk_size = 18
    with th.no_grad():
        learner.transition_model.net[-1].weight.normal_(std=0.01)
    if device == 'cuda':
        learner.cuda()
        batch.to(device)
    reference = copy.deepcopy(learner)
    if reference_mode == 'uncached':
        reference._prepare_potential_queries = lambda chunks: [None] * len(chunks)
    reference._chunk_moments = lambda groups, prepared=None: reference_moments(reference, groups, prepared)
    learner.reward_oracle_executor = RewardOracleExecutor(learner.reward_oracle, workers, 7)
    request.addfinalizer(learner.close)
    counts = [0, 0]
    for index, model in enumerate((learner, reference)):
        if workers and index == 0:
            continue
        evaluate = model.reward_oracle.evaluate
        def counted(states, actions, evaluate=evaluate, index=index):
            counts[index] += len(states)
            return evaluate(states, actions)
        model.reward_oracle.evaluate = counted
    valid = batch['filled'][:, :-1, 0].bool()
    batch['avail_actions'][:, 1, :, -1] = 0
    if reference_mode == 'cached':
        # Isolate parallelism/moment batching from neural prediction batch-shape
        # roundoff introduced by deduplication itself. Include forced actions.
        batch['avail_actions'][:, 2, :, 1:] = 0
    policy = batch['avail_actions'][:, :-1].float()
    if deterministic:
        policy.zero_()
        policy[..., 0] = 1
    policy /= policy.sum(-1, keepdim=True)
    saved_rng = th.get_rng_state()
    saved_cuda_rng = th.cuda.get_rng_state() if device == 'cuda' else None
    gradients = [[], []]
    for index, model in enumerate((learner, reference)):
        step = model.potential_optimizer.step
        def tracked_step(step=step, model=model, index=index):
            gradients[index].append([p.grad.clone() for p in model.potential.parameters()])
            return step()
        model.potential_optimizer.step = tracked_step
    learner._update_potential(batch, valid, policy)
    actual_rng = th.get_rng_state()
    actual_cuda_rng = th.cuda.get_rng_state() if device == 'cuda' else None
    th.set_rng_state(saved_rng)
    if saved_cuda_rng is not None:
        th.cuda.set_rng_state(saved_cuda_rng)
    reference._update_potential(batch, valid, policy)
    assert th.equal(actual_rng, th.get_rng_state())
    if actual_cuda_rng is not None:
        assert th.equal(actual_cuda_rng, th.cuda.get_rng_state())
    for actual, expected in zip(learner.potential.parameters(), reference.potential.parameters()):
        th.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    for actual_step, expected_step in zip(*gradients):
        for actual, expected in zip(actual_step, expected_step):
            th.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for name in ('potential_signal_agent_', 'potential_noise_agent_', 'potential_ratio_agent_'):
        for i in range(learner.n_agents):
            assert learner.logger.stats[name + str(i)] == pytest.approx(reference.logger.stats[name + str(i)], rel=1e-4, abs=1e-6)
    if not workers and reference_mode == 'uncached':
        assert counts[0] < counts[1] / 2
    assert all(p.grad is None for p in learner.transition_model.parameters())
    assert all(p.grad is None for p in learner.mac.parameters())


def test_context_and_history_are_not_merged():
    learner, _ = learner_and_batch()
    class Oracle:
        def __init__(self): self.count = 0
        def evaluate(self, states, actions, context):
            self.count += len(states)
            return context[:, 0].float() + actions.float().sum(-1)
    learner.reward_oracle = Oracle()
    learner.reward_oracle_executor = RewardOracleExecutor(learner.reward_oracle)
    learner._terminal = lambda s, a, r, step, total: (step >= 2) | (total >= 5)
    learner.oracle_seconds = 0
    state = th.zeros(12)
    actions = th.zeros(2, 2, 3, 3, dtype=th.long)
    groups = []
    for context, step, total, agent in [(1., 0, 0., 0), (2., 0, 0., 0),
                                        (1., 2, 0., 1), (1., 0, 5., 2)]:
        groups.append((state, actions, agent, th.ones(3) / 3, th.tensor(1.),
                       th.tensor(step), th.tensor(total), th.tensor([context], dtype=th.float64)))
    # Identical queries cross chunk boundaries; context affects reward,
    # history affects termination, and identity affects the potential.
    chunks = [[g] for g in groups]
    cached = learner._prepare_potential_queries(chunks)
    assert learner.reward_oracle.count == 2
    for group, actual in zip(chunks, cached):
        expected = uncached_queries(learner, group)
        for x, y in zip(actual, expected):
            th.testing.assert_close(x, y)
    assert not cached[0][1].any()
    assert cached[2][1].all() and cached[3][1].all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_forced_action_roundoff_is_small_in_moments_and_gradients(device):
    """Near-zero bias gradients can produce visible Adam drift after deduplication.

    Keep strict moment/gradient checks; explicitly bound the observed parameter
    and shaping drift rather than claiming bitwise optimizer equivalence here.
    """
    if device == 'cuda' and not th.cuda.is_available():
        pytest.skip('CUDA unavailable')
    th.manual_seed(13)
    learner, batch = learner_and_batch()
    learner.args.potential_update_steps = 4
    learner.args.potential_query_chunk_size = 18
    with th.no_grad():
        learner.transition_model.net[-1].weight.normal_(std=0.01)
    if device == 'cuda':
        learner.cuda()
        batch.to(device)
    reference = copy.deepcopy(learner)
    reference._prepare_potential_queries = lambda chunks: [None] * len(chunks)
    reference._chunk_moments = lambda groups, prepared=None: reference_moments(reference, groups)
    batch['avail_actions'][:, 1, :, -1] = 0
    batch['avail_actions'][:, 2, :, 1:] = 0
    policy = batch['avail_actions'][:, :-1].float()
    policy /= policy.sum(-1, keepdim=True)
    valid = batch['filled'][:, :-1, 0].bool()
    rng = th.get_rng_state()
    cuda_rng = th.cuda.get_rng_state() if device == 'cuda' else None
    gradients = []
    for model in (learner, reference):
        th.set_rng_state(rng)
        if cuda_rng is not None:
            th.cuda.set_rng_state(cuda_rng)
        recorded = []
        gradients.append(recorded)
        step = model.potential_optimizer.step
        def tracked_step(model=model, recorded=recorded, step=step):
            recorded.append(th.cat([p.grad.detach().flatten().clone() for p in model.potential.parameters()]))
            return step()
        model.potential_optimizer.step = tracked_step
        model._update_potential(batch, valid, policy)
    for actual, expected in zip(*gradients):
        th.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-8)
    for name in ('potential_signal_agent_', 'potential_noise_agent_', 'potential_ratio_agent_'):
        for i in range(learner.n_agents):
            assert learner.logger.stats[name + str(i)] == pytest.approx(
                reference.logger.stats[name + str(i)], rel=1e-3, abs=1e-12)
    for actual, expected in zip(learner.potential.parameters(), reference.potential.parameters()):
        th.testing.assert_close(actual, expected, rtol=0, atol=2e-4)
    with th.no_grad():
        shaped = []
        for model in (learner, reference):
            phi = model.potential.all_agents(batch['state'])
            shaped.append(model.args.gamma * phi[:, 1:] * (~batch['terminated'][:, :-1].bool()) - phi[:, :-1])
        th.testing.assert_close(*shaped, rtol=0, atol=2e-4)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('dtype', [th.float32, th.float64])
def test_batched_moments_preserve_ragged_groups_and_gradients(device, dtype):
    """Isolate moment batching from all oracle/model caching differences."""
    if device == 'cuda' and not th.cuda.is_available():
        pytest.skip('CUDA unavailable')
    th.manual_seed(83)
    learner, _ = learner_and_batch()
    learner.potential.to(device=device, dtype=dtype)
    learner.query_count = 0
    groups, identities = [], []
    availability = ([2], [0, 1, 2], [0, 2], [1, 2], [0]) * 3
    for index, available in enumerate(availability):
        agent = index % learner.n_agents
        actions = th.zeros(2, 2, len(available), learner.n_agents, dtype=th.long, device=device)
        actions[..., agent] = th.tensor(available, device=device)
        p = th.rand(len(available), device=device, dtype=dtype)
        p /= p.sum()
        weight = th.tensor(0. if index == 4 else (index + 1) / 20, device=device, dtype=dtype)
        groups.append((th.zeros(12, device=device, dtype=dtype), actions, agent, p,
                       weight, th.tensor(index, device=device), th.tensor(0., device=device), None))
        identities.append(th.full((4 * len(available),), agent, device=device))
    identities = th.cat(identities)
    prepared = (th.randn(len(identities), device=device, dtype=dtype),
                th.arange(len(identities), device=device) % 7 == 0,
                th.randn(len(identities), 12, device=device, dtype=dtype), identities)
    expected = reference_moments(learner, groups, prepared)
    actual = learner._chunk_moments(groups, prepared)
    for a, e in zip(actual, expected):
        th.testing.assert_close(a, e, rtol=1e-5, atol=1e-7)
    actual_loss = -(actual[0] / (actual[1] + learner.args.potential_ratio_epsilon)).mean()
    expected_loss = -(expected[0] / (expected[1] + learner.args.potential_ratio_epsilon)).mean()
    actual_grads = th.autograd.grad(actual_loss, tuple(learner.potential.parameters()))
    expected_grads = th.autograd.grad(expected_loss, tuple(learner.potential.parameters()))
    for a, e in zip(actual_grads, expected_grads):
        th.testing.assert_close(a, e, rtol=1e-4, atol=1e-7)
