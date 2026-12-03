"""Exact tabular task evaluation and differentiable queries of a state-based MAC."""

from dataclasses import dataclass

import numpy as np
import torch as th

from components.episode_buffer import EpisodeBatch


def discounted_state_occupancy(transition, rho, gamma):
    """Return (1-gamma) discounted transient visitation; do not renormalize."""
    if not 0 <= gamma < 1:
        raise ValueError("Discounted collection-cutoff objectives require 0 <= gamma < 1.")
    return (1.0 - gamma) * np.linalg.solve(
        np.eye(len(transition)) - gamma * transition.T, rho
    )


def tabular_policy(mac, adapter):
    """Query every nonterminal state, preserving MAC hidden state and autograd."""
    parameter = next(iter(mac.parameters()))
    states = adapter.get_non_terminal_states()
    inputs = {name: values[states] for name, values in adapter.get_policy_inputs().items()}
    scheme = {
        "state": {"vshape": inputs["state"].shape[-1], "dtype": parameter.dtype},
        "obs": {"vshape": inputs["obs"].shape[-1], "group": "agents", "dtype": parameter.dtype},
        "avail_actions": {"vshape": (adapter.n_actions,), "group": "agents", "dtype": th.int},
    }
    batch = EpisodeBatch(scheme, {"agents": adapter.n_agents}, len(states), 1, device=parameter.device)
    batch.update({name: th.as_tensor(values, device=parameter.device).unsqueeze(1)
                  for name, values in inputs.items()})
    hidden = mac.hidden_states
    try:
        mac.init_hidden(len(states))
        policy = mac.forward(batch, t=0) * batch["avail_actions"][:, 0]
        mass = policy.sum(dim=-1, keepdim=True)
        if th.any(mass <= 0):
            raise ValueError("MAC assigns no probability to available actions.")
        return policy / mass
    finally:
        mac.hidden_states = hidden


@dataclass(frozen=True)
class TaskEvaluation:
    row_probabilities: np.ndarray
    visitation: np.ndarray  # [S_nt], unnormalized discounted visitation
    advantages: np.ndarray  # [K_eff]
    expected_return: float


def evaluate_task(adapter, transitions, rewards, policy, gamma, spec):
    """Evaluate raw task rewards. Collection cutoffs do not enter this Bellman solve."""
    if spec.get("objective") != "discounted":
        raise ValueError("An explicit discounted objective is required.")
    if not 0 <= gamma < 1:
        raise ValueError("Discounted collection-cutoff objectives require 0 <= gamma < 1.")
    rows = adapter.get_effective_action_rows()
    states = adapter.get_non_terminal_states()
    probabilities = np.ones(len(rows.state_indices), dtype=np.float64)
    for position, state in enumerate(states):
        for column, agent in enumerate(rows.active_agents[state]):
            probabilities[rows.slices[state]] *= policy[position, agent, rows.actions[state][:, column]]
    p_pi = np.stack([probabilities[rows.slices[s]] @ transitions[rows.slices[s]] for s in states])
    r_pi = np.array([probabilities[rows.slices[s]] @ rewards[rows.slices[s], 0] for s in states])
    rho = adapter.get_initial_state_distribution().reshape(-1)
    values = np.linalg.solve(np.eye(len(states)) - gamma * p_pi, r_pi)
    q = rewards[:, 0] + gamma * transitions @ values
    visitation = discounted_state_occupancy(p_pi, rho, gamma) / (1 - gamma)
    advantages = q - values[rows.state_positions]
    return TaskEvaluation(probabilities, visitation, advantages, float(rho @ values))


def gradient_vectors(losses, parameters):
    """Return one flattened, shared-parameter contribution per scalar surrogate."""
    parameters = list(parameters)
    vectors = []
    for loss in losses:
        grads = th.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        vectors.append(th.cat([(th.zeros_like(p) if g is None else g).reshape(-1)
                               for p, g in zip(parameters, grads)]).detach().double().cpu().numpy())
    return np.stack(vectors)


def exact_task_gradient(mac, adapter, transitions, rewards, gamma, spec):
    """Score-function gradient of raw J, with occupancy/advantages/weights detached."""
    policy = tabular_policy(mac, adapter).double()
    # A float32 softmax can sum slightly away from one when promoted to float64.
    policy = policy / policy.sum(dim=-1, keepdim=True)
    evaluation = evaluate_task(adapter, transitions, rewards, policy.detach().double().cpu().numpy(), gamma, spec)
    rows = adapter.get_effective_action_rows()
    losses = [policy.sum() * 0 for _ in range(adapter.n_agents)]
    coefficients = (evaluation.visitation[rows.state_positions]
                    * evaluation.row_probabilities * evaluation.advantages)
    for position, state in enumerate(adapter.get_non_terminal_states()):
        block = rows.slices[state]
        positive = evaluation.row_probabilities[block] > 0
        weights = th.as_tensor(coefficients[block][positive], dtype=th.float64, device=policy.device)
        for column, agent in enumerate(rows.active_agents[state]):
            actions = rows.actions[state][positive, column]
            losses[agent] = losses[agent] + (weights * policy[position, agent, actions].log()).sum()
    return gradient_vectors(losses, mac.parameters()), evaluation
