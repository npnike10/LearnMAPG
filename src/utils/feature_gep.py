"""Fixed-feature restriction of the tabular, regularized learnability quotient."""
import numpy as np
from scipy.linalg import eigh, block_diag, cholesky, solve_triangular
import torch
from torch import nn


class PredictiveFeatures(nn.Module):
    def __init__(self, state_dim, joint_dim, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(state_dim, 128), nn.ReLU(),
                                     nn.Linear(128, width), nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(width + joint_dim, 128), nn.ReLU(),
                                     nn.Linear(128, state_dim))

    def forward(self, state, actions):
        return self.decoder(torch.cat((self.encoder(state), actions), dim=-1))


def feature_basis(features):
    u, s, _ = np.linalg.svd(np.asarray(features, dtype=np.float64), full_matrices=False)
    keep = s > s[0] * max(features.shape) * np.finfo(float).eps
    return block_diag(u[:, keep], 1.)


def solve_restricted(a, b, basis, epsilon=1e-6, threshold=1e-10):
    """Inputs are moments in orthonormal basis coordinates, so A's ridge is I."""
    x = np.zeros(len(a))
    x[-1] = 1
    if np.trace(a) <= threshold:
        return basis @ x, 'zero_signal'
    try:
        _, vectors = eigh(a, b + epsilon * np.eye(len(a)))
    except (ValueError, np.linalg.LinAlgError):
        return basis @ x, "solver_failure"
    v = vectors[:, -1]
    if not np.isfinite(v).all():
        return basis @ x, "solver_failure"
    unit = v / np.linalg.norm(v)
    if unit @ a @ unit <= threshold:
        return basis @ x, 'unresolved_direction_signal'
    if abs(v[-1]) < 1e-8:
        return basis @ x, 'affine_scale_failure'
    result = basis @ (v / v[-1])
    if not np.isfinite(result).all():
        return basis @ x, 'affine_scale_failure'
    return result, 'accepted'


class LinearPotential(nn.Module):
    """Agent-specific coefficients fitted by GEP, with a fixed or predictive basis."""
    def __init__(self, state_dim, agents, actions, basis, width):
        super().__init__()
        self.predictor = (PredictiveFeatures(state_dim, agents * actions, width)
                          if basis == 'predictive_encoder' else None)
        self.register_buffer('coefficients', torch.zeros(agents, width if self.predictor else state_dim))

    def features(self, states):
        return self.predictor.encoder(states) if self.predictor else states

    def all_agents(self, states):
        return self.features(states) @ self.coefficients.T

    def forward(self, states, ids):
        return (self.features(states) * self.coefficients[ids]).sum(-1)


def contrast_rows(values, probabilities, weight):
    """Weighted rows whose Gram matrices are the sampled signal and noise."""
    pairs = values.shape[0]
    p = probabilities.double()
    p = p / p.sum()
    shifted = values - values[..., :1, :]
    centered = shifted - (shifted * p[:, None]).sum(-2, keepdim=True)
    scale = (weight.double() * p / pairs).sqrt()[:, None]
    return ((centered * scale).flatten(0, -2),
            ((values[:, 0] - values[:, 1]) * scale).flatten(0, -2))


def solve_rms_limited(a, b, gram, cap, ridge, threshold):
    """Maximize the regularized quotient subject to average squared shaping <= cap².

    The largest eigenvalue of the whitened A - lambda*C is an upper bound
    for every feasible direction. Accept only feasible, certified solutions.
    """
    identity = np.eye(len(a))
    baseline = identity[-1].copy()
    if np.trace(a) <= threshold:
        return baseline, 'zero_signal'
    denominator = b + ridge * identity
    constraint = np.zeros_like(a)
    constraint[:-1, :-1] = gram
    constraint[-1, -1] = -cap**2
    try:
        lower = cholesky(denominator, lower=True)

        def whiten(matrix):
            left = solve_triangular(lower, matrix, lower=True)
            result = solve_triangular(lower, left.T, lower=True)
            return (result + result.T) / 2

        h, k = whiten(a), whiten(constraint)

        def top(multiplier):
            values, vectors = eigh(h - multiplier*k, subset_by_index=[len(a)-1]*2)
            u = vectors[:, 0]
            return values[0], u, u @ k @ u

        upper, u, violation = top(0)
        if violation > 0:
            lo, hi = 0., 1.
            for _ in range(80):
                upper, u, violation = top(hi)
                if violation <= 0:
                    break
                hi *= 2
            else:
                return baseline, 'solver_failure'
            for _ in range(65):
                mid = (lo + hi)/2
                bound, candidate, violation = top(mid)
                if violation > 0:
                    lo = mid
                else:
                    hi, upper, u = mid, bound, candidate
        x = solve_triangular(lower.T, u, lower=False)
        if abs(x[-1]) < 1e-8:
            return baseline, 'affine_scale_failure'
        if x @ a @ x <= threshold * (x @ x):
            return baseline, 'unresolved_direction_signal'
        x /= x[-1]
        value = (x @ a @ x) / (x @ denominator @ x)
        if (not np.isfinite(value) or abs(upper-value) > 1e-6*max(1, abs(upper))
                or x @ constraint @ x > 1e-8*cap**2):
            return baseline, 'solver_failure'
        return x, 'accepted'
    except (ValueError, np.linalg.LinAlgError):
        return baseline, 'solver_failure'


@torch.no_grad()
def fit_feature_gep(learner, batch, valid, policy):
    potential = learner.potential
    agents, width = potential.coefficients.shape
    ridge = learner.args.gep_eps
    metric = np.eye(width + 1)
    signal = np.zeros((agents, width + 1, width + 1))
    noise = np.zeros_like(signal)
    reference_scale = np.zeros(agents)
    reward_contrast = np.zeros(agents, dtype=bool)
    learner.oracle_seconds = learner.unique_query_count = queries = 0
    for groups in learner._query_chunks(learner._sampled_chunks(batch, valid, policy)):
        rewards, done, following, _ = learner._prepare_potential_queries([groups])[0]
        successor = potential.features(following).double() * (~done[:, None]) * learner.args.gamma
        values = torch.cat((successor, rewards.double()[:, None]), dim=-1)
        queries += len(values)
        offset = 0
        rows = {}
        for group in groups:
            _, actions, agent, probs, weight, *_ = group
            shape = actions.shape[:-1]
            size = shape.numel()
            v = values[offset:offset + size].reshape(*shape, width + 1)
            offset += size
            reward = v[..., -1]
            contrast = (reward.masked_fill(probs == 0, -torch.inf).max() !=
                        reward.masked_fill(probs == 0, torch.inf).min())
            # Upper bound on uncancelled focal covariance trace (Jensen).
            scale = 4 * weight * (v.square().sum(-1) * probs).sum(-1).mean()
            c, diff = contrast_rows(v, probs, weight)
            left, right, scales, contrasts = rows.setdefault(agent, ([], [], [], []))
            scales.append(scale)
            contrasts.append(contrast)
            left.append(c)
            right.append(diff)
        for i, (left, right, scales, contrasts) in rows.items():
            reference_scale[i] += float(torch.stack(scales).sum())
            reward_contrast[i] |= bool(torch.stack(contrasts).any())
            c = torch.cat(left).cpu().numpy()
            d = torch.cat(right).cpu().numpy()
            signal[i] += c.T @ c
            noise[i] += d.T @ d

    cap = getattr(learner.args, 'gep_shaping_rms_cap', 0.)
    if cap:
        phi_features = potential.features(batch['state']).double()
        differences = (learner.args.gamma * (~batch['terminated'][:, :-1].bool()) *
                       phi_features[:, 1:] - phi_features[:, :-1])[valid]
        differences = differences.cpu().numpy()
        gram = differences.T @ differences / len(differences)
    fallback_agents = 0
    for i, (a, b) in enumerate(zip(signal, noise)):
        threshold = max(1e-10, 64*np.finfo(float).eps*max(queries,width+1)*reference_scale[i])
        if cap and reward_contrast[i]:
            x, status = solve_rms_limited(a, b, gram, cap, ridge, threshold)
        elif cap:
            x, status = metric[-1], 'no_reward_contrast'
        else:
            x, status = solve_restricted(a, b, metric, ridge, threshold)
        if status != 'accepted':
            fallback_agents += 1
        potential.coefficients[i].copy_(torch.from_numpy(x[:-1]))
        s, n = x @ a @ x, x @ b @ x
        learner._log(f'potential_signal_agent_{i}', s)
        learner._log(f'potential_noise_agent_{i}', n)
        learner._log(f'potential_ratio_agent_{i}', s / (n + ridge * (x @ x)))
    learner._log('gep_fallback_agents', fallback_agents)
    learner.potential_updates += 1
    learner._log('gep_updates', learner.potential_updates)
    learner._log('counterfactual_evaluations', queries)
    learner._log('counterfactual_unique_queries', learner.unique_query_count)
    learner._log('reward_oracle_seconds', learner.oracle_seconds)

def stratified_timesteps(ids, rewarded, budget):
    """Sample each reward stratum uniformly and return inverse inclusion probabilities."""
    count = min(len(ids), budget)
    groups = [ids[rewarded], ids[~rewarded]]
    if count < 2 or any(len(group) == 0 for group in groups):
        indices = torch.randperm(len(ids), device=ids.device)[:count]
        return ids[indices], torch.full((count,), len(ids)/count, device=ids.device)
    take = max(min(len(groups[0]), max(1, count // 4)), count - len(groups[1]))
    selected, weights = [], []
    for group, k in zip(groups, (take, count-take)):
        selected.append(group[torch.randperm(len(group), device=ids.device)[:k]])
        weights.append(torch.full((k,), len(group)/k, device=ids.device))
    return torch.cat(selected), torch.cat(weights)
