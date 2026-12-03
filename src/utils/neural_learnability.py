"""Networks and exact conditional action moments for neural learnability."""
import torch as th
from torch import nn

class Potential(nn.Module):

    def __init__(self, state_dim, agents, bound=300.0, hidden=128):
        super().__init__()
        self.agents, self.bound = (agents, bound)
        self.net = nn.Sequential(nn.Linear(state_dim + agents, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.normal_(self.net[-1].weight, std=0.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, states, ids):
        identity = th.nn.functional.one_hot(ids.long(), self.agents).to(states)
        raw = self.net(th.cat((states, identity), -1)).squeeze(-1)
        return self.bound * th.tanh(raw / self.bound)

    def all_agents(self, states):
        ids = th.arange(self.agents, device=states.device)
        return self(states.unsqueeze(-2).expand(*states.shape[:-1], self.agents, states.shape[-1]), ids.expand(*states.shape[:-1], self.agents))

class IndependentPotential(nn.Module):
    """Independent agent MLPs, with count-bucketed batched query evaluation."""

    def __init__(self, state_dim, agents, bound=300.0, hidden=128):
        super().__init__()
        self.agents, self.bound = agents, bound
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for layer, (inputs, outputs) in enumerate(((state_dim, hidden), (hidden, hidden), (hidden, 1))):
            # Match nn.Linear initialization per independent network.
            linears = [nn.Linear(inputs, outputs) for _ in range(agents)]
            if layer == 2:
                for linear in linears:
                    nn.init.normal_(linear.weight, std=0.001)
                    nn.init.zeros_(linear.bias)
            self.weights.append(nn.Parameter(th.stack([x.weight.detach() for x in linears])))
            self.biases.append(nn.Parameter(th.stack([x.bias.detach() for x in linears])))

    def _evaluate(self, states, agents):
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            states = th.bmm(states, weight[agents].transpose(1, 2)) + bias[agents, None, :]
            if layer < 2:
                states = th.relu(states)
        return self.bound * th.tanh(states.squeeze(-1) / self.bound)

    def forward(self, states, ids):
        shape = states.shape[:-1]
        states, ids = states.reshape(-1, states.shape[-1]), ids.expand(shape).reshape(-1).long()
        if not ids.numel():
            return states.new_empty(shape)
        if bool(((ids < 0) | (ids >= self.agents)).any()):
            raise ValueError('Potential agent ID out of range')
        order = th.argsort(ids, stable=True)
        counts = th.bincount(ids, minlength=self.agents)
        offsets = counts.cumsum(0) - counts
        # Power-of-two count buckets bound padding to less than twice real queries.
        buckets = {}
        for agent, count in enumerate(counts.tolist()):
            if count:
                buckets.setdefault((count - 1).bit_length(), []).append(agent)
        result = states.new_zeros(len(ids))
        for power, members in buckets.items():
            agents = th.tensor(members, device=ids.device)
            positions = th.arange(1 << power, device=ids.device)[None, :]
            valid = positions < counts[agents, None]
            sorted_rows = offsets[agents, None] + positions
            rows = order[sorted_rows.clamp_max(len(ids) - 1)]
            values = self._evaluate(states[rows], agents)
            result = result.index_copy(0, rows[valid], values[valid])
        return result.reshape(shape)

    def all_agents(self, states):
        shape = states.shape[:-1]
        flat = states.reshape(-1, states.shape[-1])
        values = self._evaluate(flat[None].expand(self.agents, -1, -1),
                                th.arange(self.agents, device=states.device))
        return values.T.reshape(*shape, self.agents)

    def clip_grad_norm_(self, maximum=10.0):
        parameters = [p for p in self.parameters() if p.grad is not None]
        norms = th.stack([p.grad.flatten(1).norm(2, dim=1) for p in parameters]).norm(2, dim=0)
        if not bool(th.isfinite(norms).all()):
            raise RuntimeError('Nonfinite independent potential gradient norm')
        factors = (maximum / (norms + 1e-6)).clamp(max=1)
        for p in parameters:
            p.grad.mul_(factors.reshape(self.agents, *([1] * (p.ndim - 1))))
        return norms


def build_potential(state_dim, agents, bound, hidden, architecture='shared'):
    if architecture == 'shared':
        return Potential(state_dim, agents, bound, hidden)
    if architecture == 'independent':
        return IndependentPotential(state_dim, agents, bound, hidden)
    raise ValueError(f'Unknown potential architecture: {architecture}')

class DeltaModel(nn.Module):

    def __init__(self, state_dim, agents, actions, hidden=256):
        super().__init__()
        self.actions = actions
        self.net = nn.Sequential(nn.Linear(state_dim + agents * actions, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, state_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, states, actions):
        onehot = th.nn.functional.one_hot(actions.long(), self.actions).flatten(-2).to(states)
        return self.net(th.cat((states, onehot), -1))

    def predict_next_state(self, states, joint_actions, num_samples=1):
        if num_samples < 1:
            raise ValueError('num_samples must be positive')
        return (states + self(states, joint_actions)).unsqueeze(1).expand(-1, num_samples, -1)

def action_moments(values, probabilities):
    """values [..., K, 2, A], probabilities [..., A]; population variances."""
    p = probabilities[..., None, None, :]
    mean = (p * values).sum(-1, keepdim=True)
    variance = (p * (values - mean).square()).sum(-1)
    signal = variance.sum(-1).mean(-1)
    noise = (probabilities[..., None, :] * (values[..., 0, :] - values[..., 1, :]).square()).sum(-1).mean(-1)
    return (signal, noise)

class TransitionReplay:

    def __init__(self, capacity):
        self.capacity, self.size, self.cursor = (capacity, 0, 0)
        self.data = None

    def append(self, states, actions, following):
        rows = [x.detach().cpu() for x in (states, actions, following)]
        if not len(states):
            return
        if self.data is None:
            self.data = [th.empty((self.capacity, *x.shape[1:]), dtype=x.dtype) for x in rows]
        for j in range(len(states)):
            for dest, src in zip(self.data, rows):
                dest[self.cursor].copy_(src[j])
            self.cursor = (self.cursor + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, count, device):
        idx = th.randint(self.size, (count,))
        return [x[idx].to(device) for x in self.data]

    def state_dict(self):
        return dict(size=self.size, cursor=self.cursor, capacity=self.capacity, data=None if self.data is None else [x[:self.size].clone() for x in self.data])

    def load_state_dict(self, saved):
        if saved['capacity'] != self.capacity:
            raise ValueError('Transition buffer capacity changed')
        self.size, self.cursor = (saved['size'], saved['cursor'])
        if saved['data'] is not None:
            self.data = [th.empty((self.capacity, *x.shape[1:]), dtype=x.dtype) for x in saved['data']]
            for dest, src in zip(self.data, saved['data']):
                dest[:self.size].copy_(src.cpu())
