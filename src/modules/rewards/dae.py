"""Recurrent immediate reward model from Li, Xie & Lu (2022), Eq. 19.

Reference: liyheng/DAE at cdd9c906d4048c0e6676e1f3f7161f5ba882a2fd, R_Reward.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DAEReward(nn.Module):
    """Predict every focal action's reward from state and teammates' actions."""

    def __init__(self, state_dim, n_agents, n_actions):
        super().__init__()
        self.n_actions = n_actions
        self.register_buffer("focal", torch.eye(n_agents, dtype=torch.bool).unsqueeze(-1),
                             persistent=False)
        width = 128

        def linear(inputs, outputs):
            layer = nn.Linear(inputs, outputs)
            nn.init.orthogonal_(layer.weight)
            nn.init.zeros_(layer.bias)
            return layer

        self.fc0 = nn.Sequential(linear(n_agents * n_actions, width), nn.ReLU())
        self.fc1 = nn.Sequential(linear(state_dim, width), nn.ReLU(), nn.LayerNorm(width))
        self.fc2 = nn.Sequential(linear(2 * width, width), nn.ReLU(), nn.LayerNorm(width))
        self.rnn = nn.GRU(width, width, batch_first=True)
        for name, param in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            else:
                nn.init.zeros_(param)
        self.norm = nn.LayerNorm(width)
        self.v_out = linear(width, n_actions)

    def forward(self, state, actions, hidden=None):
        """Map [episode, time, agent] actions to one reward vector per agent."""
        batch, time, agents = actions.shape
        # Keep the ordered action slots, zeroing only the focal agent's block.
        joint = F.one_hot(actions, self.n_actions).to(state.dtype)
        others = joint.unsqueeze(2).masked_fill(self.focal, 0).flatten(-2)
        context = self.fc1(state).unsqueeze(2).expand(-1, -1, agents, -1)
        features = self.fc2(torch.cat((context, self.fc0(others)), dim=-1))

        # Each (episode, focal agent) has its own history. Only normalize the
        # output, carrying the original GRU hidden state into the next chunk.
        sequence = features.transpose(1, 2).reshape(batch * agents, time, -1)
        output, hidden = self.rnn(sequence, hidden)
        predictions = self.v_out(self.norm(output))
        return predictions.view(batch, agents, time, -1).transpose(1, 2), hidden
