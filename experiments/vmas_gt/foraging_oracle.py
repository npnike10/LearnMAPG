"""Integrate native individual foraging payoffs into the original team mean."""
from dataclasses import dataclass

import torch

from oracle import isolated_simulator_rng, tensor_fork
from target_oracle import TargetRewardRunner


@dataclass
class IndividualPayoffs:
    # The final axis uses the learner's padded action space. Illegal moves have zero policy mass.
    values: torch.Tensor

    def rows(self, indices):
        return IndividualPayoffs(self.values[indices])


@torch.no_grad()
def conditional_foraging(payoffs, actions, probabilities, method):
    values = payoffs.values
    probabilities = probabilities.detach().double()
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    chosen = values.gather(2, actions.unsqueeze(-1)).squeeze(-1)
    native_team = chosen.T.contiguous().mean(0)
    lanes, agents, width = values.shape
    if method == 'marginal':
        expected = (values * probabilities).sum(-1)
        result = (expected.sum(1, keepdim=True) - expected + chosen.double()) / agents
    elif method == 'difference':
        # Compute each counterfactual team mean with the same float precision as the actual rollout.
        panels = chosen.T.expand(agents, width, agents, lanes).clone()
        focal = torch.arange(agents)
        panels[focal, :, focal, :] = values.permute(1, 2, 0)
        alternatives = panels.contiguous().mean(2).permute(2, 0, 1)
        result = native_team.double().unsqueeze(1) - (probabilities * alternatives).sum(-1)
    else:
        raise ValueError(method)
    return result.float(), native_team


class NativeForagingOracle:
    def __init__(self, env, schema, task):
        self.env, self.schema = env, schema
        self.sizes = [int(space.n) for space in env.action_space]
        if (task['scenario'] != 'simple_world_comm' or env.scenario.adversaries()
                or env.world._substeps != 1 or env.world.joints
                or any(a.action_script is not None for a in env.agents)
                or not env.world.food or any(item.movable for item in env.world.landmarks)):
            raise ValueError('The native foraging reward requires one substep, fixed food and no adversaries.')

    @torch.no_grad()
    def factors(self):
        lanes, width = self.env.num_envs, max(self.sizes)
        # Contact forces use the common pre-action positions. Each agent's final position and
        # its individual food reward therefore depend only on its own simultaneous move.
        # Evaluate every legal label, including all communications of the leader.
        labels = torch.arange(width).repeat(lanes)
        with isolated_simulator_rng():
            fork = tensor_fork(self.env, self.schema, width)
            _, individual, _, _, _ = fork.step([labels.remainder(size) for size in self.sizes])
        return IndividualPayoffs(torch.stack([reward.reshape(lanes, width) for reward in individual], dim=1))


class ForagingRewardRunner(TargetRewardRunner):
    oracle_class = NativeForagingOracle
    calculate_rewards = staticmethod(conditional_foraging)
