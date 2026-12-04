"""Reachability and policy inputs for fixed-layout Micro-LBF."""
from functools import lru_cache
from itertools import product

import numpy as np
import torch

from .base import TabularDynamicsAdapter


@lru_cache(maxsize=1)
def _enumerate(navigation_start=False):
    from envs.micro_lbf import MicroLBF

    env = MicroLBF(navigation_start=navigation_start)
    initial, _ = env.reset()
    field = env.field.copy()
    observations = [np.asarray(initial)]
    ids = {tuple(initial[0]): 0}
    successors = []
    terminal_obs = None
    for obs in observations:
        row = []
        for actions in product(range(6), repeat=2):
            env.field[:] = field
            env.current_step = 0
            env._game_over = False
            for player, triple in zip(env.players, obs[0, 3:].reshape(2, 3)):
                player.position = tuple(map(int, triple[:2]))
            env._gen_valid_moves()
            after, _, done, _, _ = env.step(actions)
            if done:
                terminal_obs = np.asarray(after)
                row.append(-1)
            else:
                key = tuple(after[0])
                if key not in ids:
                    ids[key] = len(observations)
                    observations.append(np.asarray(after))
                row.append(ids[key])
        successors.append(row)
    env.close()
    if terminal_obs is None:
        raise ValueError("Micro-LBF layout has no reachable collection.")
    terminal = len(observations)
    observations.append(terminal_obs)
    successors.append([terminal] * 36)
    successors = np.asarray(successors)
    successors[successors == -1] = terminal
    return np.asarray(observations), successors


class MicroLBFAdapter(TabularDynamicsAdapter):
    def __init__(self, args):
        super().__init__(args)
        if (self.n_agents, self.n_actions) != (2, 6) or args.env_args["key"].split(":")[-1] != "Foraging-micro-4x4-2p-1f-coop-v3":
            raise ValueError("micro_lbf requires the fixed two-player Micro-LBF task.")
        self.obs, self.successors = _enumerate(args.env_args.get("navigation_start", False))
        self.horizon = args.env_args["time_limit"]
        self.position_ids = np.full((16, 16), -1)
        for i, obs in enumerate(self.obs[:-1]):
            a, b = obs[0, 3:].reshape(2, 3).astype(int)
            self.position_ids[4*a[0]+a[1], 4*b[0]+b[1]] = i

    def get_num_states(self):
        return len(self.obs)

    def get_non_terminal_states(self):
        return list(range(len(self.obs)-1))

    def get_terminal_state(self):
        return len(self.obs)-1

    def get_initial_state_distribution(self):
        rho = np.zeros((self.get_terminal_state(), 1))
        rho[0] = 1
        return rho

    def get_active_agents_per_state(self):
        return {s: [0, 1] for s in self.get_non_terminal_states()}

    def get_policy_inputs(self):
        return dict(state=self.obs.reshape(-1, 18), obs=self.obs,
                    avail_actions=np.ones((len(self.obs), 2, 6), dtype=int))

    def get_transition_probabilities(self, state_indices, joint_actions):
        a, b = np.asarray(joint_actions).T
        next_ids = self.successors[state_indices, 6*a+b]
        result = np.zeros((len(next_ids), len(self.obs)))
        result[np.arange(len(next_ids)), next_ids] = 1
        return result

    def states_to_indices(self, state_batch):
        if state_batch.shape[-1] != 18:
            raise ValueError("Micro-LBF state must concatenate two nine-value observations.")
        a, b = state_batch[..., 3:5], state_batch[..., 6:8]
        positions = torch.as_tensor(self.position_ids, device=state_batch.device)
        coords = state_batch[..., [3, 4, 6, 7]]
        if ((coords < 0) | (coords >= 4) | (coords != coords.long())).any():
            raise ValueError("Invalid Micro-LBF player coordinates.")
        ids = positions[(4 * a[..., 0] + a[..., 1]).long(), (4 * b[..., 0] + b[..., 1]).long()]
        terminal = (state_batch[..., :3] == state_batch.new_tensor([-1, -1, 0])).all(-1)
        table = torch.as_tensor(self.obs.reshape(-1, 18), device=state_batch.device)
        expected = table[ids]
        if terminal.any():
            # Both loaders keep their adjacent positions in the final observation.
            food = table[0, :2]
            adjacent = ((a - food).abs().sum(-1) == 1) & ((b - food).abs().sum(-1) == 1)
            if (terminal & ~adjacent).any():
                raise ValueError("Invalid Micro-LBF collection positions.")
            empty = expected.new_tensor([-1, -1, 0])
            expected[..., :3] = torch.where(terminal[..., None], empty, expected[..., :3])
            expected[..., 9:12] = torch.where(terminal[..., None], empty, expected[..., 9:12])
        unknown = (ids < 0) | (expected != state_batch).any(-1)
        if unknown.any():
            raise ValueError(f"Unknown Micro-LBF state: {state_batch[unknown][:3].tolist()}")
        return ids.masked_fill(terminal, self.get_terminal_state())

    def get_diagnostic_spec(self):
        return dict(objective="discounted", collection_horizon=self.horizon,
                    reward_mode="deterministic", boundary="terminal_or_limit",
                    terminal_observation_aliases=True)
