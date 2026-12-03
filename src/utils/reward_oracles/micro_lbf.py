"""Both unit-level players must load adjacent to the single level-two food."""


class MicroLBFRewardOracle:
    def __init__(self, args):
        self.scale = {"sum": 1., "mean": .5}[args.reward_scalarisation]

    def evaluate(self, states, joint_actions):
        food = states[:, :2]
        first = (states[:, 3:5] - food).abs().sum(-1)
        second = (states[:, 6:8] - food).abs().sum(-1)
        collected = ((states[:, 2] == 2) & (first == 1) & (second == 1)
                     & (joint_actions == 5).all(-1))
        return collected.to(states.dtype) * self.scale
