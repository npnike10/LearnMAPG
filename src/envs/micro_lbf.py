"""Fixed-layout Micro-LBF used for exact-model comparisons."""
from lbforaging.foraging.environment import ForagingEnv


class MicroLBF(ForagingEnv):
    def __init__(self):
        super().__init__(players=2, min_player_level=1, max_player_level=1,
                         field_size=(4, 4), min_food_level=2, max_food_level=2,
                         max_num_food=1, sight=4, max_episode_steps=50,
                         force_coop=True, normalize_reward=True, penalty=0.0)

    def reset(self, seed=None, options=None):
        # Native spawn checks player positions left over from the previous episode.
        for player in self.players:
            player.position = None
        return super().reset(seed=0, options=options)

    def step(self, actions):
        obs, rewards, done, _, info = super().step(actions)
        collected = not self.field.any()
        cutoff = done and not collected
        info["episode_limit"] = cutoff
        return obs, rewards, collected, cutoff, info
