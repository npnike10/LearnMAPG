"""Fixed-layout Micro-LBF used for exact-model comparisons."""
from lbforaging.foraging.environment import ForagingEnv


class MicroLBF(ForagingEnv):
    def __init__(self, navigation_start=False):
        self.navigation_start = navigation_start
        super().__init__(players=2, min_player_level=1, max_player_level=1,
                         field_size=(4, 4), min_food_level=2, max_food_level=2,
                         max_num_food=1, sight=4, max_episode_steps=50,
                         force_coop=True, normalize_reward=True, penalty=0.0)

    def reset(self, seed=None, options=None):
        # Native spawn checks player positions left over from the previous episode.
        for player in self.players:
            player.position = None
        obs, info = super().reset(seed=0, options=options)
        if self.navigation_start:
            for player, position in zip(self.players, ((0, 0), (0, 3))):
                player.position = position
            self._gen_valid_moves()
            obs = self._make_gym_obs()
            self.first_ready = None
        return obs, info

    def step(self, actions):
        obs, rewards, done, _, info = super().step(actions)
        collected = not self.field.any()
        cutoff = done and not collected
        info["episode_limit"] = cutoff
        if self.navigation_start:
            if self.first_ready is None and not collected:
                # Fixed single level-two food and two level-one players.
                if all(abs(p.position[0]-2) + abs(p.position[1]-1) == 1 for p in self.players):
                    self.first_ready = self.current_step
            if collected or cutoff:
                info["reached_ready"] = int(self.first_ready is not None)
                info["first_ready_steps"] = self.first_ready if self.first_ready is not None else 50
        return obs, rewards, collected, cutoff, info
