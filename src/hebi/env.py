import hisss
from hisss.game.config import BattleSnakeConfig
from hisss.game.encoding import BestRestrictedEncodingConfig
from hisss.game.rewards import KillBattleSnakeRewardConfig

from hebi.drawer import BattlesnakeBlackoutDrawer


class BattlesnakeBlackoutEnv:
    """Multi-agent environment for Battlesnake Blackout."""

    def __init__(self, pbrs_scale: float = 0.0, pbrs_gamma: float = 1.0):
        self.config = BattleSnakeConfig(
            w=15,
            h=15,
            num_players=4,
            min_food=1,
            food_spawn_chance=25,
            ec=BestRestrictedEncodingConfig(),
            init_snake_len=[3, 3, 3, 3],
            all_actions_legal=True,
            reward_cfg=KillBattleSnakeRewardConfig(),
            view_radius=5,
        )
        self.env = hisss.BattleSnakeGame(self.config)
        self.num_players = self.config.num_players
        self._previous_alive_players = list(range(self.num_players))

        self.pbrs_scale = pbrs_scale
        self.pbrs_gamma = pbrs_gamma
        self._prev_phi = {i: 0.0 for i in range(self.num_players)}

        self.drawer = BattlesnakeBlackoutDrawer()

    def seed(self, seed: int):
        """Set random seed."""
        hisss.set_seed(seed)

    def reset(self) -> dict[int, str]:
        """Reset env and return initial obs."""
        self.env.reset()
        self._previous_alive_players = list(range(self.num_players))

        if self.pbrs_scale > 0.0:
            self._prev_phi = hisss.compute_pbrs(self.env.get_state())

        return self._get_obs(force_all=True)

    def perfect_obs(self, player_index: int) -> str:
        """Get perfect obs."""
        return hisss.to_battlesnake_json(self.env, player_index, include_eliminated=True, ignore_fog=True)

    def step(self, actions: dict[int, int]) -> tuple[dict[int, str], dict[int, float], bool]:
        """Advance game by one step."""
        moves = []

        for player_index in range(self.num_players):
            if self.env.is_player_at_turn(player_index):
                moves.append(actions[player_index])

        self.env.step(actions=tuple(moves))

        done = self.env.is_terminal()
        obs = self._get_obs(force_all=done)
        base_rewards = self._get_rewards()
        rewards = base_rewards

        if self.pbrs_scale > 0.0:
            if done:
                curr_phi = {i: 0.0 for i in range(self.num_players)}

            else:
                curr_phi = hisss.compute_pbrs(self.env.get_state())

            for i in range(self.num_players):
                pbrs_diff = (self.pbrs_gamma * curr_phi[i]) - self._prev_phi[i]
                rewards[i] += self.pbrs_scale * pbrs_diff

            self._prev_phi = curr_phi

        return obs, rewards, done

    def render(self):
        """Render frame."""
        state_json = self.perfect_obs(0)
        return self.drawer.draw_frame(state_json)

    def _get_obs(self, force_all: bool = False) -> dict[int, str]:
        """Get obs for target players."""
        obs = {}

        for player_index in range(self.num_players):
            if self.env.is_player_at_turn(player_index) or force_all:
                obs[player_index] = hisss.to_battlesnake_json(self.env, player_index, include_eliminated=True)

        return obs

    def _get_rewards(self) -> dict[int, float]:
        """Get rewards."""
        elimination_events = self.env.get_state().elimination_events or {}
        alive_players = [player_index for player_index in range(self.num_players) if player_index not in elimination_events]

        num_previous_alive_players = len(self._previous_alive_players)
        num_alive_players = len(alive_players)

        rewards = {player_index: 0.0 for player_index in range(self.num_players)}
        just_eliminated_players = [player_index for player_index in self._previous_alive_players if player_index not in alive_players]

        if num_alive_players < num_previous_alive_players:
            is_top2_determined = (num_previous_alive_players > 2) and (num_alive_players <= 2)
            is_top1_determined = (num_previous_alive_players > 1) and (num_alive_players <= 1)

            if is_top2_determined:
                for player_index in alive_players:
                    rewards[player_index] += 1.0

                if num_alive_players <= 1:
                    for player_index in just_eliminated_players:
                        rewards[player_index] += 1.0

            if is_top1_determined:
                for player_index in alive_players:
                    rewards[player_index] += 1.0

                if num_alive_players == 0:
                    for player_index in just_eliminated_players:
                        rewards[player_index] += 1.0

        self._previous_alive_players = alive_players

        return rewards
