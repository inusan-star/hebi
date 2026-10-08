import random

import numpy as np

from hisss import UP, RIGHT, DOWN, LEFT, process_state

from hebi.agents.base import BaseAgent
import hebi.agents.ppo.params as params


class RandomAgent(BaseAgent):
    """Random agent."""

    def __init__(self) -> None:
        """Initialize."""
        self.memory_map: np.ndarray | None = None

    def get_name(self) -> str:
        return "Random"

    def start(self, state_json: str):
        # Initialize memory map.
        self.memory_map = np.zeros(params.BOARD_SIZE * params.BOARD_SIZE, dtype=np.int32)

    def move(self, state_json: str) -> int:
        # Get safe moves.
        safe_moves = process_state(self.memory_map, state_json)
        safe_moves = np.flatnonzero(safe_moves)

        # Fallback to all moves.
        if safe_moves.size == 0:
            safe_moves = np.array([UP, RIGHT, DOWN, LEFT])

        # Sample action.
        chosen_move = random.choice(safe_moves)

        return int(chosen_move)

    def end(self, state_json: str):
        pass
