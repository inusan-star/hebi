from abc import abstractmethod


class BaseAgent:
    """Base interface for agents."""

    @abstractmethod
    def get_name(self) -> str:
        """Get agent name."""

    def get_color(self) -> str:
        """Get agent color."""
        return "#8B8D16"

    def get_author(self) -> str:
        """Get agent author."""
        return "HEBI"

    @abstractmethod
    def start(self, state_json: str):
        """Handle game start."""

    @abstractmethod
    def move(self, state_json: str) -> int:
        """Decide move for current turn."""

    @abstractmethod
    def end(self, state_json: str):
        """Handle game end."""
