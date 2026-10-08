import random

import torch


class PopulationManager:
    """Population Manager."""

    def __init__(self, recent_pool_size: int, archive_pool_size: int):
        self.recent_pool_size = recent_pool_size
        self.archive_pool_size = archive_pool_size

        self.recent_pool: list[dict[str, torch.Tensor]] = []
        self.archive_pool: list[dict[str, torch.Tensor]] = []

        # Reservoir sampling counter.
        self.archive_attempts = 0

    def initialize_pools(self, initial_state_dict: dict[str, torch.Tensor]):
        """Populate pools initially."""
        cloned_dict = {key: value.detach().clone() for key, value in initial_state_dict.items()}
        self.recent_pool.append(cloned_dict)
        self.archive_pool.append(cloned_dict)
        self.archive_attempts += 1

    def update_recent(self, current_state_dict: dict[str, torch.Tensor]):
        """Add a state_dict to the Recent Pool."""
        cloned_dict = {key: value.detach().clone() for key, value in current_state_dict.items()}
        self.recent_pool.append(cloned_dict)

        if len(self.recent_pool) > self.recent_pool_size:
            self.recent_pool.pop(0)

    def update_archive(self, current_state_dict: dict[str, torch.Tensor]):
        """Add a state_dict to the Archive Pool."""
        self.archive_attempts += 1
        cloned_dict = {key: value.detach().clone() for key, value in current_state_dict.items()}

        if len(self.archive_pool) < self.archive_pool_size:
            self.archive_pool.append(cloned_dict)

        else:
            replace_index = random.randint(0, self.archive_attempts - 1)

            if replace_index < self.archive_pool_size:
                self.archive_pool[replace_index] = cloned_dict

    def sample_recent(self) -> dict[str, torch.Tensor]:
        """Returns a random state_dict from the Recent Pool."""
        sample_index = random.randint(0, len(self.recent_pool) - 1)

        return self.recent_pool[sample_index]

    def sample_archive(self) -> dict[str, torch.Tensor]:
        """Returns a random state_dict from the Archive Pool."""
        sample_index = random.randint(0, len(self.archive_pool) - 1)

        return self.archive_pool[sample_index]
