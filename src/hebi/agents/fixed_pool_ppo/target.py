import torch

from hisss import DOWN, LEFT, RIGHT, UP

import hebi.agents.fixed_pool_ppo.params as params


class TargetMaskCalculator:
    """Target-biased action mask calculator."""

    def __init__(self, device: torch.device) -> None:
        """Initialize."""
        # Coordinate grids.
        coordinates = torch.arange(params.BOARD_SIZE, device=device)
        self.grid_y, self.grid_x = torch.meshgrid(coordinates, coordinates, indexing="ij")

        # Action coordinate shifts.
        self.action_dx = torch.zeros(4, dtype=torch.long, device=device)
        self.action_dy = torch.zeros(4, dtype=torch.long, device=device)
        self.action_dy[UP] = 1
        self.action_dx[RIGHT] = 1
        self.action_dy[DOWN] = -1
        self.action_dx[LEFT] = -1

    def get_target_best_mask(
        self,
        policy_features_tensor: torch.Tensor,
        valid_mask: torch.Tensor,
        target_types: torch.Tensor,
    ) -> torch.Tensor:
        """Returns actions biased for the selected target."""
        batch_size = policy_features_tensor.size(0)

        # Get current head coordinates.
        self_head_map = policy_features_tensor[:, params.SELF_HEAD_CHANNEL] > 0.0
        self_head_indices = self_head_map.flatten(1).long().argmax(dim=1)
        self_head_y = torch.div(self_head_indices, params.BOARD_SIZE, rounding_mode="floor")
        self_head_x = self_head_indices.remainder(params.BOARD_SIZE)

        # Build target maps.
        food_map = policy_features_tensor[:, params.FOOD_CHANNEL] > 0.0
        enemy_head_map = policy_features_tensor[:, params.ENEMY_HEAD_CHANNELS].any(dim=1)
        enemy_tail_map = policy_features_tensor[:, params.ENEMY_TAIL_CHANNELS].any(dim=1)
        own_tail_map = policy_features_tensor[:, params.SELF_TAIL_CHANNEL] > 0.0

        target_maps = torch.stack(
            (
                food_map,
                food_map,
                enemy_head_map,
                enemy_head_map,
                enemy_tail_map,
                enemy_tail_map,
                own_tail_map,
            ),
            dim=1,
        )
        batch_indices = torch.arange(batch_size, device=target_types.device)
        target_map = target_maps[batch_indices, target_types]
        target_exists = target_map.flatten(1).any(dim=1)

        # Get next head coordinates.
        next_head_x = self_head_x[:, None] + self.action_dx[None, :]
        next_head_y = self_head_y[:, None] + self.action_dy[None, :]

        # Compute Manhattan distance to targets.
        distances = (next_head_x[:, :, None, None] - self.grid_x[None, None, :, :]).abs() + (
            next_head_y[:, :, None, None] - self.grid_y[None, None, :, :]
        ).abs()
        max_distance = 2 * params.BOARD_SIZE + 1
        distances.masked_fill_(~target_map[:, None, :, :], max_distance)

        # Select all closest or farthest valid actions.
        action_distances = distances.flatten(2).amin(dim=2)
        action_distances.masked_fill_(~valid_mask, max_distance)
        closest_distances = action_distances.amin(dim=1, keepdim=True)

        away_targets = (target_types == 1) | (target_types == 3)
        action_distances.masked_fill_(~valid_mask & away_targets[:, None], -1)
        farthest_distances = action_distances.amax(dim=1, keepdim=True)
        best_distances = torch.where(away_targets[:, None], farthest_distances, closest_distances)

        return (action_distances == best_distances) & valid_mask & target_exists[:, None]
