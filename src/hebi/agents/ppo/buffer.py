from typing import TypedDict

import torch


class Transition(TypedDict):
    """Single step transition."""

    policy_features: torch.Tensor
    policy_hidden_state: torch.Tensor
    value_features: torch.Tensor
    value_hidden_state: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    valid_mask: torch.Tensor
    active_mask: torch.Tensor
    done: torch.Tensor


class TrajectoryBuffer:
    """Trajectory replay buffer."""

    def __init__(
        self,
        policy_in_channels: int,
        value_in_channels: int,
        board_size: int,
        num_steps: int,
        num_envs: int,
        gru_hidden_dim: int,
        device: torch.device,
    ):
        """Initialize."""
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device
        self.step = 0

        # Preallocate memory for the buffer.
        self.policy_features_list = torch.zeros((num_steps, num_envs, policy_in_channels, board_size, board_size), dtype=torch.float32, device=device)
        self.policy_hidden_state_list = torch.zeros((num_steps, num_envs, gru_hidden_dim), dtype=torch.float32, device=device)
        self.value_features_list = torch.zeros((num_steps, num_envs, value_in_channels, board_size, board_size), dtype=torch.float32, device=device)
        self.value_hidden_state_list = torch.zeros((num_steps, num_envs, gru_hidden_dim), dtype=torch.float32, device=device)
        self.action_list = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
        self.reward_list = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.log_prob_list = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.value_list = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
        self.valid_mask_list = torch.zeros((num_steps, num_envs, 4), dtype=torch.bool, device=device)
        self.active_mask_list = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=device)
        self.done_list = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=device)

    def add_batch(
        self,
        policy_features_list: torch.Tensor,
        policy_hidden_state_list: torch.Tensor,
        value_features_list: torch.Tensor,
        value_hidden_state_list: torch.Tensor,
        action_list: torch.Tensor,
        reward_list: torch.Tensor,
        log_prob_list: torch.Tensor,
        value_list: torch.Tensor,
        valid_mask_list: torch.Tensor,
        active_mask_list: torch.Tensor,
        done_list: torch.Tensor,
    ):
        """Adds a batched step to the buffer."""
        self.policy_features_list[self.step].copy_(policy_features_list, non_blocking=True)
        self.policy_hidden_state_list[self.step].copy_(policy_hidden_state_list, non_blocking=True)
        self.value_features_list[self.step].copy_(value_features_list, non_blocking=True)
        self.value_hidden_state_list[self.step].copy_(value_hidden_state_list, non_blocking=True)
        self.action_list[self.step].copy_(action_list, non_blocking=True)
        self.reward_list[self.step].copy_(reward_list, non_blocking=True)
        self.log_prob_list[self.step].copy_(log_prob_list, non_blocking=True)
        self.value_list[self.step].copy_(value_list, non_blocking=True)
        self.valid_mask_list[self.step].copy_(valid_mask_list, non_blocking=True)
        self.active_mask_list[self.step].copy_(active_mask_list, non_blocking=True)
        self.done_list[self.step].copy_(done_list, non_blocking=True)

        self.step += 1

    def sample_all(self) -> dict[str, torch.Tensor]:
        """Returns the all stored trajectories."""
        return {
            "policy_features_list": self.policy_features_list[: self.step],
            "policy_hidden_state_list": self.policy_hidden_state_list[: self.step],
            "value_features_list": self.value_features_list[: self.step],
            "value_hidden_state_list": self.value_hidden_state_list[: self.step],
            "action_list": self.action_list[: self.step],
            "reward_list": self.reward_list[: self.step],
            "log_prob_list": self.log_prob_list[: self.step],
            "value_list": self.value_list[: self.step],
            "valid_mask_list": self.valid_mask_list[: self.step],
            "active_mask_list": self.active_mask_list[: self.step],
            "done_list": self.done_list[: self.step],
        }

    def clear(self):
        """Clears the all stored trajectories."""
        self.step = 0
