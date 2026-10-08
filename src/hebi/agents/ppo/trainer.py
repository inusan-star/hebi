import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hebi.agents.ppo.buffer import TrajectoryBuffer
from hebi.agents.ppo.model import CNNGRUNet


@torch.compile(fullgraph=True, dynamic=False)
def compute_gae_compiled(
    reward_stack: torch.Tensor,
    value_stack: torch.Tensor,
    done_stack: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE (Fused CUDA Kernel)."""
    sequence_length = reward_stack.size(0)
    advantage_stack = torch.zeros_like(reward_stack)
    last_advantage = torch.tensor(0.0, dtype=value_stack.dtype, device=value_stack.device)

    # Iterate backwards to compute advantage.
    for step_index in reversed(range(sequence_length)):
        if step_index == sequence_length - 1:
            next_value = last_value
            is_terminal = 1.0 - done_stack[step_index].float()

        else:
            next_value = value_stack[step_index + 1]
            is_terminal = 1.0 - done_stack[step_index].float()

        delta = reward_stack[step_index] + gamma * next_value * is_terminal - value_stack[step_index]
        advantage_stack[step_index] = last_advantage = delta + gamma * gae_lambda * is_terminal * last_advantage

    # Calculate returns.
    return_stack = advantage_stack + value_stack

    return advantage_stack, return_stack


class PPOTrainer:
    """PPO trainer."""

    def __init__(
        self,
        model: CNNGRUNet,
        device: torch.device,
        num_steps: int,
        num_envs: int,
        learning_rate: float,
        gamma: float,
        gae_lambda: float,
        clip_epsilon: float,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
        num_epochs: int,
        mini_batch_size: int,
    ):
        self.model = model
        self.device = device
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-5, fused=True)
        self.scaler = torch.amp.GradScaler("cuda")

        # Hyperparameters.
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.mini_batch_size = mini_batch_size

    def update(self, buffer: TrajectoryBuffer, last_value: torch.Tensor) -> dict[str, float]:
        """Executes batched update."""
        data = buffer.sample_all()

        # Extract transition tensors.
        policy_features_stack = data["policy_features_list"]
        policy_hidden_state_stack = data["policy_hidden_state_list"]
        value_features_stack = data["value_features_list"]
        value_hidden_state_stack = data["value_hidden_state_list"]
        action_stack = data["action_list"]
        reward_stack = data["reward_list"]
        old_log_prob_stack = data["log_prob_list"]
        old_value_stack = data["value_list"]
        valid_mask_stack = data["valid_mask_list"]
        active_mask_stack = data["active_mask_list"]
        done_stack = data["done_list"]

        # Compute GAE.
        advantage_stack, return_stack = compute_gae_compiled(
            reward_stack=reward_stack,
            value_stack=old_value_stack,
            done_stack=done_stack,
            last_value=last_value,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        # Global advantage normalization statistics.
        valid_element_count = active_mask_stack.sum() + 1e-8
        masked_advantages = advantage_stack * active_mask_stack
        advantage_mean = masked_advantages.sum() / valid_element_count
        advantage_variance = ((masked_advantages - advantage_mean) ** 2 * active_mask_stack).sum() / valid_element_count
        advantage_std = torch.sqrt(advantage_variance) + 1e-8
        advantage_stack -= advantage_mean
        advantage_stack /= advantage_std

        env_indices = torch.arange(self.num_envs, device=self.device)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy_loss = 0.0
        batch_count = 0

        # Multiple epochs.
        for _ in range(self.num_epochs):
            # Shuffle environment indices randomly.
            env_indices = env_indices[torch.randperm(self.num_envs, device=self.device)]

            for batch_start in range(0, self.num_envs, self.mini_batch_size):
                mb_env_indices = env_indices[batch_start : batch_start + self.mini_batch_size]

                # Slice mini-batch data.
                mb_policy_features = policy_features_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                md_policy_hidden_state = policy_hidden_state_stack[0, mb_env_indices].unsqueeze(0).contiguous()
                mb_value_features = value_features_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                md_value_hidden_state = value_hidden_state_stack[0, mb_env_indices].unsqueeze(0).contiguous()
                mb_action = action_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_old_log_prob = old_log_prob_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_advantage = advantage_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_return = return_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_valid_mask = valid_mask_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_active_mask = active_mask_stack[:, mb_env_indices].transpose(0, 1).contiguous()
                mb_done = done_stack[:, mb_env_indices].transpose(0, 1).contiguous()

                # Flatten tensors.
                mb_action_flat = mb_action.flatten()
                mb_old_log_prob_flat = mb_old_log_prob.flatten()
                mb_advantage_flat = mb_advantage.flatten()
                mb_return_flat = mb_return.flatten()
                mb_valid_mask_flat = mb_valid_mask.flatten(0, 1)
                mb_active_mask_flat = mb_active_mask.flatten()

                self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda"):
                    # Forward pass.
                    logits, _, value, _ = self.model(mb_policy_features, md_policy_hidden_state, mb_value_features, md_value_hidden_state, mb_done)
                    value = value.squeeze(-1)

                    # Apply action mask.
                    logits = logits.masked_fill(~mb_valid_mask_flat, -6e4)

                    # Recalculate probabilities.
                    dist = torch.distributions.Categorical(logits=logits)
                    new_log_prob_flat = dist.log_prob(mb_action_flat)
                    entropy = dist.entropy()

                    # Calculate valid count.
                    valid_count = mb_active_mask_flat.sum() + 1e-8

                    # Calculate policy loss.
                    ratio = torch.exp(new_log_prob_flat - mb_old_log_prob_flat)
                    surrogate1 = ratio * mb_advantage_flat
                    surrogate2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * mb_advantage_flat
                    policy_loss = -torch.min(surrogate1, surrogate2)
                    policy_loss = (policy_loss * mb_active_mask_flat).sum() / valid_count

                    # Calculate value loss.
                    value_loss = F.mse_loss(value, mb_return_flat, reduction="none")
                    value_loss = (value_loss * mb_active_mask_flat).sum() / valid_count

                    # Calculate entropy loss.
                    entropy_loss = (entropy * mb_active_mask_flat).sum() / valid_count
                    entropy_loss = -entropy_loss

                    # Combine total loss.
                    total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                # Update model parameters.
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += -entropy_loss.item()
                batch_count += 1

        return {
            "policy_loss": total_policy_loss / batch_count,
            "value_loss": total_value_loss / batch_count,
            "entropy_loss": total_entropy_loss / batch_count,
        }
