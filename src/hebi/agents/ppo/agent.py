import numpy as np
import torch

from hisss import UP, process_state

from hebi.agents.base import BaseAgent
from hebi.agents.ppo.model import CNNGRUNet
import hebi.agents.ppo.params as params


class PPOAgent(BaseAgent):
    """PPO agent."""

    def __init__(self, model: CNNGRUNet, device: torch.device) -> None:
        """Initialize."""
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        self.memory_map: np.ndarray | None = None
        self.policy_hidden_state: torch.Tensor | None = None

    def get_name(self) -> str:
        return "PPO"

    def start(self, state_json: str):
        # Initialize memory map.
        self.memory_map = np.zeros(params.BOARD_SIZE * params.BOARD_SIZE, dtype=np.int32)

        # Initialize hidden state.
        gru_hidden_dim = self.model.policy_gru.hidden_size
        self.policy_hidden_state = torch.zeros(1, 1, gru_hidden_dim, device=self.device)

    def move(self, state_json: str) -> int:
        # Get safe moves and features.
        safe_moves, policy_features = process_state(self.memory_map, state_json, features_flag=True)

        # Fallback default move.
        if not np.any(safe_moves):
            safe_moves[UP] = True

        # Convert features to tensor.
        policy_features_tensor = torch.tensor(policy_features, dtype=torch.float32, device=self.device)
        policy_features_tensor = policy_features_tensor.unsqueeze(0)

        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                logits, next_policy_hidden_state, _, _ = self.model.forward_inference(policy_features_tensor, self.policy_hidden_state)

                # Action Masking.
                valid_mask = torch.from_numpy(safe_moves).to(device=self.device, non_blocking=True)
                logits.masked_fill_(~valid_mask, -6e4)

                # Sample action.
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()

        self.policy_hidden_state = next_policy_hidden_state.detach()

        return action.item()

    def end(self, state_json: str):
        pass

    def step(
        self,
        policy_features_tensor: torch.Tensor,
        policy_hidden_state: torch.Tensor,
        valid_mask: torch.Tensor,
        value_features_tensor: torch.Tensor | None = None,
        value_hidden_state: torch.Tensor | None = None,
        is_learner: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Step function."""
        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                if is_learner:
                    logits, next_policy_hidden_state, value, next_value_hidden_state = self.model.forward_inference(
                        policy_features_tensor,
                        policy_hidden_state,
                        value_features=value_features_tensor,
                        value_hidden_state=value_hidden_state,
                    )

                else:
                    logits, next_policy_hidden_state, value, next_value_hidden_state = self.model.forward_inference(
                        policy_features_tensor,
                        policy_hidden_state,
                    )

                # Action Masking.
                logits.masked_fill_(~valid_mask, -6e4)

                # Sample action.
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()

            if not is_learner:
                return action, None, next_policy_hidden_state.detach(), None, None

            log_prob = dist.log_prob(action)

        return action, log_prob, next_policy_hidden_state.detach(), value.squeeze(-1), next_value_hidden_state.detach()
