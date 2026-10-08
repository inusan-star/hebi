import math

import torch

from hisss import UP

import hebi.agents.fixed_pool_ppo.params as params
from hebi.agents.fixed_pool_ppo.target import TargetMaskCalculator
from hebi.agents.ppo.model import CNNGRUNet


def load_historical_models(
    model_kwargs: dict,
    device: torch.device,
) -> list[CNNGRUNet]:
    """Loads frozen historical models."""
    # Validate checkpoint paths.
    if len(params.HISTORICAL_MODEL_PATHS) < 3:
        raise ValueError(f"Expected at least 3 historical checkpoints, found {len(params.HISTORICAL_MODEL_PATHS)}")

    for checkpoint_path in params.HISTORICAL_MODEL_PATHS:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print("Historical checkpoints:")

    for checkpoint_path in params.HISTORICAL_MODEL_PATHS:
        print(f"  {checkpoint_path.name}")

    # Load frozen models.
    models = []

    for checkpoint_path in params.HISTORICAL_MODEL_PATHS:
        model = CNNGRUNet(**model_kwargs)
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model = model.to(memory_format=torch.channels_last)
        model.eval()
        model.requires_grad_(False)
        models.append(model)

    return models


class FixedOpponentPool:
    """Fixed opponent pool."""

    def __init__(
        self,
        model_kwargs: dict,
        device: torch.device,
        num_envs: int,
    ) -> None:
        """Initialize."""
        self.device = device
        self.num_envs = num_envs

        # Initialize models and target calculation.
        self.models = load_historical_models(model_kwargs, device)
        self.target_mask_calculator = TargetMaskCalculator(device)

        # Initialize opponent settings.
        self.opponent_checkpoint_indices = torch.full((num_envs, 3), -1, dtype=torch.long, device=device)
        self.opponent_modes = torch.full((num_envs, 3), params.MODE_RANDOM, dtype=torch.long, device=device)
        self.opponent_epsilon_indices = torch.full((num_envs, 3), -1, dtype=torch.long, device=device)
        self.opponent_target_types = torch.full((num_envs, 3), -1, dtype=torch.long, device=device)

        # Cache sampling constants.
        self.mode_probabilities = torch.tensor(params.MODE_PROBABILITIES, dtype=torch.float32, device=device)
        self.noisy_epsilons = torch.tensor(params.NOISY_EPSILONS, dtype=torch.float32, device=device)
        self.log_target_bias_weight = math.log(params.TARGET_BIAS_WEIGHT)

    def sample_all(self):
        """Samples settings for all environments."""
        env_indices = torch.arange(self.num_envs, device=self.device)
        self._sample(env_indices)

    def sample_reset(self, reset_mask: torch.Tensor):
        """Resamples settings for reset environments."""
        env_indices = torch.nonzero(reset_mask, as_tuple=False).squeeze(1)

        if env_indices.numel() > 0:
            self._sample(env_indices)

    def _sample(self, env_indices: torch.Tensor):
        """Samples settings for selected environments."""
        num_reset_envs = env_indices.numel()

        # Sample opponent modes independently.
        modes = torch.multinomial(
            self.mode_probabilities,
            num_samples=num_reset_envs * 3,
            replacement=True,
        ).reshape(num_reset_envs, 3)

        # Sample three distinct historical models.
        random_scores = torch.rand(
            num_reset_envs,
            len(params.HISTORICAL_MODEL_PATHS),
            device=self.device,
        )
        checkpoint_indices = random_scores.topk(k=3, dim=1).indices
        checkpoint_indices.masked_fill_(modes == params.MODE_RANDOM, -1)

        # Sample Noisy probabilities.
        epsilon_indices = torch.randint(
            len(params.NOISY_EPSILONS),
            (num_reset_envs, 3),
            device=self.device,
        )
        epsilon_indices.masked_fill_(modes != params.MODE_NOISY, -1)

        # Sample Target Bias types.
        target_types = torch.randint(
            len(params.TARGET_TYPES),
            (num_reset_envs, 3),
            device=self.device,
        )
        target_types.masked_fill_(modes != params.MODE_BIAS, -1)

        self.opponent_checkpoint_indices[env_indices] = checkpoint_indices
        self.opponent_modes[env_indices] = modes
        self.opponent_epsilon_indices[env_indices] = epsilon_indices
        self.opponent_target_types[env_indices] = target_types

    def _sample_valid_actions(self, valid_mask: torch.Tensor) -> torch.Tensor:
        """Samples uniformly from valid actions."""
        return torch.multinomial(
            valid_mask.float(),
            num_samples=1,
            replacement=True,
        ).squeeze(1)

    def step(
        self,
        policy_features_tensor: torch.Tensor,
        policy_hidden_states: torch.Tensor,
        valid_mask: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples opponent actions."""
        # Flatten opponent slots.
        flat_size = self.num_envs * 3
        flat_features = policy_features_tensor.flatten(0, 1)
        flat_hidden_states = policy_hidden_states.flatten(1, 2)
        flat_valid_mask = valid_mask.flatten(0, 1)
        flat_active_mask = active_mask.flatten()
        flat_checkpoint_indices = self.opponent_checkpoint_indices.flatten()
        flat_modes = self.opponent_modes.flatten()
        flat_epsilon_indices = self.opponent_epsilon_indices.flatten()
        flat_target_types = self.opponent_target_types.flatten()

        # Initialize outputs.
        actions = torch.full((flat_size,), UP, dtype=torch.long, device=self.device)
        logits = torch.zeros((flat_size, 4), dtype=torch.float32, device=self.device)
        next_hidden_states = flat_hidden_states.clone()

        historical_mask = flat_active_mask & (flat_modes != params.MODE_RANDOM)

        # Run one batch per historical model.
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                for checkpoint_index, model in enumerate(self.models):
                    selected_indices = torch.nonzero(
                        historical_mask & (flat_checkpoint_indices == checkpoint_index),
                        as_tuple=False,
                    ).squeeze(1)

                    if selected_indices.numel() == 0:
                        continue

                    model_logits, model_next_hidden, _, _ = model.forward_inference(
                        flat_features[selected_indices],
                        flat_hidden_states[:, selected_indices],
                    )
                    logits[selected_indices] = model_logits.float()
                    next_hidden_states[:, selected_indices] = model_next_hidden.detach().to(next_hidden_states.dtype)

        # Apply action mask.
        logits.masked_fill_(~flat_valid_mask, -6e4)

        # Sample Base Historical actions.
        base_indices = torch.nonzero(flat_active_mask & (flat_modes == params.MODE_BASE), as_tuple=False).squeeze(1)

        if base_indices.numel() > 0:
            actions[base_indices] = torch.distributions.Categorical(logits=logits[base_indices]).sample()

        # Sample Noisy Historical actions.
        noisy_indices = torch.nonzero(flat_active_mask & (flat_modes == params.MODE_NOISY), as_tuple=False).squeeze(1)

        if noisy_indices.numel() > 0:
            base_actions = torch.distributions.Categorical(logits=logits[noisy_indices]).sample()
            random_actions = self._sample_valid_actions(flat_valid_mask[noisy_indices])
            epsilons = self.noisy_epsilons[flat_epsilon_indices[noisy_indices]]
            use_random = (
                torch.rand(
                    noisy_indices.numel(),
                    device=self.device,
                )
                < epsilons
            )
            actions[noisy_indices] = torch.where(use_random, random_actions, base_actions)

        # Sample Target-biased Historical actions.
        bias_indices = torch.nonzero(flat_active_mask & (flat_modes == params.MODE_BIAS), as_tuple=False).squeeze(1)

        if bias_indices.numel() > 0:
            target_best_mask = self.target_mask_calculator.get_target_best_mask(
                flat_features[bias_indices],
                flat_valid_mask[bias_indices],
                flat_target_types[bias_indices],
            )
            biased_logits = logits[bias_indices] + self.log_target_bias_weight * target_best_mask
            actions[bias_indices] = torch.distributions.Categorical(logits=biased_logits).sample()

        # Sample SafeRandom actions.
        safe_random_indices = torch.nonzero(
            flat_active_mask & (flat_modes == params.MODE_RANDOM),
            as_tuple=False,
        ).squeeze(1)

        if safe_random_indices.numel() > 0:
            actions[safe_random_indices] = self._sample_valid_actions(flat_valid_mask[safe_random_indices])

        return (
            actions.reshape(self.num_envs, 3),
            next_hidden_states.reshape(1, self.num_envs, 3, params.GRU_HIDDEN_DIM),
        )
