import torch
import torch.nn as nn


@torch.jit.script
def _gru_forward(
    weight_ih: torch.Tensor,
    weight_hh: torch.Tensor,
    bias_ih: torch.Tensor,
    bias_hh: torch.Tensor,
    input_tensor: torch.Tensor,
    hidden_state: torch.Tensor,
    done_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GRU forward."""
    sequence_length = input_tensor.size(1)
    outputs = []
    current_hidden_state = hidden_state

    for step in range(sequence_length):
        previous_hidden_state = current_hidden_state.squeeze(0)
        input_step = input_tensor[:, step]

        gate_input = torch.addmm(bias_ih, input_step, weight_ih.t())
        gate_hidden = torch.addmm(bias_hh, previous_hidden_state, weight_hh.t())

        input_reset, input_update, input_new = gate_input.chunk(3, dim=1)
        hidden_reset, hidden_update, hidden_new = gate_hidden.chunk(3, dim=1)

        reset_gate = torch.sigmoid(input_reset + hidden_reset)
        update_gate = torch.sigmoid(input_update + hidden_update)
        new_gate = torch.tanh(input_new + reset_gate * hidden_new)

        next_hidden_state = (1.0 - update_gate) * new_gate + update_gate * previous_hidden_state
        current_hidden_state = next_hidden_state.unsqueeze(0)

        outputs.append(current_hidden_state.transpose(0, 1))

        mask = (~done_mask[:, step]).float().view(1, -1, 1)
        current_hidden_state = current_hidden_state * mask

    output_tensor = torch.cat(outputs, dim=1)

    return output_tensor, current_hidden_state


class ResidualBlock(nn.Module):
    """Residual block."""

    def __init__(
        self,
        channels: int,
        num_groups: int,
    ):
        """Initialize."""
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, channels)
        self.silu = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(num_groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        residual = x
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.silu(out)
        out = self.conv2(out)
        out = self.gn2(out)
        out += residual
        out = self.silu(out)

        return out


class CNNGRUNet(nn.Module):
    """CNN-GRU policy-value network."""

    def __init__(
        self,
        policy_in_channels: int,
        value_in_channels: int,
        board_size: int,
        mini_batch_size: int,
        num_steps: int,
        base_dim: int,
        num_res_blocks: int,
        num_groups: int,
        reduce_dim: int,
        hidden_dim: int,
        gru_hidden_dim: int,
        head_dim: int,
    ):
        """Initialize."""
        super().__init__()

        self.policy_in_channels = policy_in_channels
        self.value_in_channels = value_in_channels
        self.board_size = board_size
        self.mini_batch_size = mini_batch_size
        self.num_steps = num_steps

        # Activation function.
        self.silu = nn.SiLU(inplace=True)

        # --------------------------------------------------
        # Policy
        # --------------------------------------------------
        # Feature extraction.
        self.policy_conv = nn.Conv2d(policy_in_channels, base_dim, kernel_size=3, padding=1, bias=True)
        self.policy_res_blocks = nn.ModuleList([ResidualBlock(base_dim, num_groups) for _ in range(num_res_blocks)])

        # Projection.
        self.policy_conv_reduce = nn.Conv2d(base_dim, reduce_dim, kernel_size=1, bias=True)
        self.policy_project = nn.Linear(reduce_dim * board_size * board_size, hidden_dim, bias=True)

        # Temporal processing.
        self.policy_gru = nn.GRU(hidden_dim, gru_hidden_dim, batch_first=True)

        # Head.
        self.policy_head = nn.Sequential(
            nn.Linear(gru_hidden_dim, head_dim, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(head_dim, 4, bias=True),
        )

        # --------------------------------------------------
        # Value
        # --------------------------------------------------
        # Feature extraction.
        self.value_conv = nn.Conv2d(value_in_channels, base_dim, kernel_size=3, padding=1, bias=True)
        self.value_res_blocks = nn.ModuleList([ResidualBlock(base_dim, num_groups) for _ in range(num_res_blocks)])

        # Projection.
        self.value_conv_reduce = nn.Conv2d(base_dim, reduce_dim, kernel_size=1, bias=True)
        self.value_project = nn.Linear(reduce_dim * board_size * board_size, hidden_dim, bias=True)

        # Temporal processing.
        self.value_gru = nn.GRU(hidden_dim, gru_hidden_dim, batch_first=True)

        # Head.
        self.value_head = nn.Sequential(
            nn.Linear(gru_hidden_dim, head_dim, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(head_dim, 1, bias=True),
        )

    def forward(
        self,
        policy_features: torch.Tensor,
        policy_hidden_state: torch.Tensor,
        value_features: torch.Tensor,
        value_hidden_state: torch.Tensor,
        done_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass."""
        # --------------------------------------------------
        # Policy
        # --------------------------------------------------
        # Flatten sequence.
        out_policy = policy_features.reshape(self.mini_batch_size * self.num_steps, self.policy_in_channels, self.board_size, self.board_size)

        # Optimize memory format.
        out_policy = out_policy.contiguous(memory_format=torch.channels_last)

        # Feature extraction.
        out_policy = self.policy_conv(out_policy)
        out_policy = self.silu(out_policy)

        for block in self.policy_res_blocks:
            out_policy = block(out_policy)

        # Projection.
        out_policy = self.policy_conv_reduce(out_policy)
        out_policy = self.silu(out_policy)
        out_policy = out_policy.flatten(1)
        out_policy = self.policy_project(out_policy)
        out_policy = self.silu(out_policy)

        # Reshape.
        out_policy = out_policy.reshape(self.mini_batch_size, self.num_steps, -1)

        # Temporal processing.
        out_policy, next_policy_hidden_state = _gru_forward(
            self.policy_gru.weight_ih_l0,
            self.policy_gru.weight_hh_l0,
            self.policy_gru.bias_ih_l0,
            self.policy_gru.bias_hh_l0,
            out_policy,
            policy_hidden_state,
            done_mask,
        )

        # Flatten sequence.
        out_policy = out_policy.flatten(0, 1)

        # Head.
        logits = self.policy_head(out_policy)

        # --------------------------------------------------
        # Value
        # --------------------------------------------------
        # Flatten sequence.
        out_value = value_features.reshape(self.mini_batch_size * self.num_steps, self.value_in_channels, self.board_size, self.board_size)

        # Optimize memory format.
        out_value = out_value.contiguous(memory_format=torch.channels_last)

        # Feature extraction.
        out_value = self.value_conv(out_value)
        out_value = self.silu(out_value)

        for block in self.value_res_blocks:
            out_value = block(out_value)

        # Projection.
        out_value = self.value_conv_reduce(out_value)
        out_value = self.silu(out_value)
        out_value = out_value.flatten(1)
        out_value = self.value_project(out_value)
        out_value = self.silu(out_value)

        # Reshape.
        out_value = out_value.reshape(self.mini_batch_size, self.num_steps, -1)

        # Temporal processing.
        out_value, next_value_hidden_state = _gru_forward(
            self.value_gru.weight_ih_l0,
            self.value_gru.weight_hh_l0,
            self.value_gru.bias_ih_l0,
            self.value_gru.bias_hh_l0,
            out_value,
            value_hidden_state,
            done_mask,
        )

        # Flatten sequence.
        out_value = out_value.flatten(0, 1)

        # Head.
        value = self.value_head(out_value)

        return logits, next_policy_hidden_state, value, next_value_hidden_state

    def forward_inference(
        self,
        policy_features: torch.Tensor,
        policy_hidden_state: torch.Tensor,
        value_features: torch.Tensor | None = None,
        value_hidden_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Forward pass for inference."""
        # --------------------------------------------------
        # Policy
        # --------------------------------------------------
        # Optimize memory format.
        out_policy = policy_features.contiguous(memory_format=torch.channels_last)

        # Feature extraction.
        out_policy = self.policy_conv(out_policy)
        out_policy = self.silu(out_policy)

        for block in self.policy_res_blocks:
            out_policy = block(out_policy)

        # Projection.
        out_policy = self.policy_conv_reduce(out_policy)
        out_policy = self.silu(out_policy)
        out_policy = out_policy.flatten(1)
        out_policy = self.policy_project(out_policy)
        out_policy = self.silu(out_policy)

        # Reshape.
        out_policy = out_policy.unsqueeze(1)

        # Temporal processing.
        out_policy, next_policy_hidden_state = self.policy_gru(out_policy, policy_hidden_state)

        # Flatten sequence.
        out_policy = out_policy.squeeze(1)

        # Head.
        logits = self.policy_head(out_policy)

        # --------------------------------------------------
        # Value
        # --------------------------------------------------
        if value_features is not None and value_hidden_state is not None:
            # Optimize memory format.
            out_value = value_features.contiguous(memory_format=torch.channels_last)

            # Feature extraction.
            out_value = self.value_conv(out_value)
            out_value = self.silu(out_value)

            for block in self.value_res_blocks:
                out_value = block(out_value)

            # Projection.
            out_value = self.value_conv_reduce(out_value)
            out_value = self.silu(out_value)
            out_value = out_value.flatten(1)
            out_value = self.value_project(out_value)
            out_value = self.silu(out_value)

            # Reshape.
            out_value = out_value.unsqueeze(1)

            # Temporal processing.
            out_value, next_value_hidden_state = self.value_gru(out_value, value_hidden_state)

            # Flatten sequence.
            out_value = out_value.squeeze(1)

            # Head.
            value = self.value_head(out_value)

        else:
            value = None
            next_value_hidden_state = None

        return logits, next_policy_hidden_state, value, next_value_hidden_state
