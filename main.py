# ==================================================
# [Production Run Command]
# python main.py --agent {agent_name}
# ==================================================

import argparse
from pathlib import Path
import sys

import torch

from hebi.server import start_server
from hebi.agents.random.agent import RandomAgent
from hebi.agents.ppo.agent import PPOAgent
from hebi.agents.ppo.model import CNNGRUNet
import hebi.agents.ppo.params as params


def main():
    """Main entry point for running the Battlesnake agent server."""
    fixed_port = 80

    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", type=str, required=True)
    args = parser.parse_args()
    agent_name = args.agent.lower()

    device = torch.device("cpu")

    model_dir = Path(__file__).resolve().parent / "models" / agent_name

    if agent_name == "random":
        agent_instance = RandomAgent()

    elif agent_name == "ppo":
        model_path = list(model_dir.glob("*.pth"))[0]

        model_kwargs = {
            "policy_in_channels": params.POLICY_IN_CHANNELS,
            "value_in_channels": params.VALUE_IN_CHANNELS,
            "board_size": params.BOARD_SIZE,
            "mini_batch_size": params.MINI_BATCH_SIZE,
            "num_steps": params.NUM_STEPS,
            "base_dim": params.BASE_DIM,
            "num_res_blocks": params.NUM_BLOCKS,
            "num_groups": params.NUM_GROUPS,
            "reduce_dim": params.REDUCE_DIM,
            "hidden_dim": params.HIDDEN_DIM,
            "gru_hidden_dim": params.GRU_HIDDEN_DIM,
            "head_dim": params.HEAD_DIM,
        }

        model = CNNGRUNet(**model_kwargs).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        agent_instance = PPOAgent(model=model, device=device)

    else:
        print(f"Error: Unknown agent name '{args.agent}'", file=sys.stderr)
        sys.exit(1)

    start_server(agent_instance, port=fixed_port)


if __name__ == "__main__":
    main()
