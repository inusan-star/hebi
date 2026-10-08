import argparse
import itertools
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from hebi.agents.ppo.agent import PPOAgent
from hebi.agents.ppo.model import CNNGRUNet
import hebi.agents.ppo.params as params
from hebi.agents.random.agent import RandomAgent
from hebi.env import BattlesnakeBlackoutEnv

torch.set_float32_matmul_precision("high")

# ==================================================
# Visualization.
# ==================================================


def generate_plots(csv_path: Path, plot_path: Path):
    """Generates visualization graphs."""
    if not csv_path.exists():
        print(f"Data file not found: {csv_path}")
        return

    # ==================================================
    # Load Evaluation Data.
    # ==================================================
    agent_names = []
    avg_scores = []
    first_rates = []
    second_rates = []
    other_rates = []

    with open(csv_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip() or line.startswith("agent_name"):
                continue

            parts = line.strip().split(",")
            agent_names.append(parts[0])
            avg_scores.append(float(parts[1]))
            first_rates.append(float(parts[2]))
            second_rates.append(float(parts[3]))
            other_rates.append(float(parts[4]))

    # ==================================================
    # Chronological Sorting Logic.
    # ==================================================
    indices = list(range(len(agent_names)))

    def sort_key(index):
        name_str = agent_names[index]
        return -1 if name_str == "random" else int(name_str)

    indices.sort(key=sort_key)

    sorted_names = [agent_names[index] for index in indices]
    sorted_avg_scores = [avg_scores[index] for index in indices]
    sorted_first_rates = [first_rates[index] for index in indices]
    sorted_second_rates = [second_rates[index] for index in indices]
    sorted_other_rates = [other_rates[index] for index in indices]

    # ==================================================
    # Plotting Layout Configuration.
    # ==================================================
    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    x_indices = np.arange(len(sorted_names))

    # ==================================================
    # Top Plot: Average Score.
    # ==================================================
    ax1.plot(x_indices, sorted_avg_scores, marker="o", linewidth=2.5, color="#1f77b4", label="Average Score", zorder=3)

    max_index = int(np.argmax(sorted_avg_scores))
    ax1.scatter(
        max_index,
        sorted_avg_scores[max_index],
        color="#d62728",
        s=100,
        edgecolors="none",
        label=f"Peak: {sorted_avg_scores[max_index]:.4f}",
        zorder=4,
    )

    ax1.set_ylabel("Average Score", fontsize=12, fontweight="bold")
    ax1.set_ylim(0.0, 2.0)
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.6)

    # ==================================================
    # Bottom Plot: Rank Probability Rates.
    # ==================================================
    bar_width = 0.65

    ax2.bar(
        x_indices,
        sorted_first_rates,
        width=bar_width,
        bottom=np.array(sorted_other_rates) + np.array(sorted_second_rates),
        color="#2ca02c",
        alpha=0.85,
        label="1st Rate",
    )
    ax2.bar(x_indices, sorted_second_rates, width=bar_width, bottom=sorted_other_rates, color="#ff7f0e", alpha=0.85, label="2nd Rate")
    ax2.bar(x_indices, sorted_other_rates, width=bar_width, color="#7f7f7f", alpha=0.5, label="3rd/4th Rate")

    ax2.set_xlabel("Agent / Training Updates", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Probability Distribution", fontsize=12, fontweight="bold")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels(sorted_names, rotation=45)
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    # ==================================================
    # Save Output.
    # ==================================================
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches="tight")


# =================================================
# Evaluation.
# =================================================


def main():
    """Main evaluation loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=16)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()

    if args.wait and (args.start is None or args.end is None):
        parser.error("--wait requires both --start and --end")

    # ==================================================
    # Initialize System Settings.
    # ==================================================
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(args.device)

    save_dir = Path(__file__).resolve().parents[4] / "runs" / "ppo" / args.name

    if not save_dir.exists():
        print(f"Directory not found: {save_dir}")
        return

    checkpoint_dir = save_dir / "checkpoints"

    if args.wait:
        expected_update_steps = range(args.start, args.end + 1, args.interval)

        print(f"Waiting for checkpoints: " f"{', '.join(map(str, expected_update_steps))}")

        while True:
            missing_update_steps = [
                update_step for update_step in expected_update_steps if not (checkpoint_dir / f"checkpoint_{update_step:08d}.pth").exists()
            ]

            if not missing_update_steps:
                print("All requested checkpoints are available. Starting evaluation.")
                break

            time.sleep(60)

    checkpoint_paths = sorted(checkpoint_dir.glob("*.pth"))
    filtered_checkpoint_paths = []

    for path in checkpoint_paths:
        update_step = int(path.stem.replace("checkpoint_", ""))

        if args.start is not None and update_step < args.start:
            continue

        if args.end is not None and update_step > args.end:
            continue

        if args.start is not None:
            if (update_step - args.start) % args.interval != 0:
                continue

        elif update_step % args.interval != 0:
            continue

        filtered_checkpoint_paths.append(path)

    checkpoint_paths = filtered_checkpoint_paths

    if not checkpoint_paths:
        print(f"No checkpoints found in {checkpoint_dir}")
        return

    selected_update_steps = [int(path.stem.replace("checkpoint_", "")) for path in checkpoint_paths]
    start_update_step = args.start if args.start is not None else min(selected_update_steps)
    end_update_step = args.end if args.end is not None else max(selected_update_steps)

    evaluation_dir = save_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    result_filename = f"results_{start_update_step}-{end_update_step}-{args.interval}-{args.repeat}"
    csv_path = evaluation_dir / f"{result_filename}.csv"
    plot_path = evaluation_dir / f"{result_filename}.png"

    # ==================================================
    # Initialize Models and Agents Pool.
    # ==================================================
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

    agents_pool = []
    agent_names = []

    agents_pool.append(RandomAgent())
    agent_names.append("random")

    for path in checkpoint_paths:
        model = CNNGRUNet(**model_kwargs).to(device)
        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        agent = PPOAgent(model=model, device=device)
        agents_pool.append(agent)
        agent_names.append(f"{int(path.stem.replace('checkpoint_', ''))}")

    num_agents = len(agents_pool)
    print(f"Total pool size: {num_agents}")

    # ==================================================
    # Initialize Evaluation Metrics.
    # ==================================================
    total_scores = np.zeros(num_agents)
    match_counts = np.zeros(num_agents)
    first_counts = np.zeros(num_agents, dtype=np.int32)
    second_counts = np.zeros(num_agents, dtype=np.int32)
    other_counts = np.zeros(num_agents, dtype=np.int32)

    combinations = list(itertools.combinations(range(num_agents), 4))
    total_combinations = len(combinations)
    total_matches = total_combinations * args.repeat

    print(f"Total combinations: {total_combinations} | Repetitions: {args.repeat} | Total Matches: {total_matches}")

    # ==================================================
    # Main Evaluation Loop.
    # ==================================================
    env = BattlesnakeBlackoutEnv()

    with tqdm(total=total_matches, desc="Evaluating") as progress_bar:
        for combo in combinations:
            for _ in range(args.repeat):
                current_agents = [agents_pool[agent_index] for agent_index in combo]

                obs = env.reset()

                for player_index in range(4):
                    current_agents[player_index].start(obs[player_index])

                done = False

                while not done:
                    actions = {}

                    for player_index in range(4):
                        if player_index in obs:
                            actions[player_index] = current_agents[player_index].move(obs[player_index])

                    obs, _, done = env.step(actions)

                for player_index in range(4):
                    current_agents[player_index].end(obs[player_index])

                elimination_events = env.env.get_state().elimination_events or {}
                player_turns = [
                    (float("inf") if player_index not in elimination_events else elimination_events[player_index].turn, player_index)
                    for player_index in range(4)
                ]
                sorted_players = sorted(player_turns, key=lambda x: x[0], reverse=True)

                rank_scores = np.zeros(4)
                current_rank_index = 0

                for rank_index in range(4):
                    if rank_index > 0 and sorted_players[rank_index][0] == sorted_players[rank_index - 1][0]:
                        pass

                    else:
                        current_rank_index = rank_index

                    sorted_player_index = sorted_players[rank_index][1]

                    if current_rank_index == 0:
                        rank_scores[sorted_player_index] = 2.0

                    elif current_rank_index == 1:
                        rank_scores[sorted_player_index] = 1.0

                    else:
                        rank_scores[sorted_player_index] = 0.0

                for player_index in range(4):
                    agent_index = combo[player_index]
                    score = rank_scores[player_index]

                    total_scores[agent_index] += score

                    if score == 2.0:
                        first_counts[agent_index] += 1

                    elif score == 1.0:
                        second_counts[agent_index] += 1

                    else:
                        other_counts[agent_index] += 1

                for agent_index in combo:
                    match_counts[agent_index] += 1

                progress_bar.update(1)

    # ==================================================
    # Save Evaluation Metrics.
    # ==================================================
    results_summary = []

    for i in range(num_agents):
        avg_score = total_scores[i] / match_counts[i] if match_counts[i] > 0 else 0.0
        first_rate = first_counts[i] / match_counts[i] if match_counts[i] > 0 else 0.0
        second_rate = second_counts[i] / match_counts[i] if match_counts[i] > 0 else 0.0
        other_rate = other_counts[i] / match_counts[i] if match_counts[i] > 0 else 0.0

        results_summary.append((agent_names[i], avg_score, first_rate, second_rate, other_rate))

    results_summary.sort(key=lambda x: x[1], reverse=True)

    with open(csv_path, "w", encoding="utf-8") as file:
        file.write("agent_name,avg_score,first_rate,second_rate,other_rate\n")

        for name, avg_score, first_rate, second_rate, other_rate in results_summary:
            file.write(f"{name},{avg_score:.4f},{first_rate:.4f},{second_rate:.4f},{other_rate:.4f}\n")

    generate_plots(csv_path, plot_path)

    print("Evaluation completed")


if __name__ == "__main__":
    main()
