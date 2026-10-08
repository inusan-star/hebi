import argparse
from datetime import datetime
import multiprocessing
import os
from pathlib import Path
import random
import threading

import numpy as np
import torch

from hebi.agents.ppo.agent import PPOAgent
from hebi.agents.ppo.buffer import TrajectoryBuffer
from hebi.agents.ppo.model import CNNGRUNet
import hebi.agents.ppo.params as params
from hebi.agents.ppo.population import PopulationManager
from hebi.agents.ppo.trainer import PPOTrainer
from hebi.agents.ppo.worker import SubprocVecEnv

torch.set_float32_matmul_precision("high")


def save_checkpoint_async(state_dict: dict, filepath: Path):
    """Saves model weights."""
    cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}

    def _save():
        torch.save(cpu_state_dict, filepath)

    threading.Thread(target=_save, daemon=True).start()


def save_log_async(log_line: str, filepath: Path):
    """Saves log line."""

    def _save():
        with open(filepath, "a", encoding="utf-8") as file:
            file.write(log_line + "\n")

    threading.Thread(target=_save, daemon=True).start()


def main():
    """Main training loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    # ==================================================
    # Initialize System Settings.
    # ==================================================
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(args.device)

    run_dir = Path(__file__).resolve().parents[4] / "runs" / "ppo" / args.name
    checkpoints_dir = run_dir / "checkpoints"
    os.makedirs(checkpoints_dir, exist_ok=True)
    log_path = run_dir / "training_logs.txt"

    # ==================================================
    # Initialize Subprocess Vectorized Environments.
    # ==================================================
    env = SubprocVecEnv(
        params.NUM_ENVS,
        params.NUM_WORKERS,
        params.POLICY_IN_CHANNELS,
        params.VALUE_IN_CHANNELS,
        params.BOARD_SIZE,
        params.PBRS_SCALE,
        params.PBRS_GAMMA,
    )

    zone_latest_count = int(params.NUM_ENVS * params.ZONE_LATEST_RATIO)
    zone_recent_count = int(params.NUM_ENVS * params.ZONE_RECENT_RATIO)
    zone_archive_count = params.NUM_ENVS - zone_latest_count - zone_recent_count

    # ==================================================
    # Initialize Models, Agents, Trainer, and Buffer.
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

    learner_model = CNNGRUNet(**model_kwargs).to(device)
    learner_model = learner_model.to(memory_format=torch.channels_last)
    learner_model = torch.compile(learner_model)

    recent_model = CNNGRUNet(**model_kwargs).to(device)
    recent_model = recent_model.to(memory_format=torch.channels_last)

    archive_model = CNNGRUNet(**model_kwargs).to(device)
    archive_model = archive_model.to(memory_format=torch.channels_last)

    learner_agent = PPOAgent(model=learner_model, device=device)
    recent_agent = PPOAgent(model=recent_model, device=device)
    archive_agent = PPOAgent(model=archive_model, device=device)

    trainer = PPOTrainer(
        model=learner_model,
        device=device,
        num_steps=params.NUM_STEPS,
        num_envs=params.NUM_ENVS,
        learning_rate=params.LEARNING_RATE,
        gamma=params.GAMMA,
        gae_lambda=params.GAE_LAMBDA,
        clip_epsilon=params.CLIP_EPSILON,
        value_coef=params.VALUE_COEF,
        entropy_coef=params.ENTROPY_COEF,
        max_grad_norm=params.MAX_GRAD_NORM,
        num_epochs=params.NUM_EPOCHS,
        mini_batch_size=params.MINI_BATCH_SIZE,
    )

    buffer = TrajectoryBuffer(
        policy_in_channels=params.POLICY_IN_CHANNELS,
        value_in_channels=params.VALUE_IN_CHANNELS,
        board_size=params.BOARD_SIZE,
        num_steps=params.NUM_STEPS,
        num_envs=params.NUM_ENVS,
        gru_hidden_dim=params.GRU_HIDDEN_DIM,
        device=device,
    )

    # ==================================================
    # Initialize Population Manager and Global States.
    # ==================================================
    population_manager = PopulationManager(
        recent_pool_size=params.RECENT_POOL_SIZE,
        archive_pool_size=params.ARCHIVE_POOL_SIZE,
    )
    population_manager.initialize_pools(learner_model._orig_mod.state_dict())

    global_policy_hidden_states = torch.zeros(1, params.NUM_ENVS, 4, params.GRU_HIDDEN_DIM, device=device)
    global_value_hidden_states = torch.zeros(1, params.NUM_ENVS, params.GRU_HIDDEN_DIM, device=device)

    # ==================================================
    # Main Training Loop.
    # ==================================================
    policy_features, value_features, valid_mask, active_mask, _, _ = env.reset()

    update_step = 0
    start_time = datetime.now()

    while True:
        update_step += 1

        recent_model.load_state_dict(population_manager.sample_recent())
        archive_model.load_state_dict(population_manager.sample_archive())

        # Reset hidden states.
        if zone_recent_count > 0:
            start_recent = zone_latest_count
            end_recent = zone_latest_count + zone_recent_count
            global_policy_hidden_states[:, start_recent:end_recent, 1:] = 0.0

        if zone_archive_count > 0:
            start_archive = zone_latest_count + zone_recent_count
            global_policy_hidden_states[:, start_archive:, 1:] = 0.0

        for _ in range(params.NUM_STEPS):
            policy_features_batch = torch.from_numpy(policy_features).to(device, non_blocking=True)
            value_features_batch = torch.from_numpy(value_features).to(device, non_blocking=True)
            valid_mask_batch = torch.from_numpy(valid_mask).to(device, non_blocking=True)
            active_mask_batch = torch.from_numpy(active_mask).to(device, non_blocking=True)

            action_batch = torch.zeros((params.NUM_ENVS, 4), dtype=torch.long, device=device)

            # --------------------------------------------------
            # Learner Agent Step.
            # --------------------------------------------------
            policy_features_learner = policy_features_batch[:, 0]
            policy_hidden_state_learner = global_policy_hidden_states[:, :, 0]
            valid_mask_learner = valid_mask_batch[:, 0]
            value_features_learner = value_features_batch[:, 0]
            value_hidden_state_learner = global_value_hidden_states

            action_learner, log_prob_learner, next_policy_hidden_state_learner, value_learner, next_value_hidden_state_learner = learner_agent.step(
                policy_features_tensor=policy_features_learner,
                policy_hidden_state=policy_hidden_state_learner,
                valid_mask=valid_mask_learner,
                value_features_tensor=value_features_learner,
                value_hidden_state=value_hidden_state_learner,
                is_learner=True,
            )

            action_batch[:, 0] = action_learner

            # --------------------------------------------------
            # Latest Agent Step.
            # --------------------------------------------------
            if zone_latest_count > 0:
                policy_features_latest = policy_features_batch[:zone_latest_count, 1:].flatten(0, 1)
                policy_hidden_state_latest = global_policy_hidden_states[:, :zone_latest_count, 1:].flatten(1, 2)
                valid_mask_latest = valid_mask_batch[:zone_latest_count, 1:].flatten(0, 1)

                action_latest, _, next_policy_hidden_state_latest, _, _ = learner_agent.step(
                    policy_features_tensor=policy_features_latest,
                    policy_hidden_state=policy_hidden_state_latest,
                    valid_mask=valid_mask_latest,
                    is_learner=False,
                )

                action_batch[:zone_latest_count, 1:] = action_latest.reshape(zone_latest_count, 3)
                global_policy_hidden_states[:, :zone_latest_count, 1:] = next_policy_hidden_state_latest.reshape(
                    1, zone_latest_count, 3, params.GRU_HIDDEN_DIM
                )

            # --------------------------------------------------
            # Recent Agent Step.
            # --------------------------------------------------
            if zone_recent_count > 0:
                start_recent, end_recent = zone_latest_count, zone_latest_count + zone_recent_count
                policy_features_recent = policy_features_batch[start_recent:end_recent, 1:].flatten(0, 1)
                policy_hidden_state_recent = global_policy_hidden_states[:, start_recent:end_recent, 1:].flatten(1, 2)
                valid_mask_recent = valid_mask_batch[start_recent:end_recent, 1:].flatten(0, 1)

                action_recent, _, next_policy_hidden_state_recent, _, _ = recent_agent.step(
                    policy_features_tensor=policy_features_recent,
                    policy_hidden_state=policy_hidden_state_recent,
                    valid_mask=valid_mask_recent,
                    is_learner=False,
                )

                action_batch[start_recent:end_recent, 1:] = action_recent.reshape(zone_recent_count, 3)
                global_policy_hidden_states[:, start_recent:end_recent, 1:] = next_policy_hidden_state_recent.reshape(
                    1, zone_recent_count, 3, params.GRU_HIDDEN_DIM
                )

            # --------------------------------------------------
            # Archive Agent Step.
            # --------------------------------------------------
            if zone_archive_count > 0:
                start_archive = zone_latest_count + zone_recent_count
                policy_features_archive = policy_features_batch[start_archive:, 1:].flatten(0, 1)
                policy_hidden_state_archive = global_policy_hidden_states[:, start_archive:, 1:].flatten(1, 2)
                valid_mask_archive = valid_mask_batch[start_archive:, 1:].flatten(0, 1)

                action_archive, _, next_policy_hidden_state_archive, _, _ = archive_agent.step(
                    policy_features_tensor=policy_features_archive,
                    policy_hidden_state=policy_hidden_state_archive,
                    valid_mask=valid_mask_archive,
                    is_learner=False,
                )

                action_batch[start_archive:, 1:] = action_archive.reshape(zone_archive_count, 3)
                global_policy_hidden_states[:, start_archive:, 1:] = next_policy_hidden_state_archive.reshape(
                    1, zone_archive_count, 3, params.GRU_HIDDEN_DIM
                )

            cup_action_batch = action_batch.cpu().numpy()
            actions_list = [{player: int(cup_action_batch[env_idx, player]) for player in range(4)} for env_idx in range(params.NUM_ENVS)]
            env.step_async(actions_list)

            next_policy_features, next_value_features, next_valid_mask, next_active_mask, next_reward, next_done = env.step_wait()

            reward_batch = torch.from_numpy(next_reward).to(device, non_blocking=True)
            done_batch = torch.from_numpy(next_done).to(device, non_blocking=True)

            # --------------------------------------------------
            # Buffer Injection.
            # --------------------------------------------------
            buffer.add_batch(
                policy_features_list=policy_features_batch[:, 0],
                policy_hidden_state_list=global_policy_hidden_states[0, :, 0],
                value_features_list=value_features_batch[:, 0],
                value_hidden_state_list=global_value_hidden_states[0],
                action_list=action_batch[:, 0],
                reward_list=reward_batch[:, 0],
                log_prob_list=log_prob_learner,
                value_list=value_learner,
                valid_mask_list=valid_mask_batch[:, 0],
                active_mask_list=active_mask_batch[:, 0],
                done_list=done_batch[:, 0],
            )

            global_policy_hidden_states[:, :, 0] = next_policy_hidden_state_learner
            global_value_hidden_states = next_value_hidden_state_learner

            for player_index in range(4):
                player_dones = done_batch[:, player_index]

                if player_dones.any():
                    global_policy_hidden_states[:, player_dones, player_index, :] = 0.0

                    if player_index == 0:
                        global_value_hidden_states[:, player_dones, :] = 0.0

            policy_features = next_policy_features
            value_features = next_value_features
            valid_mask = next_valid_mask
            active_mask = next_active_mask

        # ==================================================
        # Compute Next Value for Bootstrap.
        # ==================================================
        with torch.no_grad():
            with torch.amp.autocast("cuda"):
                policy_features_last = torch.from_numpy(policy_features[:, 0]).to(device, non_blocking=True)
                policy_hidden_state_last = global_policy_hidden_states[:, :, 0]
                value_features_last = torch.from_numpy(value_features[:, 0]).to(device, non_blocking=True)
                value_hidden_state_last = global_value_hidden_states

                _, _, last_value, _ = learner_model.forward_inference(
                    policy_features_last,
                    policy_hidden_state_last,
                    value_features=value_features_last,
                    value_hidden_state=value_hidden_state_last,
                )

        # ==================================================
        # PPO Update.
        # ==================================================
        learner_model.train()
        losses = trainer.update(buffer, last_value=last_value.squeeze(-1))
        learner_model.eval()

        buffer.clear()

        # ==================================================
        # Population Update.
        # ==================================================
        population_manager.update_recent(learner_model._orig_mod.state_dict())

        if update_step % params.ARCHIVE_SAVE_INTERVAL == 0:
            population_manager.update_archive(learner_model._orig_mod.state_dict())

        # ==================================================
        # Background Evaluation Checkpoints.
        # ==================================================
        if update_step % params.EVAL_SAVE_INTERVAL == 0:
            checkpoint_path = checkpoints_dir / f"checkpoint_{update_step:08d}.pth"
            save_checkpoint_async(learner_model._orig_mod.state_dict(), checkpoint_path)

        # ==================================================
        # Progress Logging.
        # ==================================================
        elapsed = datetime.now() - start_time
        total_steps = update_step * params.NUM_STEPS * params.NUM_ENVS

        log_line = (
            f"Runtime: {str(elapsed).split('.', maxsplit=1)[0]:>12} | "
            f"Update: {update_step:>4} | "
            f"Total Steps: {total_steps:>13,} | "
            f"Policy: {losses['policy_loss']:>13.10f} | "
            f"Value: {losses['value_loss']:>13.10f} | "
            f"Entropy: {losses['entropy_loss']:>13.10f}"
        )

        print(log_line)

        save_log_async(log_line, log_path)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
