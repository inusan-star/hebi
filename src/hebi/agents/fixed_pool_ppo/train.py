import argparse
from datetime import datetime
import multiprocessing
import os
from pathlib import Path
import random
import threading

import numpy as np
import torch

import hebi.agents.fixed_pool_ppo.params as params
from hebi.agents.fixed_pool_ppo.pool import FixedOpponentPool
from hebi.agents.ppo.agent import PPOAgent
from hebi.agents.ppo.buffer import TrajectoryBuffer
from hebi.agents.ppo.model import CNNGRUNet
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

    run_dir = params.RUNS_DIR / args.name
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
        track_match_stats=True,
    )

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

    source_checkpoint_path = params.BASE_MODEL_PATH

    if not source_checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {source_checkpoint_path}")

    learner_model = CNNGRUNet(**model_kwargs)
    state_dict = torch.load(source_checkpoint_path, map_location="cpu")
    learner_model.load_state_dict(state_dict, strict=True)
    learner_model = learner_model.to(device)
    learner_model = learner_model.to(memory_format=torch.channels_last)
    learner_model = torch.compile(learner_model)

    learner_agent = PPOAgent(model=learner_model, device=device)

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
    # Initialize Fixed Opponent Pool and Global States.
    # ==================================================
    opponent_pool = FixedOpponentPool(
        model_kwargs=model_kwargs,
        device=device,
        num_envs=params.NUM_ENVS,
    )

    global_policy_hidden_states = torch.zeros(1, params.NUM_ENVS, 4, params.GRU_HIDDEN_DIM, device=device)
    global_value_hidden_states = torch.zeros(1, params.NUM_ENVS, params.GRU_HIDDEN_DIM, device=device)

    # ==================================================
    # Main Training Loop.
    # ==================================================
    policy_features, value_features, valid_mask, active_mask, _, _ = env.reset()
    opponent_pool.sample_all()

    update_step = 0
    start_time = datetime.now()

    while True:
        update_step += 1
        completed_games = 0
        total_score = 0.0
        rank_counts = np.zeros(4, dtype=np.int64)

        if update_step < params.LR_DECAY_START:
            learning_rate = params.LEARNING_RATE

        elif update_step < params.LR_DECAY_MIDDLE:
            learning_rate = params.LEARNING_RATE + (params.LR_DECAY_MIDDLE_VALUE - params.LEARNING_RATE) * (update_step - params.LR_DECAY_START) / (
                params.LR_DECAY_MIDDLE - params.LR_DECAY_START
            )

        elif update_step < params.LR_DECAY_END:
            learning_rate = params.LR_DECAY_MIDDLE_VALUE + (params.LR_DECAY_END_VALUE - params.LR_DECAY_MIDDLE_VALUE) * (
                update_step - params.LR_DECAY_MIDDLE
            ) / (params.LR_DECAY_END - params.LR_DECAY_MIDDLE)

        else:
            learning_rate = params.LR_FINAL_VALUE

        for parameter_group in trainer.optimizer.param_groups:
            parameter_group["lr"] = learning_rate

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
            # Fixed Opponent Pool Step.
            # --------------------------------------------------
            opponent_actions, next_opponent_hidden_states = opponent_pool.step(
                policy_features_tensor=policy_features_batch[:, 1:],
                policy_hidden_states=global_policy_hidden_states[:, :, 1:],
                valid_mask=valid_mask_batch[:, 1:],
                active_mask=active_mask_batch[:, 1:],
            )

            action_batch[:, 1:] = opponent_actions
            global_policy_hidden_states[:, :, 1:] = next_opponent_hidden_states

            cpu_action_batch = action_batch.cpu().numpy()
            actions_list = [{player: int(cpu_action_batch[env_idx, player]) for player in range(4)} for env_idx in range(params.NUM_ENVS)]
            env.step_async(actions_list)

            next_policy_features, next_value_features, next_valid_mask, next_active_mask, next_reward, next_done = env.step_wait()

            completed_games += env.completed_games
            total_score += env.total_score
            rank_counts += env.rank_counts

            reward_batch = torch.from_numpy(next_reward).to(device, non_blocking=True)
            done_batch = torch.from_numpy(next_done).to(device, non_blocking=True)
            new_game_mask = done_batch.all(dim=1)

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

            opponent_pool.sample_reset(new_game_mask)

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
        average_score = total_score / completed_games if completed_games > 0 else 0.0
        rank_rates = rank_counts / completed_games * 100.0 if completed_games > 0 else np.zeros(4)

        log_line = (
            f"Runtime: {str(elapsed).split('.', maxsplit=1)[0]:>12} | "
            f"Update: {update_step:>4} | "
            f"Total Steps: {total_steps:>13,} | "
            f"Policy: {losses['policy_loss']:>9.6f} | "
            f"Value: {losses['value_loss']:>9.6f} | "
            f"Entropy: {losses['entropy_loss']:>9.6f} | "
            f"LR: {learning_rate:.2e} | "
            f"Games: {completed_games:>4} | "
            f"Score: {average_score:.3f} | "
            f"1st: {rank_rates[0]:>5.1f}% "
            f"2nd: {rank_rates[1]:>5.1f}% "
            f"3rd: {rank_rates[2]:>5.1f}% "
            f"4th: {rank_rates[3]:>5.1f}%"
        )

        print(log_line)

        save_log_async(log_line, log_path)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
