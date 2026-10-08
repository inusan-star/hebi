import ctypes
import multiprocessing
import multiprocessing.connection
import numpy as np

from hisss import UP, process_state

from hebi.env import BattlesnakeBlackoutEnv


def chunked_env_worker(
    remote: multiprocessing.connection.Connection,
    num_envs: int,
    local_num_envs: int,
    policy_in_channels: int,
    value_in_channels: int,
    board_size: int,
    pbrs_scale: float,
    pbrs_gamma: float,
    track_match_stats: bool,
    start_idx: int,
    end_idx: int,
    policy_features_base,
    value_features_base,
    valid_mask_base,
    active_mask_base,
    reward_base,
    done_base,
):
    """Chunked environment worker."""
    envs = [BattlesnakeBlackoutEnv(pbrs_scale=pbrs_scale, pbrs_gamma=pbrs_gamma) for _ in range(local_num_envs)]

    # Map the shared memory to full numpy arrays.
    full_policy_features = np.frombuffer(policy_features_base, dtype=np.float32).reshape((num_envs, 4, policy_in_channels, board_size, board_size))
    full_value_features = np.frombuffer(value_features_base, dtype=np.float32).reshape((num_envs, 4, value_in_channels, board_size, board_size))
    full_valid_mask = np.frombuffer(valid_mask_base, dtype=bool).reshape((num_envs, 4, 4))
    full_active_mask = np.frombuffer(active_mask_base, dtype=bool).reshape((num_envs, 4))
    full_reward = np.frombuffer(reward_base, dtype=np.float32).reshape((num_envs, 4))
    full_done = np.frombuffer(done_base, dtype=bool).reshape((num_envs, 4))

    # Create local views for this worker's chunk.
    policy_features_chunk = full_policy_features[start_idx:end_idx]
    value_features_chunk = full_value_features[start_idx:end_idx]
    valid_mask_chunk = full_valid_mask[start_idx:end_idx]
    active_mask_chunk = full_active_mask[start_idx:end_idx]
    reward_chunk = full_reward[start_idx:end_idx]
    done_chunk = full_done[start_idx:end_idx]

    # Persistent memory maps.
    memory_maps = np.zeros((local_num_envs, 4, board_size * board_size), dtype=np.int32)

    while True:
        command, data = remote.recv()

        if command == "step":
            actions_list = data
            match_stats = [0, 0.0, 0, 0, 0, 0] if track_match_stats else True

            # Clear shared memory slices.
            valid_mask_chunk.fill(False)
            reward_chunk.fill(0.0)
            done_chunk.fill(False)

            for env_index, env in enumerate(envs):
                # Get previous active states for each player.
                was_active_0 = bool(active_mask_chunk[env_index, 0])
                was_active_1 = bool(active_mask_chunk[env_index, 1])
                was_active_2 = bool(active_mask_chunk[env_index, 2])
                was_active_3 = bool(active_mask_chunk[env_index, 3])

                # Step the environment.
                obs_dict, rewards_dict, global_done = env.step(actions_list[env_index])

                # Update done flags for each player.
                if global_done:
                    if track_match_stats:
                        elimination_events = env.env.get_state().elimination_events or {}
                        elimination_turns = [
                            float("inf") if player_index not in elimination_events else elimination_events[player_index].turn
                            for player_index in range(4)
                        ]
                        rank = 1 + sum(turn > elimination_turns[0] for turn in elimination_turns[1:])

                        match_stats[0] += 1
                        match_stats[1] += 2.0 if rank == 1 else 1.0 if rank == 2 else 0.0
                        match_stats[rank + 1] += 1

                    done_chunk[env_index, 0] = True
                    done_chunk[env_index, 1] = True
                    done_chunk[env_index, 2] = True
                    done_chunk[env_index, 3] = True

                else:
                    done_chunk[env_index, 0] = bool(was_active_0 and (0 not in obs_dict))
                    done_chunk[env_index, 1] = bool(was_active_1 and (1 not in obs_dict))
                    done_chunk[env_index, 2] = bool(was_active_2 and (2 not in obs_dict))
                    done_chunk[env_index, 3] = bool(was_active_3 and (3 not in obs_dict))

                if global_done:
                    obs_dict = env.reset()

                    # Memory map reset.
                    memory_maps[env_index].fill(0)

                    for player_index in range(4):
                        # Get safe moves and features.
                        perfect_state_json = env.perfect_obs(player_index)
                        safe_moves, policy_features, value_features = process_state(
                            memory_maps[env_index, player_index],
                            obs_dict[player_index],
                            perfect_state_json=perfect_state_json,
                            features_flag=True,
                        )
                        active_mask_chunk[env_index, player_index] = True

                        # Fallback default move.
                        if not np.any(safe_moves):
                            safe_moves[UP] = True

                        policy_features_chunk[env_index, player_index] = policy_features
                        value_features_chunk[env_index, player_index] = value_features
                        valid_mask_chunk[env_index, player_index] = safe_moves
                        reward_chunk[env_index, player_index] = rewards_dict[player_index]

                else:
                    for player_index in range(4):
                        if player_index in obs_dict:
                            # Get safe moves and features.
                            perfect_state_json = env.perfect_obs(player_index)
                            safe_moves, policy_features, value_features = process_state(
                                memory_maps[env_index, player_index],
                                obs_dict[player_index],
                                perfect_state_json=perfect_state_json,
                                features_flag=True,
                            )
                            active_mask_chunk[env_index, player_index] = True

                            # Fallback default move.
                            if not np.any(safe_moves):
                                safe_moves[UP] = True

                            policy_features_chunk[env_index, player_index] = policy_features
                            value_features_chunk[env_index, player_index] = value_features
                            valid_mask_chunk[env_index, player_index] = safe_moves

                        else:
                            # Dead player placeholder.
                            active_mask_chunk[env_index, player_index] = False
                            valid_mask_chunk[env_index, player_index, UP] = True

                        reward_chunk[env_index, player_index] = rewards_dict[player_index]

            remote.send(match_stats)

        elif command == "reset":
            # Clear shared memory slices.
            valid_mask_chunk.fill(False)
            active_mask_chunk.fill(False)
            reward_chunk.fill(0.0)
            done_chunk.fill(False)

            # Memory map reset.
            memory_maps.fill(0)

            for env_index, env in enumerate(envs):
                obs_dict = env.reset()

                for player_index in range(4):
                    # Get safe moves and features.
                    perfect_state_json = env.perfect_obs(player_index)
                    safe_moves, policy_features, value_features = process_state(
                        memory_maps[env_index, player_index],
                        obs_dict[player_index],
                        perfect_state_json=perfect_state_json,
                        features_flag=True,
                    )
                    active_mask_chunk[env_index, player_index] = True

                    # Fallback default move.
                    if not np.any(safe_moves):
                        safe_moves[UP] = True

                    policy_features_chunk[env_index, player_index] = policy_features
                    value_features_chunk[env_index, player_index] = value_features
                    valid_mask_chunk[env_index, player_index] = safe_moves

            remote.send(True)

        elif command == "close":
            remote.close()
            break


class SubprocVecEnv:
    "Subprocess vectorized environment."

    def __init__(
        self,
        num_envs: int,
        num_workers: int,
        policy_in_channels: int,
        value_in_channels: int,
        board_size: int,
        pbrs_scale: float,
        pbrs_gamma: float,
        track_match_stats: bool = False,
    ):
        # Allocate Shared Memory.
        self.policy_feature_base = multiprocessing.RawArray(ctypes.c_float, num_envs * 4 * policy_in_channels * board_size * board_size)
        self.value_feature_base = multiprocessing.RawArray(ctypes.c_float, num_envs * 4 * value_in_channels * board_size * board_size)
        self.valid_mask_base = multiprocessing.RawArray(ctypes.c_bool, num_envs * 4 * 4)
        self.active_mask_base = multiprocessing.RawArray(ctypes.c_bool, num_envs * 4)
        self.reward_base = multiprocessing.RawArray(ctypes.c_float, num_envs * 4)
        self.done_base = multiprocessing.RawArray(ctypes.c_bool, num_envs * 4)

        # Map the shared memory to full numpy arrays.
        self.full_policy_features = np.frombuffer(self.policy_feature_base, dtype=np.float32).reshape(
            (num_envs, 4, policy_in_channels, board_size, board_size)
        )
        self.full_value_features = np.frombuffer(self.value_feature_base, dtype=np.float32).reshape(
            (num_envs, 4, value_in_channels, board_size, board_size)
        )
        self.full_valid_mask = np.frombuffer(self.valid_mask_base, dtype=bool).reshape((num_envs, 4, 4))
        self.full_active_mask = np.frombuffer(self.active_mask_base, dtype=bool).reshape((num_envs, 4))
        self.full_reward = np.frombuffer(self.reward_base, dtype=np.float32).reshape((num_envs, 4))
        self.full_done = np.frombuffer(self.done_base, dtype=bool).reshape((num_envs, 4))
        self.completed_games = 0
        self.total_score = 0.0
        self.rank_counts = np.zeros(4, dtype=np.int64)
        self.track_match_stats = track_match_stats

        # Process Initialization.
        self.env_chunks = []
        self.local_num_envs = num_envs // num_workers

        for _ in range(num_workers):
            self.env_chunks.append(self.local_num_envs)

        self.remotes, self.work_remotes = zip(*[multiprocessing.Pipe() for _ in range(num_workers)])

        self.processes = []
        start_idx = 0

        for _, work_remote in enumerate(self.work_remotes):
            end_idx = start_idx + self.local_num_envs

            process = multiprocessing.Process(
                target=chunked_env_worker,
                args=(
                    work_remote,
                    num_envs,
                    self.local_num_envs,
                    policy_in_channels,
                    value_in_channels,
                    board_size,
                    pbrs_scale,
                    pbrs_gamma,
                    track_match_stats,
                    start_idx,
                    end_idx,
                    self.policy_feature_base,
                    self.value_feature_base,
                    self.valid_mask_base,
                    self.active_mask_base,
                    self.reward_base,
                    self.done_base,
                ),
            )
            self.processes.append(process)
            start_idx = end_idx

        for process in self.processes:
            process.daemon = True
            process.start()

        for work_remote in self.work_remotes:
            work_remote.close()

    def step_async(self, actions_list: list[dict[int, int]]):
        """Send actions to all workers."""
        for worker_index, remote in enumerate(self.remotes):
            start_idx = worker_index * self.local_num_envs
            end_idx = start_idx + self.local_num_envs
            remote.send(("step", actions_list[start_idx:end_idx]))

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Wait for signals."""
        if self.track_match_stats:
            self.completed_games = 0
            self.total_score = 0.0
            self.rank_counts.fill(0)

            for remote in self.remotes:
                completed_games, total_score, first_count, second_count, third_count, fourth_count = remote.recv()
                self.completed_games += completed_games
                self.total_score += total_score
                self.rank_counts += (first_count, second_count, third_count, fourth_count)

        else:
            for remote in self.remotes:
                remote.recv()

        return self.full_policy_features, self.full_value_features, self.full_valid_mask, self.full_active_mask, self.full_reward, self.full_done

    def reset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reset all environments."""
        for remote in self.remotes:
            remote.send(("reset", None))

        for remote in self.remotes:
            remote.recv()

        return self.full_policy_features, self.full_value_features, self.full_valid_mask, self.full_active_mask, self.full_reward, self.full_done

    def close(self):
        """Close all workers."""
        for remote in self.remotes:
            remote.send(("close", None))

        for process in self.processes:
            process.join()
