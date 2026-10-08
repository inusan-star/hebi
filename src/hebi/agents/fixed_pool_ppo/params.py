from pathlib import Path

import hebi.agents.ppo.params as ppo_params

# ==================================================
# Paths.
# ==================================================
# Project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Learner model path.
BASE_MODEL_PATH = PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00009600.pth"

# Historical model paths.
HISTORICAL_MODEL_PATHS = (
    BASE_MODEL_PATH,
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00010800.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00011100.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00012300.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00013800.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00014100.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00015900.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00016300.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00017300.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00018400.pth",
    PROJECT_ROOT / "runs" / "ppo" / "base" / "checkpoints" / "checkpoint_00019500.pth",
)

# Training run directory.
RUNS_DIR = PROJECT_ROOT / "runs" / "fixed_pool_ppo"

# ==================================================
# Model Architecture.
# ==================================================
# Policy input channels.
POLICY_IN_CHANNELS = ppo_params.POLICY_IN_CHANNELS

# Value input channels.
VALUE_IN_CHANNELS = ppo_params.VALUE_IN_CHANNELS

# Board size.
BOARD_SIZE = ppo_params.BOARD_SIZE

# CNN base channels.
BASE_DIM = ppo_params.BASE_DIM

# Number of ResNet blocks.
NUM_BLOCKS = ppo_params.NUM_BLOCKS

# Number of GroupNorm groups.
NUM_GROUPS = ppo_params.NUM_GROUPS

# Feature reduction channels.
REDUCE_DIM = ppo_params.REDUCE_DIM

# Linear projection hidden size.
HIDDEN_DIM = ppo_params.HIDDEN_DIM

# GRU hidden size.
GRU_HIDDEN_DIM = ppo_params.GRU_HIDDEN_DIM

# Head hidden size.
HEAD_DIM = ppo_params.HEAD_DIM

# ==================================================
# Policy Features.
# ==================================================
# Self head channel.
SELF_HEAD_CHANNEL = 0

# Self tail channel.
SELF_TAIL_CHANNEL = 2

# Enemy head channels.
ENEMY_HEAD_CHANNELS = (8, 16, 24)

# Enemy tail channels.
ENEMY_TAIL_CHANNELS = (10, 18, 26)

# Food channel.
FOOD_CHANNEL = 66

# ==================================================
# Reinforcement Learning.
# ==================================================
# Number of parallel environments.
NUM_ENVS = 768

# Number of parallel workers.
NUM_WORKERS = ppo_params.NUM_WORKERS

# Steps per rollout.
NUM_STEPS = ppo_params.NUM_STEPS

# Learning rate.
LEARNING_RATE = 5e-5

# Learning rate at decay middle.
LR_DECAY_MIDDLE_VALUE = 1e-5

# Learning rate at decay end.
LR_DECAY_END_VALUE = 2e-6

# Final learning rate.
LR_FINAL_VALUE = 1e-6

# Learning rate decay start update.
LR_DECAY_START = 200

# Learning rate decay middle update.
LR_DECAY_MIDDLE = 4000

# Learning rate decay end update.
LR_DECAY_END = 6000

# Discount factor.
GAMMA = ppo_params.GAMMA

# GAE advantage decay.
GAE_LAMBDA = ppo_params.GAE_LAMBDA

# PPO clipping parameter.
CLIP_EPSILON = 0.10

# Value loss weight.
VALUE_COEF = ppo_params.VALUE_COEF

# Entropy loss weight.
ENTROPY_COEF = 0.005

# Max gradient norm.
MAX_GRAD_NORM = ppo_params.MAX_GRAD_NORM

# Number of PPO epochs.
NUM_EPOCHS = ppo_params.NUM_EPOCHS

# PPO mini-batch size.
MINI_BATCH_SIZE = ppo_params.MINI_BATCH_SIZE

# PBRS scale.
PBRS_SCALE = ppo_params.PBRS_SCALE

# PBRS discount factor.
PBRS_GAMMA = ppo_params.PBRS_GAMMA

# ==================================================
# Opponent Pool.
# ==================================================
# Base historical mode.
MODE_BASE = 0

# Noisy historical mode.
MODE_NOISY = 1

# Target-biased historical mode.
MODE_BIAS = 2

# Random mode.
MODE_RANDOM = 3

# Noisy action probabilities.
NOISY_EPSILONS = (0.2, 0.5, 0.8)

# Target types.
TARGET_TYPES = (
    "food",
    "food_away",
    "enemy_head",
    "enemy_head_away",
    "enemy_tail",
    "own_tail",
)

# Target direction probability weight.
TARGET_BIAS_WEIGHT = 4.0

# Opponent mode probabilities.
MODE_PROBABILITIES = (0.40, 0.20, 0.35, 0.05)

# Frequency to save for evaluation.
EVAL_SAVE_INTERVAL = 10
