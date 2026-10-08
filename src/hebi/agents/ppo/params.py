# ==================================================
# Model Architecture.
# ==================================================
# Policy input channels.
POLICY_IN_CHANNELS = 69

# Value input channels.
VALUE_IN_CHANNELS = 85

# Board size.
BOARD_SIZE = 15

# CNN base channels.
BASE_DIM = 64

# Number of ResNet blocks.
NUM_BLOCKS = 4

# Number of GroupNorm groups.
NUM_GROUPS = 8

# Feature reduction channels.
REDUCE_DIM = 32

# Linear projection hidden size.
HIDDEN_DIM = 128

# GRU hidden size.
GRU_HIDDEN_DIM = 256

# Head hidden size.
HEAD_DIM = 64

# ==================================================
# Reinforcement Learning.
# ==================================================
# Number of parallel environments.
NUM_ENVS = 512

# Number of parallel workers.
NUM_WORKERS = 32

# Steps per rollout.
NUM_STEPS = 256

# Learning rate.
LEARNING_RATE = 3e-4

# Discount factor.
GAMMA = 0.999

# GAE advantage decay.
GAE_LAMBDA = 0.95

# PPO clipping parameter.
CLIP_EPSILON = 0.20

# Value loss weight.
VALUE_COEF = 0.5

# Entropy loss weight.
ENTROPY_COEF = 0.02

# Max gradient norm.
MAX_GRAD_NORM = 0.5

# Number of PPO epochs.
NUM_EPOCHS = 2

# PPO mini-batch size.
MINI_BATCH_SIZE = 128

# PBRS scale.
PBRS_SCALE = 0.2

# PBRS discount factor.
PBRS_GAMMA = 0.999

# ==================================================
# Population Strategy.
# ==================================================
# Size of recent agent pool.
RECENT_POOL_SIZE = 100

# Size of archive agent pool.
ARCHIVE_POOL_SIZE = 500

# Ratio of latest agent environments.
ZONE_LATEST_RATIO = 0.10

# Ratio of recent agent environments.
ZONE_RECENT_RATIO = 0.60

# Ratio of archive agent environments.
ZONE_ARCHIVE_RATIO = 0.30

# Frequency to save to archive.
ARCHIVE_SAVE_INTERVAL = 10

# Frequency to save for evaluation.
EVAL_SAVE_INTERVAL = 100
