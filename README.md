# 🐍 HEBI

Winner of the Battlesnake Blackout Competition @ IEEE CoG 2026.

![Arena](arena.gif)

## Environment Setup

### 1. Clone Repositories

```bash
git clone -b hebi git@github.com:inusan-star/hisss.git
git clone git@github.com:inusan-star/hebi.git
cd hebi
```

### 2. Setup Environment

```bash
conda env create -f environment.yml
conda activate hebi
```

### 3. Install Packages

```bash
pip install -e ../hisss
pip install -e .
```

## Training

Both scripts run until stopped with `Ctrl+C` and accept `--device` (default: `cuda:0`).

### 1. Self-Play PPO

```bash
python src/hebi/agents/ppo/train.py --name base
```

Trains a policy from scratch against a growing population of its own past checkpoints.

### 2. Fixed Pool PPO

```bash
python src/hebi/agents/fixed_pool_ppo/train.py --name finetune
```

Fine-tunes the trained policy against a fixed pool of past checkpoints and scripted opponents.

### Output

Both scripts write to `runs/<agent>/<name>/`:

| Path                | Description       |
| ------------------- | ----------------- |
| `checkpoints/`      | Model checkpoints |
| `training_logs.txt` | Training metrics  |

## Evaluation

```bash
python src/hebi/agents/ppo/evaluate.py --name base
```

Runs round-robin matches across the checkpoints of a training run and writes the results to `runs/ppo/<name>/evaluation/` as CSV and PNG.

## Serving

```bash
python main.py --agent ppo
```

Serves the selected agent over the Battlesnake HTTP API on port 80. Available agents: `ppo`, `random`.

## Notebooks

| File                  | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| `arena.ipynb`         | Runs matches between agents and replays them as animations |
| `visualization.ipynb` | Plots training metrics from a training log                 |

## Models

`models/ppo/competition.pth` is the model used in the competition.
