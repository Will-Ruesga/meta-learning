# Meta-Learning with MAML & Prototypical Networks

This repository implements two popular meta-learning algorithms — **Model-Agnostic Meta-Learning (MAML)** and **Prototypical Networks (ProtoNet)** — for few-shot image classification on **Omniglot**.

## Features
- Conv4 backbone (4× Conv-BN-ReLU-MaxPool)
- ProtoNet with negative squared Euclidean distance
- MAML with configurable inner steps and optional second-order gradients
- Torchmeta dataloaders for episodic N-way, k-shot tasks
- Reproducible experiment artifacts written to `./results/`

## Installation
> Python 3.8+ is recommended. If you have a CUDA GPU, install a CUDA-enabled PyTorch build.

1) Create and activate a virtual environment (optional but recommended):
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

2) Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
No manual download is required. `torchmeta.datasets.Omniglot` will **automatically download** and prepare the dataset into `./data/` on first run.

## Quick start
Train/evaluate a model by running `main.py`. Results (loss/accuracy arrays for train/val/test) are saved under a uniquely named subfolder in `./results/`, based on the CLI args.

### Prototypical Networks (5-way, 1-shot)
```bash
python main.py   --algorithm pnet   --num_ways 5   --num_support_shots 1   --num_query_shots 15   --num_train_episodes 40000   --val_interval 500
```

### MAML (first-order, 1 inner step)
```bash
python main.py   --algorithm maml   --T 1   --inner_lr 0.4   --num_ways 5   --num_support_shots 1   --num_query_shots 15   --num_train_episodes 40000   --val_interval 500
```

### MAML (second-order, 5 inner steps)
```bash
python main.py   --algorithm maml   --second_order   --T 5   --inner_lr 0.4   --num_ways 5   --num_support_shots 1   --num_query_shots 15   --num_train_episodes 40000   --val_interval 500
```

### Outputs
Each run creates a folder like:
```
./results/ a1pnet-nw5-nss1-nqs15-mbs1-vi500-netc.../
```
and saves:
```
train-loss.npy
train-accuracy.npy
val-loss.npy          # list of arrays, one per validation sweep
val-accuracy.npy      # list of arrays, one per validation sweep
test-loss.npy
test-accuracy.npy
```