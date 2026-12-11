# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Resume training by repeating the original training command with
`--runner.resume-from latest`. You can also pass the previous run directory or
its `training_checkpoint.pt` file. Keep the task, motion data, environment count,
and training settings the same. `--runner.max-iterations` sets the total target,
including iterations already completed.

The latest full checkpoint for each run is written atomically to
`logs/<TASK_ID>/<run>/training_checkpoint.pt` at the configured save interval
and at the end of training. `SIGINT` and `SIGTERM` finish the current iteration
and save before exit. The file includes the world model, policy, optimizer state,
replay buffer, and training progress. Keep the run directory on persistent storage
for restarts on another machine. Each restart opens a new W&B run and starts fresh
simulator episodes. Replay samples stay within the original rollout boundaries.
Older W&B model artifacts still support playback and world-model warm starts.

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
