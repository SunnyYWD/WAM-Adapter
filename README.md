# WAM-Adapter

WAM-Adapter is an experimental robotics policy framework built on top of
Wan2.2-TI2V-5B. The goal is to adapt a video/world-model backbone into a
closed-loop manipulation policy for LIBERO-style robot tasks.

This repository keeps the original Wan2.2 video model code as the backbone and
adds a robotics adapter stack under `wan/wam_adapter/`.

## What This Repo Adds

- World-feature extraction from selected Wan transformer layers.
- Adapter memory tokens for connecting visual/world features to action queries.
- LIBERO / Open-X cached episode data loaders.
- Latent-cache training for `video_frames=9` history windows.
- Two-stage training scripts:
  - stage1: frozen Wan world backbone, train adapter/action policy.
  - stage2: LoRA on selected Wan layers plus adapter/action policy.
- LIBERO evaluation with rollout videos and action traces.
- Deterministic BC action head for small-data policy learning:
  - bounded continuous action regression for xyz / rotation deltas.
  - separate gripper binary classification.
  - action outputs constrained to training statistics before env execution.

## Repository Layout

```text
wan/wam_adapter/              WAM-Adapter model, data loader, training code
configs/wam_adapter/          Training configs for LIBERO experiments
scripts/                      Precompute, two-stage training, and eval helpers
experiments/libero/           LIBERO rollout evaluation
tests/                        Lightweight unit tests
docx/                         Project notes and technical roadmap
```

Large local artifacts are intentionally ignored:

```text
Wan2.2-TI2V-5B/
cache/
cache_latents/
outputs/
results/
logs/
```

## Environment

The current development environment uses Python 3.10 and PyTorch 2.7.0 with
CUDA 12.8 wheels. On RTX 5090 machines, keep the PyTorch/CUDA wheel versions
fixed and use a recent NCCL package in the conda environment.

Example:

```bash
conda create -n wan22 python=3.10 -y
conda activate wan22
pip install -e .
pip install -r requirements.txt
```

For Wan2.2 weights, place the TI2V model at:

```text
Wan2.2-TI2V-5B/
```

The weights are not tracked in git.

## Data

Training expects pre-extracted LIBERO episode caches:

```text
cache/libero_spatial/
cache/libero_object/
cache/libero_goal/
cache/libero_10/
```

For efficient training, precompute Wan VAE latents:

```text
cache_latents/libero_spatial_latent9/
cache_latents/libero_object_latent9/
cache_latents/libero_goal_latent9/
cache_latents/libero_10_latent9/
```

The Open-X / LIBERO statistics files are read from the local OpenVLA dataset
tree, for example:

```text
/home/yuwenda/openvla/datasets/open-x-embodiment/libero_spatial_no_noops/1.0.0
```

## Training

Preferred current route: train one LIBERO suite at a time instead of mixing all
four suites or overfitting a single task.

Run deterministic BC-style two-stage training on `libero_spatial`:

```bash
cd /home/yuwenda/WAM-Adapter
SUITE=libero_spatial \
GPUS=2,3 \
STAGE1_STEPS=5000 \
STAGE2_STEPS=35000 \
GRAD_ACCUM=4 \
BATCH_SIZE=1 \
NUM_WORKERS=2 \
bash scripts/run_libero_suite_two_stage_latent9_bc.sh
```

Other suites:

```bash
SUITE=libero_object bash scripts/run_libero_suite_two_stage_latent9_bc.sh
SUITE=libero_goal   bash scripts/run_libero_suite_two_stage_latent9_bc.sh
SUITE=libero_10     bash scripts/run_libero_suite_two_stage_latent9_bc.sh
```

Training logs are written under `logs/`, and checkpoints under `outputs/`.
Both are ignored by git.

## Evaluation

Run LIBERO evaluation on GPU 0:

```bash
cd /home/yuwenda/WAM-Adapter
CUDA_VISIBLE_DEVICES=0 \
/home/yuwenda/.conda/envs/wan22/bin/python experiments/libero/eval_libero.py \
  --checkpoint outputs/wam_adapter_libero4/<run>/checkpoints/checkpoint_final.pt \
  --wan-checkpoint-dir Wan2.2-TI2V-5B \
  --task_suite libero_spatial \
  --task_id 0 \
  --num_trials 10 \
  --replan_steps 4 \
  --action_horizon 8 \
  --num_inference_steps 1 \
  --output_dir results/libero/<eval_name> \
  --gpu_id 0 \
  --device cuda \
  --vae_device cpu \
  --save_action_traces
```

The evaluator saves:

- per-task JSON summaries.
- rollout videos.
- raw and executed action traces.

## Current Technical Direction

The first diffusion-action version could move toward objects but produced
unstable closed-loop control: action chunks often exceeded the training action
range, `dz` saturated downward, and the gripper closed too early. The current
BC head addresses that by:

- removing unconstrained action diffusion sampling for small-data LIBERO runs.
- predicting continuous actions inside normalized bounds.
- treating gripper as classification rather than continuous denoising.
- reducing contact / close oversampling bias.

This does not claim solved LIBERO performance. It is the next controlled
baseline for checking whether the adapter representation can support stable
behavior cloning before adding stronger world-model objectives.

## Validation

Basic syntax and module checks:

```bash
/home/yuwenda/.conda/envs/wan22/bin/python -m py_compile \
  wan/wam_adapter/action_generator.py \
  wan/wam_adapter/model.py \
  wan/wam_adapter/train.py \
  wan/wam_adapter/config.py
```

Run unit tests:

```bash
/home/yuwenda/.conda/envs/wan22/bin/python -m pytest tests
```

## Acknowledgements

This project builds on Wan2.2 from Wan-Video and is inspired by ideas from
VLA-Adapter, FastWAM, and LingBot-VA. The implementation here is a local
research prototype focused on WAM-style adapter policies for robot control.
