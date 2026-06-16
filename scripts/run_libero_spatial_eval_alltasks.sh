#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/home/yuwenda/WAM-Adapter}"
PYTHON_BIN="${PYTHON_BIN:-/home/yuwenda/.conda/envs/wan22/bin/python}"
CHECKPOINT="${CHECKPOINT:-outputs/wam_adapter_libero4/stage2_latent9_contact_libero_spatial_30000_libero_spatial_contact_20260615_142213/checkpoints/checkpoint_final.pt}"
WAN_CHECKPOINT_DIR="${WAN_CHECKPOINT_DIR:-Wan2.2-TI2V-5B}"
OUTPUT_DIR="${OUTPUT_DIR:-results/libero/spatial_suite_latest35k_alltasks10_$(date +%Y%m%d_%H%M%S)}"
NUM_TRIALS="${NUM_TRIALS:-10}"
GPU_ID="${GPU_ID:-0}"
VAE_DEVICE="${VAE_DEVICE:-cpu}"
TASKS="${TASKS:-0 1 2 3 4 5 6 7 8 9}"
REPLAN_STEPS="${REPLAN_STEPS:-4}"
ACTION_HORIZON="${ACTION_HORIZON:-8}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-20}"
SAVE_ACTION_TRACES="${SAVE_ACTION_TRACES:-1}"

cd "$ROOT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "checkpoint=$CHECKPOINT"
echo "output_dir=$OUTPUT_DIR"
echo "tasks=$TASKS"
echo "num_trials=$NUM_TRIALS"
echo "gpu_id=$GPU_ID"
echo "vae_device=$VAE_DEVICE"

for task_id in $TASKS; do
  echo "=== libero_spatial task ${task_id} start $(date) ==="
  args=(
    experiments/libero/eval_libero.py
    --checkpoint "$CHECKPOINT"
    --wan-checkpoint-dir "$WAN_CHECKPOINT_DIR"
    --task_suite libero_spatial
    --task_id "$task_id"
    --num_trials "$NUM_TRIALS"
    --replan_steps "$REPLAN_STEPS"
    --action_horizon "$ACTION_HORIZON"
    --num_inference_steps "$NUM_INFERENCE_STEPS"
    --output_dir "$OUTPUT_DIR"
    --gpu_id "$GPU_ID"
    --device cuda
    --vae_device "$VAE_DEVICE"
  )
  if [[ "$SAVE_ACTION_TRACES" == "1" ]]; then
    args+=(--save_action_traces)
  fi
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${args[@]}"
  echo "=== libero_spatial task ${task_id} end $(date) ==="
done
