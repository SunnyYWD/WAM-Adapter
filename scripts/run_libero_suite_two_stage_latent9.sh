#!/usr/bin/env bash
set -euo pipefail

cd /home/yuwenda/WAM-Adapter

SUITE="${SUITE:-libero_spatial}"
EXP_ID="${EXP_ID:-${SUITE}_contact_$(date +%Y%m%d_%H%M%S)}"
RESUME="${RESUME:-0}"
PRECOMPUTE="${PRECOMPUTE:-0}"
PRECOMPUTE_GPUS="${PRECOMPUTE_GPUS:-0}"
GPUS="${GPUS:-2,3}"
RUN_TAG="${RUN_TAG:-contact}"
PYTHON="${PYTHON:-/home/yuwenda/.conda/envs/wan22/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/wam_adapter_libero4}"
LOG_ROOT="${LOG_ROOT:-logs/two_stage_suite_${EXP_ID}}"
STAGE1_CONFIG="${STAGE1_CONFIG:-configs/wam_adapter/libero_frozen_world_latent9_contact.yaml}"
STAGE2_CONFIG="${STAGE2_CONFIG:-configs/wam_adapter/libero_oxe_lora_latent9_contact.yaml}"
STAGE1_STEPS="${STAGE1_STEPS:-5000}"
STAGE2_STEPS="${STAGE2_STEPS:-35000}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SAVE_EVERY="${SAVE_EVERY:-5000}"
STAGE1_PORT="${STAGE1_PORT:-29731}"
STAGE2_PORT="${STAGE2_PORT:-29732}"

case "$SUITE" in
  libero_spatial)
    DATA_ROOT="cache/libero_spatial"
    LATENT_ROOT="cache_latents/libero_spatial_latent9"
    STAT_ROOT="/home/yuwenda/openvla/datasets/open-x-embodiment/libero_spatial_no_noops/1.0.0"
    ;;
  libero_object)
    DATA_ROOT="cache/libero_object"
    LATENT_ROOT="cache_latents/libero_object_latent9"
    STAT_ROOT="/home/yuwenda/openvla/datasets/open-x-embodiment/libero_object_no_noops/1.0.0"
    ;;
  libero_goal)
    DATA_ROOT="cache/libero_goal"
    LATENT_ROOT="cache_latents/libero_goal_latent9"
    STAT_ROOT="/home/yuwenda/openvla/datasets/open-x-embodiment/libero_goal_no_noops/1.0.0"
    ;;
  libero_10)
    DATA_ROOT="cache/libero_10"
    LATENT_ROOT="cache_latents/libero_10_latent9"
    STAT_ROOT="/home/yuwenda/openvla/datasets/open-x-embodiment/libero_10_no_noops/1.0.0"
    ;;
  *)
    echo "ERROR: unsupported SUITE=$SUITE"
    exit 2
    ;;
esac

STAGE2_EXTRA_STEPS=$((STAGE2_STEPS - STAGE1_STEPS))
if [ "$STAGE2_EXTRA_STEPS" -le 0 ]; then
  echo "ERROR: STAGE2_STEPS must be greater than STAGE1_STEPS"
  exit 2
fi

STAGE1_NAME="stage1_latent9_${RUN_TAG}_${SUITE}_${STAGE1_STEPS}_${EXP_ID}"
STAGE2_NAME="stage2_latent9_${RUN_TAG}_${SUITE}_${STAGE2_EXTRA_STEPS}_${EXP_ID}"

mkdir -p "$LOG_ROOT" "$OUTPUT_DIR"
exec > >(tee -a "$LOG_ROOT/driver.log") 2>&1

export PYTHONNOUSERSITE=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NCCL_LIB_DIR="/home/yuwenda/.conda/envs/wan22/lib/python3.10/site-packages/nvidia/nccl/lib"
if [ -d "$NCCL_LIB_DIR" ]; then
  export LD_LIBRARY_PATH="$NCCL_LIB_DIR:${LD_LIBRARY_PATH:-}"
fi

latest_run_dir() {
  local pattern="$1"
  find "$OUTPUT_DIR" -maxdepth 1 -type d -name "${pattern}*" -printf '%T@ %p\n' \
    | sort -nr \
    | awk 'NR==1 {print $2}'
}

latest_checkpoint() {
  local pattern="$1"
  local run_dir
  run_dir="$(latest_run_dir "$pattern")"
  if [ -n "$run_dir" ] && [ -f "$run_dir/checkpoints/latest.pt" ]; then
    printf '%s\n' "$run_dir/checkpoints/latest.pt"
  fi
}

run_train() {
  local port="$1"
  shift
  "$PYTHON" -m torch.distributed.run \
    --nproc_per_node=2 \
    --master_port="$port" \
    -m wan.wam_adapter.train \
    "$@"
}

echo "suite_two_stage_exp_id=$EXP_ID"
echo "suite=$SUITE"
echo "data_root=$DATA_ROOT"
echo "latent_root=$LATENT_ROOT"
echo "stat_root=$STAT_ROOT"
echo "log_root=$LOG_ROOT"
echo "precompute=$PRECOMPUTE"
echo "train_gpus=$GPUS"
echo "run_tag=$RUN_TAG"
echo "resume=$RESUME"
echo "stage1_name=$STAGE1_NAME"
echo "stage2_name=$STAGE2_NAME"
echo "stage1_config=$STAGE1_CONFIG"
echo "stage2_config=$STAGE2_CONFIG"
echo "stage1_steps=$STAGE1_STEPS"
echo "stage2_steps=$STAGE2_STEPS"
echo "stage2_extra_steps=$STAGE2_EXTRA_STEPS"
echo "batch_size=$BATCH_SIZE"
echo "grad_accum=$GRAD_ACCUM"
echo "save_every=$SAVE_EVERY"
echo "started_at=$(date -Is)"

if [ "$PRECOMPUTE" = "1" ]; then
  echo "latent_precompute_start=$(date -Is)"
  CUDA_VISIBLE_DEVICES="$PRECOMPUTE_GPUS" "$PYTHON" -m wan.wam_adapter.precompute_latents \
    --config "$STAGE1_CONFIG" \
    --data-root "$DATA_ROOT" \
    --latent-root "$LATENT_ROOT" \
    --checkpoint-dir Wan2.2-TI2V-5B \
    --device cuda \
    --dtype bfloat16
  echo "latent_precompute_done=$(date -Is)"
fi

export CUDA_VISIBLE_DEVICES="$GPUS"

STAGE1_RESUME_ARGS=()
if [ "$RESUME" = "1" ]; then
  STAGE1_CKPT="$(latest_checkpoint "$STAGE1_NAME" || true)"
  if [ -n "${STAGE1_CKPT:-}" ]; then
    STAGE1_RESUME_ARGS=(--resume "$STAGE1_CKPT")
    echo "stage1_resume=$STAGE1_CKPT"
  fi
fi

echo "stage1_start=$(date -Is)"
run_train "$STAGE1_PORT" \
  --config "$STAGE1_CONFIG" \
  --data-root "$DATA_ROOT" \
  --latent-root "$LATENT_ROOT" \
  --statistics "$STAT_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$STAGE1_NAME" \
  --steps "$STAGE1_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --num-workers "$NUM_WORKERS" \
  --save-every "$SAVE_EVERY" \
  --log-every 1 \
  --text-device cpu \
  "${STAGE1_RESUME_ARGS[@]}"
echo "stage1_done=$(date -Is)"

STAGE1_RUN_DIR="$(latest_run_dir "$STAGE1_NAME")"
if [ -z "$STAGE1_RUN_DIR" ]; then
  echo "ERROR: could not find stage1 run dir for $STAGE1_NAME"
  exit 1
fi
STAGE1_FINAL="$STAGE1_RUN_DIR/checkpoints/checkpoint_step_${STAGE1_STEPS}.pt"
if [ ! -f "$STAGE1_FINAL" ]; then
  STAGE1_FINAL="$STAGE1_RUN_DIR/checkpoints/latest.pt"
fi
if [ ! -f "$STAGE1_FINAL" ]; then
  echo "ERROR: missing stage1 checkpoint under $STAGE1_RUN_DIR"
  exit 1
fi
echo "stage1_checkpoint_for_stage2=$STAGE1_FINAL"

STAGE2_RESUME_ARGS=(--resume "$STAGE1_FINAL")
if [ "$RESUME" = "1" ]; then
  STAGE2_CKPT="$(latest_checkpoint "$STAGE2_NAME" || true)"
  if [ -n "${STAGE2_CKPT:-}" ]; then
    STAGE2_RESUME_ARGS=(--resume "$STAGE2_CKPT")
    echo "stage2_resume=$STAGE2_CKPT"
  fi
fi

echo "stage2_start=$(date -Is)"
run_train "$STAGE2_PORT" \
  --config "$STAGE2_CONFIG" \
  --data-root "$DATA_ROOT" \
  --latent-root "$LATENT_ROOT" \
  --statistics "$STAT_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --run-name "$STAGE2_NAME" \
  --steps "$STAGE2_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --num-workers "$NUM_WORKERS" \
  --save-every "$SAVE_EVERY" \
  --log-every 1 \
  --text-device cpu \
  "${STAGE2_RESUME_ARGS[@]}"
echo "stage2_done=$(date -Is)"
echo "finished_at=$(date -Is)"
