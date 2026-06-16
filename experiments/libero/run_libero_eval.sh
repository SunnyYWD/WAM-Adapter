#!/bin/bash
# Run WAM-Adapter LIBERO evaluation across multiple GPUs.

PYTHON=/home/yuwenda/.conda/envs/wan22/bin/python
#
# Usage:
#   bash experiments/libero/run_libero_eval.sh \
#       --checkpoint outputs/wam_adapter/xxx/checkpoints/latest.pt \
#       --output_dir results/libero/eval_001 \
#       --task_suites "libero_spatial,libero_object,libero_goal,libero_10" \
#       --gpus 3
#
# Each GPU independently runs eval on a subset of tasks.

set -euo pipefail

CHECKPOINT=""
WAN_DIR="Wan2.2-TI2V-5B"
OUTPUT_DIR="results/libero"
TASK_SUITES="libero_spatial,libero_object,libero_goal,libero_10"
GPUS="0,1,2,3"
NUM_TRIALS=50
REPLAN_STEPS=4
ACTION_HORIZON=8
NUM_INFERENCE_STEPS=20
NO_VIDEOS=""
VAE_DEVICE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --wan_dir) WAN_DIR="$2"; shift 2 ;;
        --output_dir) OUTPUT_DIR="$2"; shift 2 ;;
        --task_suites) TASK_SUITES="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --num_trials) NUM_TRIALS="$2"; shift 2 ;;
        --replan_steps) REPLAN_STEPS="$2"; shift 2 ;;
        --action_horizon) ACTION_HORIZON="$2"; shift 2 ;;
        --num_inference_steps) NUM_INFERENCE_STEPS="$2"; shift 2 ;;
        --no_videos) NO_VIDEOS="--no_videos"; shift ;;
        --vae_device) VAE_DEVICE="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$CHECKPOINT" ]; then
    echo "ERROR: --checkpoint is required"
    exit 1
fi

IFS=',' read -ra SUITES <<< "$TASK_SUITES"
IFS=',' read -ra GPU_IDS <<< "$GPUS"

NUM_GPUS=${#GPU_IDS[@]}
echo "============================================"
echo "WAM-Adapter LIBERO Evaluation"
echo "============================================"
echo "Checkpoint:     $CHECKPOINT"
echo "Output dir:     $OUTPUT_DIR"
echo "Task suites:    $TASK_SUITES"
echo "GPUs:           $GPUS  ($NUM_GPUS devices)"
echo "Trials/task:    $NUM_TRIALS"
echo "Replan steps:   $REPLAN_STEPS"
echo "Action horizon: $ACTION_HORIZON"
echo "Infer steps:    $NUM_INFERENCE_STEPS"
echo "VAE device:     ${VAE_DEVICE:-same as model}"
echo "============================================"
echo ""

# Build task list: each combination of suite+task_id
TASK_LIST_FILE=$(mktemp)
for suite in "${SUITES[@]}"; do
    for task_id in $(seq 0 9); do
        echo "$suite,$task_id" >> "$TASK_LIST_FILE"
    done
done
TOTAL_TASKS=$(wc -l < "$TASK_LIST_FILE")
echo "Total task combos: $TOTAL_TASKS"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Make paths absolute
if [[ "$CHECKPOINT" != /* ]]; then CHECKPOINT="$PROJECT_DIR/$CHECKPOINT"; fi
if [[ "$WAN_DIR" != /* ]]; then WAN_DIR="$PROJECT_DIR/$WAN_DIR"; fi
EVAL_SCRIPT="$SCRIPT_DIR/eval_libero.py"
VAE_DEVICE_ARGS=()
if [ -n "$VAE_DEVICE" ]; then
    VAE_DEVICE_ARGS=(--vae_device "$VAE_DEVICE")
fi

# Distribute tasks across GPUs
GPU_INDEX=0
while IFS=',' read -r suite task_id; do
    GPU="${GPU_IDS[$GPU_INDEX]}"
    (
        cd "$PROJECT_DIR"
        echo "[GPU $GPU] Starting: $suite #$task_id"
        CUDA_VISIBLE_DEVICES=$GPU $PYTHON "$EVAL_SCRIPT" \
            --checkpoint "$CHECKPOINT" \
            --wan-checkpoint-dir "$WAN_DIR" \
            --task_suite "$suite" \
            --task_id "$task_id" \
            --num_trials "$NUM_TRIALS" \
            --replan_steps "$REPLAN_STEPS" \
            --action_horizon "$ACTION_HORIZON" \
            --num_inference_steps "$NUM_INFERENCE_STEPS" \
            --output_dir "$OUTPUT_DIR" \
            --gpu_id "$GPU" \
            --device cuda \
            "${VAE_DEVICE_ARGS[@]}" \
            $NO_VIDEOS \
            2>&1 | sed "s/^/[gpu$GPU|${suite}#${task_id}] /"
        echo "[GPU $GPU] Done: $suite #$task_id"
    ) &
    GPU_INDEX=$(( (GPU_INDEX + 1) % NUM_GPUS ))

    # Don't overload: wait if enough jobs running
    if [ $(jobs -r | wc -l) -ge $NUM_GPUS ]; then
        wait -n 2>/dev/null || true
    fi
done < "$TASK_LIST_FILE"

# Wait for remaining jobs
wait
rm -f "$TASK_LIST_FILE"

echo ""
echo "All evaluations complete. Results in: $OUTPUT_DIR"
echo ""
echo "Summarize with:"
echo "  python experiments/libero/summarize_results.py --results_dir $OUTPUT_DIR"
