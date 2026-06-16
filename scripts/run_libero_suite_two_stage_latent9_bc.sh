#!/usr/bin/env bash
set -euo pipefail

export EXP_ID="${EXP_ID:-${SUITE:-libero_spatial}_bc_$(date +%Y%m%d_%H%M%S)}"
export RUN_TAG="${RUN_TAG:-bc}"
export STAGE1_CONFIG="${STAGE1_CONFIG:-configs/wam_adapter/libero_frozen_world_latent9_bc.yaml}"
export STAGE2_CONFIG="${STAGE2_CONFIG:-configs/wam_adapter/libero_oxe_lora_latent9_bc.yaml}"
export SAVE_EVERY="${SAVE_EVERY:-5000}"

exec bash scripts/run_libero_suite_two_stage_latent9.sh
