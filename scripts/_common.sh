#!/usr/bin/env bash
# Shared dataset settings and helpers for the runnable scripts.
# Source this file; do not execute it directly.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

PYTHON="${PYTHON:-python}"
GPU_ID="${GPU_ID:-0}"
DRY_RUN="${DRY_RUN:-0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

# Default hyperparameters for each dataset.  FINAL_* are the AdaPatch settings;
# BASE_* are the settings used by the comparison models.
# P12 and USHCN read from the repository-local TSDM cache under datasets/tsdm/;
# DATASET_ROOT is still passed for command-line consistency with the loaders.
dataset_config() {
  local ds="$1"
  DATASET="$ds"
  case "$ds" in
    Sensor)
      DATASET_ROOT="datasets/Sensor"
      SEQ_LEN=45000
      PRED_LEN=4500
      NUM_VARS=9
      BATCH_SIZE=32
      LR=0.001
      D_MODEL=64
      DROPOUT=0.1
      APN_NPATCH=150
      APN_TE_DIM=32
      ATTN_HEADS=8
      FINAL_EPOCHS=200
      FINAL_PATIENCE=10
      BASE_EPOCHS=200
      BASE_PATIENCE=10
      BASE_BATCH=32
      PATCH_LEN=4500
      ;;
    P12)
      DATASET_ROOT="datasets/P12"
      SEQ_LEN=36
      PRED_LEN=3
      NUM_VARS=36
      BATCH_SIZE=32
      LR=0.03
      D_MODEL=24
      DROPOUT=0.1
      APN_NPATCH=20
      APN_TE_DIM=8
      ATTN_HEADS=8
      FINAL_EPOCHS=200
      FINAL_PATIENCE=10
      BASE_EPOCHS=300
      BASE_PATIENCE=5
      BASE_BATCH=32
      PATCH_LEN=6
      ;;
    HumanActivity)
      DATASET_ROOT="datasets/HumanActivity"
      SEQ_LEN=3000
      PRED_LEN=300
      NUM_VARS=12
      BATCH_SIZE=16
      LR=0.01
      D_MODEL=56
      DROPOUT=0.0
      APN_NPATCH=300
      APN_TE_DIM=8
      ATTN_HEADS=8
      FINAL_EPOCHS=200
      FINAL_PATIENCE=10
      BASE_EPOCHS=300
      BASE_PATIENCE=5
      BASE_BATCH=32
      PATCH_LEN=300
      ;;
    USHCN)
      DATASET_ROOT="datasets/USHCN"
      SEQ_LEN=150
      PRED_LEN=3
      NUM_VARS=5
      BATCH_SIZE=32
      LR=0.01
      D_MODEL=6
      DROPOUT=0.1
      APN_NPATCH=100
      APN_TE_DIM=32
      ATTN_HEADS=6
      FINAL_EPOCHS=200
      FINAL_PATIENCE=10
      BASE_EPOCHS=300
      BASE_PATIENCE=5
      BASE_BATCH=16
      PATCH_LEN=10
      ;;
    *)
      die "unknown dataset '$ds' (expected Sensor, P12, HumanActivity or USHCN)"
      ;;
  esac
}

require_dataset() {
  case "$DATASET" in
    Sensor)
      [[ -f "$DATASET_ROOT/train_norm.csv" && -f "$DATASET_ROOT/val_norm.csv" && -f "$DATASET_ROOT/test_norm.csv" ]] \
        || die "Sensor data not found in $DATASET_ROOT"
      ;;
    HumanActivity)
      [[ -f "$DATASET_ROOT/processed/data.pt" ]] \
        || die "HumanActivity data not found in $DATASET_ROOT/processed/data.pt"
      ;;
    P12)
      [[ -d "datasets/tsdm/datasets/Physionet2012" ]] \
        || die "P12 data not found in datasets/tsdm/datasets/Physionet2012"
      ;;
    USHCN)
      [[ -f "datasets/tsdm/datasets/USHCN_DeBrouwer2019/USHCN_DeBrouwer2019.parquet" ]] \
        || die "USHCN data not found in datasets/tsdm/datasets/USHCN_DeBrouwer2019"
      ;;
  esac
}

# Run a command, appending its output to LOG_FILE when not in dry-run mode.
run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@" 2>&1 | tee -a "$LOG_FILE"
}

start_log() {
  local name="$1"
  if [[ "$DRY_RUN" == "1" ]]; then
    LOG_FILE="/dev/null"
    return 0
  fi
  mkdir -p logs
  LOG_FILE="logs/${name}.log"
  : > "$LOG_FILE"
}
