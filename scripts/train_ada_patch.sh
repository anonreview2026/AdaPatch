#!/usr/bin/env bash
# Train and evaluate the final AdaPatch model.
#
# Usage:
#   bash scripts/train_ada_patch.sh                    # all four datasets
#   bash scripts/train_ada_patch.sh Sensor             # one dataset
#   ITR=1 TRAIN_EPOCHS=1 PATIENCE=1 \
#       bash scripts/train_ada_patch.sh HumanActivity # quick smoke test
#
# Common environment overrides: GPU_ID, ITR, SEED_START, TRAIN_EPOCHS, PATIENCE.
set -euo pipefail

# shellcheck source=scripts/_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ITR="${ITR:-5}"
SEED_START="${SEED_START:-2025}"
ABLATION_NAME="${ABLATION_NAME:-FINAL_AdaPatch}"

if [[ $# -gt 0 ]]; then
  DATASETS=("$@")
else
  DATASETS=(Sensor P12 HumanActivity USHCN)
fi

for dataset in "${DATASETS[@]}"; do
  dataset_config "$dataset"
  require_dataset

  train_epochs="${TRAIN_EPOCHS:-$FINAL_EPOCHS}"
  patience="${PATIENCE:-$FINAL_PATIENCE}"
  model_id="AdaPatch_${DATASET}_sl${SEQ_LEN}_pl${PRED_LEN}_p${APN_NPATCH}_d${D_MODEL}"
  start_log "final_${model_id}"

  args=(
    --is_training 1
    --model_id "$model_id"
    --model_name AdaPatch
    --ablation_name "$ABLATION_NAME"
    --dataset_root_path "$DATASET_ROOT"
    --dataset_name "$DATASET"
    --features M
    --seq_len "$SEQ_LEN"
    --pred_len "$PRED_LEN"
    --enc_in "$NUM_VARS"
    --dec_in "$NUM_VARS"
    --c_out "$NUM_VARS"
    --batch_size "$BATCH_SIZE"
    --d_model "$D_MODEL"
    --dropout "$DROPOUT"
    --apn_npatch "$APN_NPATCH"
    --apn_te_dim "$APN_TE_DIM"
    --apn_nlayer 2
    --apn_attn_heads "$ATTN_HEADS"
    --loss MSE
    --train_epochs "$train_epochs"
    --patience "$patience"
    --val_interval 1
    --itr "$ITR"
    --seed_start "$SEED_START"
    --learning_rate "$LR"
    --lr_scheduler CosineAnnealingLR
  )

  echo ">>> AdaPatch on ${DATASET} (itr=${ITR}, seeds ${SEED_START}..$((SEED_START + ITR - 1)))"
  run_cmd "$PYTHON" main.py "${args[@]}"
done

echo "Done. Checkpoints and metrics: storage/results/${ABLATION_NAME}/"
