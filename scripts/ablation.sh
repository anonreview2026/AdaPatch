#!/usr/bin/env bash
# Component and structural ablations for AdaPatch on the Sensor dataset.
#
# Usage:
#   bash scripts/ablation.sh                         # full, no_attn, no_gap_te, no_density_center
#   ARMS="no_gap_density no_state_evolution" bash scripts/ablation.sh
#   ARMS=all bash scripts/ablation.sh
#   ARMS=all ITR=1 TRAIN_EPOCHS=1 PATIENCE=1 bash scripts/ablation.sh  # smoke test
#
# Available arms:
#   full                     final model (attention, gapTE, density centers, state evolution)
#   no_attn                  disable the variable-level attention module
#   no_gap_te                disable gap-enhanced time encoding
#   no_density_center        uniform patch centers instead of density-adaptive centers
#   no_density_no_gap_te     uniform centers and no gapTE (2x2 factorial cell)
#   no_gap_density           disable the gap-density (IPW) correction
#   no_state_evolution       disable Euler state-evolution decoding
#   skip_gate                replace the fixed 0.5/0.5 skip with a gated skip
#   skip_none                remove the attention/input interpolation skip
#   gcn_only                 graph branch only, no attention (structural control)
#   attn_plus_gcn            attention plus graph branch (structural control)
#
# These use models/AdaPatchAblation.py. The graph/hypergraph options are not
# part of the final model.
#
# Common environment overrides: GPU_ID, ITR (default 10), SEED_START,
# TRAIN_EPOCHS, PATIENCE, ABLATION_NAME.
set -euo pipefail

# shellcheck source=scripts/_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ITR="${ITR:-10}"
SEED_START="${SEED_START:-2025}"
ABLATION_NAME="${ABLATION_NAME:-ABLATION_AdaPatch}"
ARMS="${ARMS:-full no_attn no_gap_te no_density_center}"

if [[ "$ARMS" == "all" ]]; then
  ARMS="full no_attn no_gap_te no_density_center no_density_no_gap_te no_gap_density no_state_evolution skip_gate skip_none gcn_only attn_plus_gcn"
fi

dataset_config Sensor
require_dataset

# Final Sensor configuration.
FINAL_ARGS=(
  --seq_len "$SEQ_LEN"
  --pred_len "$PRED_LEN"
  --enc_in "$NUM_VARS"
  --dec_in "$NUM_VARS"
  --c_out "$NUM_VARS"
  --batch_size "$BATCH_SIZE"
  --learning_rate "$LR"
  --lr_scheduler CosineAnnealingLR
  --d_model "$D_MODEL"
  --dropout "$DROPOUT"
  --apn_npatch "$APN_NPATCH"
  --apn_te_dim "$APN_TE_DIM"
  --apn_attn_heads "$ATTN_HEADS"
  --apn_gnn_layers 2
  --apn_gnn_hops 2
  --apn_node_dim 16
  --apn_gnn_dropout 0.1
  --loss MSE
  --train_epochs "${TRAIN_EPOCHS:-$FINAL_EPOCHS}"
  --patience "${PATIENCE:-$FINAL_PATIENCE}"
  --val_interval 1
  --itr "$ITR"
  --seed_start "$SEED_START"
  # Final configuration shared by every arm.
  --apn_gnn_enable 1
  --apn_gcn_enable 0
  --apn_gatv2_enable 0
  --apn_hypergraph_enable 0
  --apn_attn_enhance_enable 1
  --apn_attn_fusion_type gate
  --apn_skip_type fixed
  --apn_density_center_enable 1
  --tapa_gap_te_enable 1
  --tapa_gap_density_enable 1
  --tapa_state_evolution_enable 1
)

for arm in $ARMS; do
  extra=()
  case "$arm" in
    full)
      ;;
    no_attn)
      extra=(--apn_gnn_enable 0)
      ;;
    no_gap_te)
      extra=(--tapa_gap_te_enable 0)
      ;;
    no_density_center)
      extra=(--apn_density_center_enable 0)
      ;;
    no_density_no_gap_te)
      extra=(--apn_density_center_enable 0 --tapa_gap_te_enable 0)
      ;;
    no_gap_density)
      extra=(--tapa_gap_density_enable 0)
      ;;
    no_state_evolution)
      extra=(--tapa_state_evolution_enable 0)
      ;;
    skip_gate)
      extra=(--apn_skip_type gate)
      ;;
    skip_none)
      extra=(--apn_skip_type none)
      ;;
    gcn_only)
      extra=(
        --apn_attn_enhance_enable 0
        --apn_gcn_enable 1
      )
      ;;
    attn_plus_gcn)
      extra=(
        --apn_gcn_enable 1
        --apn_skip_type gate
      )
      ;;
    *)
      die "unknown ablation arm '$arm'"
      ;;
  esac

  model_id="Abl_${arm}_Sensor_sl${SEQ_LEN}_pl${PRED_LEN}"
  start_log "ablation_${model_id}"
  echo ">>> Ablation arm '${arm}' (itr=${ITR})"
  run_cmd "$PYTHON" main.py \
    --is_training 1 \
    --model_id "$model_id" \
    --model_name AdaPatchAblation \
    --ablation_name "$ABLATION_NAME" \
    --dataset_root_path "$DATASET_ROOT" \
    --dataset_name "$DATASET" \
    --features M \
    "${FINAL_ARGS[@]}" \
    "${extra[@]}"
done

echo "Done. Checkpoints and metrics: storage/results/${ABLATION_NAME}/Sensor/AdaPatchAblation/"
