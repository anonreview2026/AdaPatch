#!/usr/bin/env bash
# Train and evaluate the ten comparison models.
#
# Usage:
#   bash scripts/train_baselines.sh APN tPatchGNN
#   DATASETS="Sensor" bash scripts/train_baselines.sh GraFITi Warpformer
#
# Models: APN, tPatchGNN, GraFITi, Warpformer, GRU_D, mTAN, SeFT,
#         NeuralFlows, CRU, GNeuralFlow.
# Datasets (env DATASETS): Sensor P12 HumanActivity USHCN.
#
# Common environment overrides: GPU_ID, ITR, SEED_START, TRAIN_EPOCHS, PATIENCE.
set -euo pipefail

# shellcheck source=scripts/_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [[ $# -eq 0 ]]; then
  echo "Usage: bash scripts/train_baselines.sh MODEL [MODEL ...]" >&2
  echo "Models: APN tPatchGNN GraFITi Warpformer GRU_D mTAN SeFT NeuralFlows CRU GNeuralFlow" >&2
  exit 1
fi

ITR="${ITR:-5}"
SEED_START="${SEED_START:-2025}"
DATASETS="${DATASETS:-Sensor P12 HumanActivity USHCN}"

for model in "$@"; do
  case "$model" in
    APN|tPatchGNN|GraFITi|Warpformer|GRU_D|mTAN|SeFT|NeuralFlows|CRU|GNeuralFlow) ;;
    *) die "unknown model '$model'" ;;
  esac

  for dataset in $DATASETS; do
    dataset_config "$dataset"
    require_dataset

    batch="$BASE_BATCH"
    lr=0.001
    epochs="${TRAIN_EPOCHS:-$BASE_EPOCHS}"
    patience="${PATIENCE:-$BASE_PATIENCE}"
    loss="MSE"
    model_args=()

    case "$model" in
      APN)
        # APN uses the same dataset-specific hyperparameters as the final model.
        batch="$BATCH_SIZE"
        lr="$LR"
        epochs="${TRAIN_EPOCHS:-200}"
        patience="${PATIENCE:-10}"
        model_args=(
          --d_model "$D_MODEL"
          --dropout "$DROPOUT"
          --apn_npatch "$APN_NPATCH"
          --apn_te_dim "$APN_TE_DIM"
        )
        ;;
      tPatchGNN)
        model_args=(
          --collate_fn collate_fn_patch
          --patch_len "$PATCH_LEN"
          --n_heads 1
          --tpatchgnn_te_dim 10
          --node_dim 10
        )
        ;;
      GraFITi)
        n_layers=2
        if [[ "$DATASET" == "USHCN" ]]; then
          n_layers=4
          batch=32
        fi
        model_args=(
          --d_model 128
          --n_layers "$n_layers"
          --n_heads 4
        )
        ;;
      Warpformer)
        d_model=64
        n_layers=3
        n_heads=1
        dropout_value=0.0
        if [[ "$DATASET" == "Sensor" ]]; then
          d_model=128
          n_layers=2
          n_heads=4
          dropout_value=0.1
        fi
        model_args=(
          --d_model "$d_model"
          --n_layers "$n_layers"
          --n_heads "$n_heads"
          --dropout "$dropout_value"
        )
        ;;
      GRU_D)
        ;;
      mTAN)
        loss="ModelProvidedLoss"
        ;;
      SeFT)
        model_args=(
          --n_layers 2
          --dropout 0.1
        )
        ;;
      NeuralFlows)
        d_model=50
        if [[ "$DATASET" == "HumanActivity" || "$DATASET" == "Sensor" ]]; then
          d_model=100
        fi
        loss="ModelProvidedLoss"
        model_args=(
          --d_model "$d_model"
          --hidden_layers 3
          --neuralflows_flow_model coupling
          --neuralflows_time_net TimeLinear
          --neuralflows_flow_layers 2
          --neuralflows_latents 20
          --neuralflows_time_hidden_dim 8
          --latent_ode_rec_dims 40
          --latent_ode_rec_layers 3
          --latent_ode_gen_layers 3
          --latent_ode_units 50
          --latent_ode_gru_units 50
        )
        ;;
      CRU)
        d_model=20
        if [[ "$DATASET" == "USHCN" ]]; then
          d_model=10
        fi
        model_args=(--d_model "$d_model")
        if [[ "$DATASET" == "P12" ]]; then
          model_args+=(--cru_num_basis 20 --cru_bandwidth 10 --cru_ts 0.2)
        elif [[ "$DATASET" == "USHCN" ]]; then
          model_args+=(--cru_ts 0.2)
        fi
        ;;
      GNeuralFlow)
        d_model=50
        if [[ "$DATASET" == "HumanActivity" ]]; then
          d_model=100
        fi
        loss="ModelProvidedLoss"
        model_args=(
          --d_model "$d_model"
          --hidden_layers 3
          --neuralflows_flow_model resnet
          --neuralflows_time_net TimeTanh
          --neuralflows_flow_layers 2
          --neuralflows_latents 20
          --neuralflows_time_hidden_dim 8
          --latent_ode_rec_dims 40
          --latent_ode_rec_layers 3
          --latent_ode_gen_layers 3
          --latent_ode_units 50
          --latent_ode_gru_units 50
        )
        ;;
    esac

    model_id="${model}_${DATASET}_sl${SEQ_LEN}_pl${PRED_LEN}"
    start_log "baseline_${model_id}"

    args=(
      --is_training 1
      --model_id "$model_id"
      --model_name "$model"
      --dataset_root_path "$DATASET_ROOT"
      --dataset_name "$DATASET"
      --features M
      --seq_len "$SEQ_LEN"
      --pred_len "$PRED_LEN"
      --enc_in "$NUM_VARS"
      --dec_in "$NUM_VARS"
      --c_out "$NUM_VARS"
      --batch_size "$batch"
      --learning_rate "$lr"
      --loss "$loss"
      --train_epochs "$epochs"
      --patience "$patience"
      --val_interval 1
      --itr "$ITR"
      --seed_start "$SEED_START"
      --lr_scheduler CosineAnnealingLR
      "${model_args[@]}"
    )

    echo ">>> ${model} on ${DATASET} (itr=${ITR}, epochs=${epochs})"
    run_cmd "$PYTHON" main.py "${args[@]}"
  done
done

echo "Done. Checkpoints and metrics: storage/results/<dataset>/<model>/..."
