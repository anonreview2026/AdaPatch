# AdaPatch

Anonymous code for **AdaPatch: Density-Adaptive Patching with Variable-Level Attention for Irregular Multivariate Time Series Forecasting in Industrial Processes**, provided for double-blind review.

AdaPatch is a lightweight forecasting model for irregular multivariate time series. The final model combines:

- **Gap-enhanced time encoding** (`gapTE`) for irregular observation intervals.
- **Density-adaptive patch aggregation** (`DAPA`): equal-mass patch centres, learnable soft windows, density correction, and query-based aggregation.
- **Variable-level multi-head self-attention** with a fixed 0.5/0.5 skip connection.
- A **state-evolution MLP decoder** for the prediction horizon.

The final AdaPatch model has **no graph branch**. The `AdaPatch-GNN` / `0824` names are historical work-in-progress identifiers; the switch-enabled graph and hypergraph options are retained only for ablation and structural-control experiments.

## Repository layout

```text
models/
  AdaPatch.py              # final model
  AdaPatchAblation.py      # switch-enabled implementation used for ablations
  APN.py ...               # ten comparison models
data/                      # data loaders and vendored dependencies
datasets/                  # the four datasets
scripts/
  train_ada_patch.sh       # final model
  train_baselines.sh       # comparison models
  ablation.sh              # component and structural ablations
storage/, logs/, configs/  # created at run time; ignored by git
```

Experiment reports, result tables, checkpoints, and logs are intentionally excluded from this release.

## Environment

Tested with Python 3.10.12 and PyTorch 2.6.0 (CUDA 11.8) on a single NVIDIA CUDA-capable GPU. The supplied training and evaluation scripts require a CUDA GPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If your installed PyTorch build does not match your CUDA version, install the matching `torch`/`torchvision` wheels first; `requirements.txt` pins the tested versions.

## Datasets

The four datasets are bundled so that the experiments can be run offline:

| Dataset | Directory | Variables | `seq_len` / `pred_len` |
|---|---|---:|---:|
| SteelCC-Sensor (`Sensor`) | `datasets/Sensor/` | 9 | 45,000 / 4,500 ms |
| PhysioNet Challenge 2012 (`P12`) | `datasets/tsdm/datasets/Physionet2012/` | 36 | 36 / 3 |
| HumanActivity | `datasets/HumanActivity/` | 12 | 3,000 / 300 |
| USHCN | `datasets/tsdm/datasets/USHCN_DeBrouwer2019/` | 5 | 150 / 3 |

`P12` and `USHCN` are loaded through the vendored TSDM loader. Its cache directory is set to `datasets/tsdm/` in `data/dependencies/tsdm/config/_config.py`, so no download is needed; override it with the `TSDM_HOME` environment variable if desired. Raw source files are also included under `datasets/`.

Dataset credits: SteelCC-Sensor is an industrial dataset included with this repository. [PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/) is Open Access (ODC-BY 1.0); [HumanActivity](https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity) is the UCI *Localization Data for Person Activity* dataset (CC BY 4.0); USHCN is derived from the NOAA USHCN data distributed with [DeBrouwer et al. (2019)](https://github.com/edebrouwer/gru_ode_bayes). The bundled copies remain subject to their original terms.

## Quick start

Train and evaluate the final model on all four datasets (five seeds by default):

```bash
bash scripts/train_ada_patch.sh
```

Train on one dataset, or run a quick pipeline check:

```bash
bash scripts/train_ada_patch.sh Sensor
ITR=1 TRAIN_EPOCHS=1 PATIENCE=1 bash scripts/train_ada_patch.sh HumanActivity
```

Training automatically evaluates every saved seed. Results are written under `storage/results/FINAL_AdaPatch/`. Useful overrides: `GPU_ID`, `ITR`, `SEED_START`, `TRAIN_EPOCHS`, `PATIENCE`.

## Comparison models

The comparison set contains `APN`, `tPatchGNN`, `GraFITi`, `Warpformer`, `GRU_D`, `mTAN`, `SeFT`, `NeuralFlows`, `CRU`, and `GNeuralFlow`. Their released per-dataset settings (patch lengths, depths, learning rates, batch sizes, and epochs) are encoded in `scripts/train_baselines.sh`.

Run one model on all four datasets:

```bash
bash scripts/train_baselines.sh APN
```

Run a subset on the Sensor dataset:

```bash
DATASETS="Sensor" bash scripts/train_baselines.sh tPatchGNN GraFITi Warpformer
```

All ten comparison models on all four datasets:

```bash
bash scripts/train_baselines.sh APN tPatchGNN GraFITi Warpformer GRU_D \
  mTAN SeFT NeuralFlows CRU GNeuralFlow
```

Dataset settings and model-specific arguments are passed explicitly; see the script for the exact configuration of each baseline.

## Ablations

```bash
bash scripts/ablation.sh
```

The default ablations are `full`, `no_attn`, `no_gap_te`, and `no_density_center`, with ten seeds on Sensor. Select other arms with `ARMS`:

```bash
ARMS="no_density_no_gap_te no_gap_density no_state_evolution" bash scripts/ablation.sh
ARMS="skip_gate skip_none gcn_only attn_plus_gcn" bash scripts/ablation.sh
ARMS=all bash scripts/ablation.sh
```

The switch-enabled implementation is `models/AdaPatchAblation.py`. With the final configuration used by `full`, its forward pass is element-wise identical to `models/AdaPatch.py` when the weights are matched. `gcn_only` and `attn_plus_gcn` are structural controls and are not part of the final model. Results are written under `storage/results/ABLATION_AdaPatch/`.

## Citation

Bibliographic details are omitted from this blind-review copy. If you use this repository, please cite the AdaPatch paper once its publication details are available. If you use the SteelCC-Sensor dataset, please also cite its dataset release.

## License

The AdaPatch code is released under the MIT License (see `LICENSE`). Third-party comparison models are included for reproducibility and retain their original licenses and attributions; the bundled datasets remain subject to their original terms.

## Credits

This codebase builds on the APN framework and its PyOmniTS implementation. The comparison models are included from their respective public implementations for reproducibility. We thank the authors of these projects and the maintainers of the public datasets.
