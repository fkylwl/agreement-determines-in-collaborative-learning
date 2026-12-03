# When relative agreement determines task benefit in collaborative learning

Reproduction code and frozen experiment configurations for *When relative agreement determines task benefit in collaborative learning*.

## Repository layout

| Directory | Paper section / SI | Contents |
| :--- | :--- | :--- |
| `01_analytical_systems/` | Sections 2–3; SI S2–S5 | Exact delayed quadratic models, finite-population calculations, and enumeration checks (`verify_proposition1.py`–`verify_proposition4.py`). |
| `02_cifar10_experiments/` | Sections 4–6; SI S7–S8, S11, S14–S16 | Federated ResNet20-GN and TinyVGG-BN training, controlled common-mode pairs, history-directed shifts, equal-energy masking, natural crossings, finite-step learned-state validation, 120- and 600-round task-feedback selection, fixed-geometry rebasing, and single-choice retention. |
| `03_era5_experiments/` | Sections 4–5; SI S9, S12 | Two-layer GRU regional weather prediction paired audit, diagonal-preconditioner sign-preservation experiments, ERA5 download/preprocessing scripts, and region coordinate/split/scaler metadata. |
| `04_l96_enkf_experiments/` | Section 5; SI S13 | 40-variable Lorenz-96 (`F = 8`) stochastic ensemble Kalman filter observing-system simulation (self-contained; no external dataset required). |

## Environment setup

Python 3.10+ with PyTorch (`torch`, `torchvision`), `numpy`, `pandas`, `scipy`, and `pyyaml`:

```bash
pip install -r requirements.txt
```

## Quick reproduction commands

### 1. Analytical systems (SI S2–S5, CPU only, seconds)

```bash
cd 01_analytical_systems
for i in 1 2 3 4; do python3 verify_proposition${i}.py; done
```

### 2. Lorenz-96 – EnKF observing-system simulation (SI S13, CPU only, no external data)

```bash
cd 04_l96_enkf_experiments

# Quick smoke check
python3 scripts/run_l96_enkf.py --config configs/smoke.yaml --out results/smoke --workers 2 --clean-output

# Full 10-seed formal matrix (seeds 97001–97010, dense & alternating observations, dose 0.02)
python3 scripts/run_l96_enkf.py \
  --config configs/formal_holdout_healthy_portable.yaml \
  --out results/formal_holdout_healthy_portable \
  --workers 4 --clean-output

python3 scripts/analyze_l96_enkf.py \
  --result results/formal_holdout_healthy_portable \
  --out results/formal_holdout_healthy_portable/analysis
```

### 3. CIFAR-10 federated learning experiments (SI S7, S8, S11, S14–S16, GPU recommended)

CIFAR-10 is loaded via `torchvision` from `data/raw/` (configurable via `dataset.root` in each YAML file). The `*_portable.yaml` configs below reproduce the exact frozen formal parameter matrices without requiring local pre-freeze manifest files, while the original `*_frozen.yaml` files remain archived in `configs/`.

```bash
cd 02_cifar10_experiments

# S7.1 (Fig. 3A-B): Task-aligned common-mode pairs (ResNet20-GN; 10 seeds, dose 0.05, 1,200 pairs)
python3 scripts/run_common_mode_pairs.py \
  --config configs/cifar10_common_mode_holdout_portable.yaml \
  --out results/common_mode_task_aligned
python3 scripts/analyze_common_mode_pairs.py \
  --result results/common_mode_task_aligned \
  --out results/common_mode_task_aligned/analysis

# S7.2 (Fig. 3C): History-directed common-mode pairs (ResNet20-GN; 10 seeds 15001-15010, lags {4,8}, 5 doses 0.05-0.80, 6,000 pairs)
python3 scripts/run_common_mode_pairs.py \
  --config configs/cifar10_common_mode_history_portable.yaml \
  --out results/common_mode_history
python3 scripts/analyze_common_mode_pairs.py \
  --result results/common_mode_history \
  --out results/common_mode_history/analysis

# S8 (Fig. S1): Equal-energy randomized common-mode masking
python3 scripts/run_randomized_common_mode_masking.py \
  --config configs/randomized_masking_formal_holdout.yaml \
  --out results/randomized_masking
python3 scripts/analyze_randomized_common_mode_masking.py \
  --result results/randomized_masking \
  --out results/randomized_masking/analysis

# S11 (Figs. 2 & 4): Natural delay/server crossings & finite-step learned-state validation
python3 scripts/run_cifar.py \
  --config configs/cifar10_natural_reversal_prospective_holdout.yaml \
  --out results/natural_reversal
python3 scripts/analyze_natural_reversal_holdout.py \
  --result results/natural_reversal \
  --out results/natural_reversal/analysis
python3 scripts/run_learned_state_validation.py \
  --config configs/cifar10_learned_state_validation_formal_20260922.yaml \
  --out results/learned_state
python3 scripts/analyze_learned_state_validation_formal.py \
  --result results/learned_state \
  --out results/learned_state/analysis

# S14-A (Fig. 6): 120-round delay-attenuation selection (40 seeds; FedAvg, FedProx, FedAdam)
python3 scripts/run_fedavg_task_information_endpoint.py \
  --config configs/cifar10_fedavg_task_information_endpoint_portable.yaml \
  --out results/fedavg_120r --device cuda:0 --workers 2 --clean-output
python3 scripts/run_fedprox_task_information_endpoint.py \
  --config configs/cifar10_fedprox_task_information_endpoint_portable.yaml \
  --out results/fedprox_120r --device cuda:0 --workers 2 --clean-output
python3 scripts/run_task_information_endpoint.py \
  --config configs/cifar10_fedadam_task_information_endpoint_portable.yaml \
  --out results/fedadam_120r --device cuda:0 --workers 2 --clean-output
python3 scripts/analyze_task_information_endpoint.py --result results/fedavg_120r --out results/fedavg_120r/analysis
python3 scripts/analyze_fedprox_task_information_endpoint.py --result results/fedprox_120r --out results/fedprox_120r/analysis
python3 scripts/analyze_task_information_endpoint.py --result results/fedadam_120r --out results/fedadam_120r/analysis

# S14-B: 600-round information increment (FedAvg & FedAdam: collect dev trajectories -> fit G/GM/GMR -> formal holdout)
python3 scripts/run_information_increment.py \
  --config configs/cifar10_natural_information_development.yaml \
  --out results/info_inc_fedavg_dev
python3 scripts/fit_information_selectors.py \
  --development-result results/info_inc_fedavg_dev \
  --out results/info_inc_fedavg_models
python3 scripts/run_information_increment.py \
  --config configs/cifar10_information_increment_holdout_portable.yaml \
  --models results/info_inc_fedavg_models/models.json \
  --out results/info_inc_fedavg
python3 scripts/analyze_information_increment.py \
  --result results/info_inc_fedavg \
  --out results/info_inc_fedavg/analysis

python3 scripts/run_information_increment.py \
  --config configs/cifar10_fedadam_natural_information_development.yaml \
  --out results/info_inc_fedadam_dev
python3 scripts/fit_information_selectors.py \
  --development-result results/info_inc_fedadam_dev \
  --out results/info_inc_fedadam_models
python3 scripts/run_information_increment.py \
  --config configs/cifar10_fedadam_information_increment_holdout_portable.yaml \
  --models results/info_inc_fedadam_models/models.json \
  --out results/info_inc_fedadam
python3 scripts/analyze_information_increment.py \
  --result results/info_inc_fedadam \
  --out results/info_inc_fedadam/analysis

# S15: Fixed centered geometry rebasing gate
python3 scripts/run_operator_consistent_task_response.py \
  --config configs/cifar10_operator_consistent_task_response_safe_holdout_frozen.yaml \
  --out results/fixed_geometry
python3 scripts/analyze_operator_consistent_task_response.py \
  --result results/fixed_geometry \
  --out results/fixed_geometry/analysis

# S16: Prospective crossing occurrence & single-choice retention
python3 scripts/run_natural_crossing_prospective.py \
  --config configs/cifar10_natural_crossing_prospective_formal_portable.yaml \
  --out results/prospective
python3 scripts/analyze_natural_crossing_prospective.py \
  --result results/prospective \
  --out results/prospective/analysis
python3 scripts/run_natural_crossing_propagation.py \
  --config configs/cifar10_natural_crossing_propagation_formal_portable.yaml \
  --out results/propagation
python3 scripts/analyze_natural_crossing_propagation.py \
  --result results/propagation \
  --out results/propagation/analysis
```

### 4. ERA5 regional weather prediction & diagonal preconditioners (SI S9, S12)

Raw ERA5 reanalysis data are obtained from the Copernicus Climate Data Store (`preprocessing/download_era5_monthly.py`) and converted into regional patch arrays with `preprocessing/preprocess_era5_patches.py`. Region coordinate definitions, temporal splits, and the fitted scaler metadata are provided under `03_era5_experiments/era5_metadata/era5_patches_v2/`. Place prepared patch arrays under `03_era5_experiments/data/prepared/era5_patches_v2/` before running:

```bash
cd 03_era5_experiments

# S9: Paired same-observation audit (10 seeds, 3 scenarios, dose 0.05)
python3 era5_two_point/run_formal_holdout.py
python3 era5_two_point/analyze_s29_formal.py --result era5_two_point/results/formal_holdout

# S12: Diagonal-preconditioner sign-preservation checks (16,500 configuration-round pairs)
python3 era5_two_point/run_operator_channel_formal.py
python3 era5_two_point/run_operator_endtoend_formal.py
```

## External source datasets

CIFAR-10 and ERA5 source datasets are not redistributed in this repository and are available from their original providers.
