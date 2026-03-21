# PINN Training Workflow, Command Reference & Implementation Guide

> **Purpose.**  
> This is a practical reference for running, evaluating, and extending the
> Phase 1 PINN pipeline.  It explains every CLI flag, describes the complete
> training workflow step by step, and provides an expansion guide for
> future phases.  Read `PINN_PHASE1_DEEP_DIVE.md` first for the physics and
> mathematics background.

---

## Table of Contents

1. [Quick-Start: Five-Command Workflow](#1-quick-start)
2. [Project Layout](#2-project-layout)
3. [Config File Reference](#3-config-file)
4. [`run_pinn.py` — Full CLI Reference](#4-run_pinn-cli)
5. [Understanding the Auto-Named Checkpoint Directories](#5-checkpoint-naming)
6. [`evaluate_pinn.py` — Evaluation and Physical Tests](#6-evaluate)
7. [`suggest_experiments.py` — Bayesian Experiment Design](#7-suggest-experiments)
8. [Complete Training Scenarios with Example Commands](#8-scenarios)
9. [Reading and Interpreting Outputs](#9-outputs)
10. [Physical Verification Tests](#10-physical-tests)
11. [Dataset Preparation and the Condition Catalogue](#11-dataset)
12. [Synthetic Augmentation Deep-Dive](#12-synthetic-aug)
13. [Troubleshooting](#13-troubleshooting)
14. [Implementation & Expansion Guide](#14-expansion-guide)
15. [Bug History: What Broke, Why, and How It Was Fixed](#15-bug-history)

---

## 1. Quick-Start: Five-Command Workflow

```powershell
# Activate environment once per terminal session
conda activate pymapdl_env

# 1. Smoke-test run (fast: ~30 s, all data, stride=50)
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --stride 50 --n-epochs-adam 300 --n-epochs-lbfgs 50

# 2. Full production run with K frozen at the theoretical value
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --n-epochs-adam 3000 --n-epochs-lbfgs 1000 `
  --freeze-K --init-K 14.43 --w-thermo 5.0

# 3. Evaluate the resulting checkpoint
conda run -n pymapdl_env python -m extensions.pinn.evaluate_pinn `
  extensions\pinn\checkpoints\adam3000_lbfgs1000_h64_wt5.0_freezeK\pinn_checkpoint.pt

# 4. Bayesian experiment design (which Chaste condition to run next?)
conda run -n pymapdl_env python -m extensions.pinn.suggest_experiments `
  extensions\pinn\checkpoints\adam3000_lbfgs1000_h64_wt5.0_freezeK\pinn_checkpoint.pt

# 5. Export parameters to defaults_extended.yaml (happens automatically in step 2,
#    but can also be done without re-training)
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --export-only extensions\pinn\checkpoints\...\pinn_checkpoint.pt
```

---

## 2. Project Layout

```
D:\Projects\MAPDL\
├── extensions\
│   └── pinn\
│       ├── __init__.py
│       ├── run_pinn.py            ← top-level CLI entry point
│       ├── train_pinn.py          ← Adam + L-BFGS training loop
│       ├── pinn_model.py          ← model architecture
│       ├── physics_loss.py        ← loss functions
│       ├── dataset.py             ← VTU loading + corpus assembly
│       ├── vm_stress.py           ← NH virial stress calculator
│       ├── vtu_parser.py          ← VTK/VTU file reader
│       ├── evaluate_pinn.py       ← metrics + physical tests
│       ├── export_params.py       ← write fitted params to YAML
│       ├── synthetic_data.py      ← orthogonal-mode augmentation
│       ├── suggest_experiments.py ← Bayesian experiment design
│       ├── configs\
│       │   └── pinn_defaults.yaml ← default hyperparameters
│       └── cache\
│           └── corpus_all.csv     ← cached dataset (auto-created)
├── docs\
│   ├── PINN_PHASE1_DEEP_DIVE.md   ← physics/math/stats reference
│   └── PINN_TRAINING_WORKFLOW.md  ← this file
└── extensions\configs\
    └── defaults_extended.yaml     ← output: fitted params for MAPDL
```

---

## 3. Config File Reference

**Location:** `extensions/pinn/configs/pinn_defaults.yaml`

```yaml
data:
  root: "D:/New Downloads/a bunch of data (for chris)/..."
  # Which simulation sweep to use:
  #   adhesion       → 4 conditions (λ_cc sweep, normal prolif)
  #   proliferation  → 4 conditions (prolif sweep, λ_cc = 0.7)
  #   both           → 8 conditions
  #   all            → 9 conditions (includes base case)
  conditions: all

  # Sub-sampling stride: 1 = every frame, 10 = every 10th frame
  # Higher stride = faster but less data.  Use stride=10 for production.
  stride: 10

  # CSV cache path (leave blank to skip caching)
  cache_csv: "extensions/pinn/cache/corpus_all.csv"

model:
  n_hidden: 64     # encoder hidden layer width (try 32, 64, 128)
  init_K:   5.0    # initial guess for K_mod (use 14.43 with --freeze-K)
  init_g:   1.0    # initial guess for γ₀
  init_k:   0.5    # initial guess for κ₀
  init_lam: 0.5    # initial guess for Λ₀

training:
  n_epochs_adam:  5000   # Adam steps (phase 1)
  lr_adam:        1.0e-3 # Adam learning rate
  n_epochs_lbfgs: 500    # L-BFGS steps  (phase 2; each does ~20 inner evals)

  # Loss weights:
  w_data:   1.0   # data fidelity (always 1.0)
  w_eq_max: 0.1   # mechanical equilibrium (ramped from 0)
  w_thermo: 1.0   # thermodynamic admissibility penalty

  log_every: 200  # print progress every N Adam epochs
  device:    cpu  # cpu | cuda | mps

output:
  checkpoint_dir: "extensions/pinn/checkpoints"
  defaults_yaml:  "extensions/configs/defaults_extended.yaml"
```

**CLI overrides take precedence over YAML values.**  You never need to edit
the YAML directly; use the CLI flags described in §4.

---

## 4. `run_pinn.py` — Full CLI Reference

```
python -m extensions.pinn.run_pinn [OPTIONS]
```

### Data options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--stride N` | int | 10 | Load every N-th VTU frame.  Lower = more data but slower.  Use `--stride 1` for maximum data. |
| `--conditions STR` | str | `all` | Which Chaste sweep: `adhesion`, `proliferation`, `both`, `all`. |

### Training options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--n-epochs-adam N` | int | 5000 | Number of Adam optimiser steps. |
| `--n-epochs-lbfgs N` | int | 500 | Number of L-BFGS steps.  Each step performs up to 20 inner loss evaluations. |
| `--device STR` | str | `cpu` | Compute device: `cpu`, `cuda`, or `mps` (Apple Silicon). |
| `--val-condition-ids ID [ID ...]` | int list | highest | Condition IDs to hold out for validation.  E.g. `--val-condition-ids 1 5` holds out conditions 1 and 5. |

### Model options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--n-hidden N` | int | 64 | Encoder hidden layer width.  Larger = more capacity but slower and more prone to overfitting. |
| `--init-K X` | float | 5.0 | Initial guess for $K_\text{mod}$.  Use `14.43` when also using `--freeze-K`. |
| `--freeze-K` | flag | off | Freeze $K_\text{mod}$ at its `--init-K` value.  Only `γ₀, κ₀, Λ₀` are optimised.  **Recommended for most production runs.** |
| `--synthetic-aug` | flag | off | Augment training set with synthetic orthogonal-mode samples (see §12).  Helps identify $K_\text{mod}$ when `--freeze-K` is not used. |

### Loss options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--w-thermo X` | float | 1.0 | Thermodynamic admissibility penalty weight.  Increase to `5.0` or `10.0` if moduli become negative during training. |

### Other options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--run-tag STR` | str | auto | Override the auto-generated checkpoint subdirectory name. |
| `--export-only PATH` | str | — | Skip training; load checkpoint and export parameters to `defaults_extended.yaml`. |
| `--config PATH` | str | `pinn_defaults.yaml` | Path to an alternative YAML config. |

---

## 5. Understanding the Auto-Named Checkpoint Directories

Every run creates a uniquely named subdirectory under
`extensions/pinn/checkpoints/` so sequential runs never overwrite each other.

**Format:**
```
adam{A}_lbfgs{L}_h{H}_wt{W}[_val{IDs}][_freezeK][_synth]
```

**Examples:**

| Directory name | What it means |
|---------------|---------------|
| `adam5000_lbfgs500_h64_wt1.0` | 5000 Adam, 500 L-BFGS, 64 hidden, w_thermo=1.0 |
| `adam3000_lbfgs1000_h64_wt5.0_val5_freezeK` | 3000 Adam, 1000 L-BFGS, 64 hidden, w_thermo=5.0, held-out condition 5, K frozen |
| `adam5000_lbfgs500_h64_wt1.0_synth` | Same but with synthetic augmentation |

**Contents of each checkpoint directory:**

```
pinn_checkpoint.pt          ← PyTorch checkpoint (model + history)
pinn_report.txt             ← human-readable parameter summary
loss_curves.png             ← training/validation loss plot
suggested_experiments.txt   ← D-optimal ranking (if suggest_experiments run)
```

---

## 6. `evaluate_pinn.py` — Evaluation and Physical Tests

```
python -m extensions.pinn.evaluate_pinn  PATH/TO/pinn_checkpoint.pt
```

Or import from Python:
```python
from extensions.pinn.evaluate_pinn import run_evaluation
run_evaluation("extensions/pinn/checkpoints/.../pinn_checkpoint.pt",
               output_dir="extensions/pinn/evaluation")
```

**What it produces:**

| File | Contents |
|------|----------|
| `evaluation/loss_curves.png` | Adam + L-BFGS loss on log scale |
| `evaluation/parameter_convergence.png` | $K_\text{mod}, \gamma_0, \kappa_0, \Lambda_0$ vs epoch |
| `evaluation/stress_scatter.png` | Predicted vs actual $\sigma_{xx}, \sigma_{yy}, \sigma_{xy}$ |
| `evaluation/residual_distribution.png` | Error histograms + Q-Q plots |
| `evaluation/physical_tests.png` | Constitutive behaviour verification |
| `evaluation/metrics_report.txt` | R², RMSE, MAPE per stress component |

**Metrics explained:**

| Metric | Formula | Good value |
|--------|---------|-----------|
| $R^2$ | $1 - SS_\text{res}/SS_\text{tot}$ | $> 0.90$ |
| RMSE | $\sqrt{\text{MSE}}$ | As small as possible (in stress units) |
| MAPE | $\text{mean}(|e|/(|y| + \epsilon)) \times 100\%$ | $< 5\%$ |

---

## 7. `suggest_experiments.py` — Bayesian Experiment Design

```
python -m extensions.pinn.suggest_experiments  PATH/TO/pinn_checkpoint.pt
```

**What it does:**

1. Loads the checkpoint and extracts model weights.
2. Computes the Laplace posterior covariance over the 4 constitutive parameters
   using the Gauss–Newton Fisher information (see §10 in the deep-dive doc).
3. Prints the posterior uncertainty table.
4. Scores 79 candidate $(\Lambda_\text{cc}, \dot{n})$ conditions that haven't
   been simulated yet.
5. Ranks them by D-optimal information gain.
6. Saves the full ranking to `suggested_experiments.txt`.

**Example output:**
```
Posterior Uncertainty  (Laplace approximation)
Parameter     MAP (log)   MAP (phys)   2σ (log)
K_mod           2.667       14.40     ±0.0005
gamma0          0.910        2.48     ±1.440
kappa0         -0.332        0.72     ±19.948
Lambda0         0.552        0.55     ±0.024

Top 5 recommended next simulations:
Rank   λ_cc   prolif    D-score
1      2.000  4.000     0.0163
2      2.000  3.000     0.0129
```

**Interpreting the correlation matrix:**

- `log_g` and `log_k` correlation = −1.000: these two parameters are perfectly
  degenerate with the current data.  Running a high-$\Lambda_\text{cc}$
  condition will break this degeneracy.
- `log_K` ↔ `Lambda0` correlation = −0.95: bulk modulus and line-tension offset
  are anti-correlated (they both shift the mean stress).  Volumetric deformations
  ($J \neq 1$) will break this.

---

## 8. Complete Training Scenarios with Example Commands

### Scenario 1: Fast smoke-test (validate environment, ~30 s)

```powershell
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --stride 50 `
  --n-epochs-adam 300 `
  --n-epochs-lbfgs 50 `
  --conditions adhesion
```

Expected: loss decreases, no NaN/inf, checkpoint created.

---

### Scenario 2: Standard production run — recommended baseline

```powershell
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --n-epochs-adam 3000 `
  --n-epochs-lbfgs 1000 `
  --freeze-K `
  --init-K 14.43 `
  --w-thermo 5.0 `
  --val-condition-ids 5
```

- `--freeze-K`: pins $K_\text{mod} = 14.43$ (analytical value).
- `--init-K 14.43`: sets the frozen value.
- `--w-thermo 5.0`: stronger thermodynamic penalty stabilises training.
- `--val-condition-ids 5`: holds out the 0.75× proliferation condition.

---

### Scenario 3: Full 9-condition dataset, no freeze

```powershell
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --conditions all `
  --stride 5 `
  --n-epochs-adam 5000 `
  --n-epochs-lbfgs 1000 `
  --synthetic-aug `
  --w-thermo 2.0 `
  --init-K 10.0
```

Uses `--synthetic-aug` to provide volumetric training signal that the real data
lacks.  Slower ($\sim 15$ min with stride=5).

---

### Scenario 4: High-resolution adhesion sweep only

```powershell
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --conditions adhesion `
  --stride 1 `
  --n-epochs-adam 5000 `
  --n-epochs-lbfgs 500 `
  --freeze-K --init-K 14.43 `
  --val-condition-ids 2 `
  --n-hidden 128
```

`--stride 1`: every frame (maximum data quality).  
`--n-hidden 128`: larger encoder for richer feature interactions.  
`--val-condition-ids 2`: hold out λ_cc = 1.15 (most different from training).

---

### Scenario 5: Export parameters from existing checkpoint

```powershell
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --export-only `
  "extensions\pinn\checkpoints\adam3000_lbfgs1000_h64_wt5.0_val5_freezeK\pinn_checkpoint.pt"
```

Skips training entirely.  Updates `defaults_extended.yaml` with the fitted
parameters and prints a report.

---

### Scenario 6: Full Bayesian design loop

```powershell
# Step 1: Train
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --n-epochs-adam 3000 --n-epochs-lbfgs 1000 `
  --freeze-K --init-K 14.43 --w-thermo 5.0

# Step 2: Identify which condition to simulate next
conda run -n pymapdl_env python -m extensions.pinn.suggest_experiments `
  "extensions\pinn\checkpoints\adam3000_lbfgs1000_...\pinn_checkpoint.pt"

# Step 3: Run the suggested Chaste simulation (e.g. λ_cc = 2.0, prolif = 4.0)
#         [outside this pipeline — run Chaste with new parameters]

# Step 4: Add new data to the corpus and retrain
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --conditions all --n-epochs-adam 5000 --freeze-K --init-K 14.43
```

---

## 9. Reading and Interpreting Outputs

### 9.1 Loss curves

`loss_curves.png` shows two panels:

- **Panel 1 (Adam)**: `train_total`, `val_total`, `train_data_only` on log scale.
  - Good sign: train and val losses track each other (no overfitting).
  - Red flag: val loss diverges from train loss (suggests leakage or overfitting).
  
- **Panel 2 (L-BFGS)**: total loss per step on log scale.
  - Good sign: smooth monotonic decrease to $< 10^{-4}$.
  - Red flag: oscillation or plateau at $> 10^{-2}$.

### 9.2 Parameter convergence plot

`parameter_convergence.png` shows $K_\text{mod}, \gamma_0, \kappa_0, \Lambda_0$
vs Adam epoch, with a dashed horizontal line showing the final L-BFGS value.

- **Good**: parameters converge to stable plateau before epoch 3000.
- **Red flag**: parameter keeps drifting at epoch 3000 (need more epochs).
- **Red flag**: parameter oscillates wildly (learning rate too high, or
  identifiability problem — see Troubleshooting §13).

### 9.3 Stress scatter plots

`stress_scatter.png` shows predicted vs actual for $\sigma_{xx}, \sigma_{yy},
\sigma_{xy}$.

- Good: tight diagonal cluster, $R^2 > 0.90$.
- Red flag: systematic offset (bias from wrong $\Lambda_0$).
- Red flag: fan shape (heteroscedastic error, possibly unidentified parameter).

### 9.4 Parameter report (`pinn_report.txt`)

```
Fitted Constitutive Parameters (post-L-BFGS)
=============================================
  K_mod    :  14.4000   (frozen from init)
  gamma0   :   2.4843   [log = 0.9100]
  kappa0   :   0.7174   [log = -0.3321]
  Lambda0  :   0.5519

Analytical reference:
  K_mod_analytical = K_NH / (2 * sqrt(3) * A0) = 14.43

Validation R² (held-out condition 5):
  σ_xx    R² = 0.905
  σ_yy    R² = 0.911
  σ_xy    R² = 0.783
  mean R² = 0.866
```

The analytical reference value for $K_\text{mod}$ lets you immediately check
whether the PINN is recovering the correct bulk modulus.

---

## 10. Physical Verification Tests

The 7 physical tests in `evaluate_pinn.py::run_physical_tests()` are run
**directly on the constitutive module** (bypassing the encoder) so they test
the physics, not the encoder quality.

| Test | Input | Expected outcome | What it checks |
|------|-------|-----------------|----------------|
| T1: Isotropic | $J=1$, $\mathbf{M}=\tfrac{1}{2}\mathbf{I}$ | $\sigma_{xx}=\sigma_{yy}=\Lambda_0$, $\sigma_{xy}=0$ | Symmetry, line tension |
| T2: Compression | $J=0.8$, $\mathbf{M}=\tfrac{1}{2}\mathbf{I}$ | $\sigma_{xx}=\sigma_{yy}<\Lambda_0$ | $K_\text{mod}$ sign |
| T3: Expansion | $J=1.2$, $\mathbf{M}=\tfrac{1}{2}\mathbf{I}$ | $\sigma_{xx}=\sigma_{yy}>\Lambda_0$ | $K_\text{mod}$ magnitude |
| T4: Elongation | $J=1$, $M_{11}>M_{22}$ | $\sigma_{xx}>\sigma_{yy}$ | $\gamma_0, \kappa_0$ sign |
| T5: Shear | $J=1$, $M_{12}\neq 0$ | $\sigma_{xy}\neq 0$ | $\gamma_0$ off-diagonal |
| T6: Linearity | $J=1.1$ vs $J=1.2$ | $2\times(J-1)$ → $2\times\Delta\sigma$ | Linearity of volumetric term |
| T7: Symmetry | Swap $M_{11}\leftrightarrow M_{22}$ | $\sigma_{xx}\leftrightarrow\sigma_{yy}$ | Full tensor symmetry |

**All 7 tests should pass on every run.** If any fail:
- T1–T3 fail: $\Lambda_0$ or $K_\text{mod}$ has wrong sign (check log-space init).
- T4–T5 fail: $\gamma_0$ or $\kappa_0$ numerically zero (identifiability problem).
- T6 fails: non-linear over-fitting from huge $K_\text{mod}$ (use `--freeze-K`).
- T7 fails: encoder is not symmetry-preserving (should not happen with current architecture).

---

## 11. Dataset Preparation and the Condition Catalogue

### 11.1 Condition IDs

| ID | Label | $\Lambda_\text{cc}$ | $\dot{n}$ | Split |
|----|-------|---------------------|-----------|-------|
| 0 | 0.25_cc | 0.25 | 1.0 | Adhesion |
| 1 | 0.70_cc | 0.70 | 1.0 | Adhesion |
| 2 | 1.15_cc | 1.15 | 1.0 | Adhesion |
| 3 | cc_removed | 0.00 | 1.0 | Adhesion |
| 4 | 0.50x_prolif | 0.70 | 0.50 | Proliferation |
| 5 | 0.75x_prolif | 0.70 | 0.75 | Proliferation |
| 6 | 2.00x_prolif | 0.70 | 2.00 | Proliferation |
| 7 | prolif_removed | 0.70 | 0.00 | Proliferation |
| 8 | base | 0.70 | 1.0 | Base case |

Total samples with `stride=10`: ~412.

### 11.2 CSV cache

After the first run, the corpus is cached to
`extensions/pinn/cache/corpus_all.csv`.  Subsequent runs load from this
cache (much faster than re-parsing all VTU files).

To force re-parsing (e.g. after adding new conditions), delete the cache:
```powershell
Remove-Item extensions\pinn\cache\corpus_all.csv
```

### 11.3 Dataset schema

Each row in the DataFrame is one simulation frame:

```
condition_id  lambda_cc  prolif_rate  timestep  t_phys  t_norm
n_cells  mean_A  mean_q  M_11  M_12  M_22  anisotropy
J  sigma_xx  sigma_yy  sigma_xy
```

The PINN input features (`to_tensors()` default) are:
```
['J', 'M_11', 'M_12', 'M_22', 'mean_q', 't_norm', 'lambda_cc', 'prolif_rate']
```
i.e. 8 features.  The model architecture is built with `n_inputs=8` automatically.

---

## 12. Synthetic Augmentation Deep-Dive

### 12.1 When to use `--synthetic-aug`

Use it when you are **not** using `--freeze-K` and want the PINN to identify
$K_\text{mod}$ from data rather than fixing it analytically.

Signs that synthetic augmentation is needed:
- $K_\text{mod}$ converges to $< 5$ (far below the analytical 14.43)
- $K_\text{mod}$ oscillates and doesn't converge
- The parameter convergence plot shows $K_\text{mod}$ as a flat line (stuck
  at init value)

### 12.2 What synthetic samples look like

```python
from extensions.pinn.synthetic_data import make_augmentation_df
df = make_augmentation_df(n_volumetric=8, n_deviatoric=8, n_shear=6, n_mixed=8)
print(df.groupby('_aug_mode').size())
```

Output:
```
_aug_mode
deviatoric    8
mixed        16
shear        12
volumetric    8
dtype: int64
```

Total: ~44 synthetic rows, assigned `condition_id = 99`.

### 12.3 Modifying the augmentation parameters

```python
make_augmentation_df(
    n_volumetric  = 12,   # more J samples (default: 8)
    n_deviatoric  = 8,
    n_shear       = 6,
    n_mixed       = 8,
    K             = 14.43,  # use analytical K_mod (default)
    gamma         = 1.0,
    kappa         = 0.5,    # adjust if better estimate is available
    lam           = 0.55,
)
```

---

## 13. Troubleshooting

### NaN loss at epoch 1

**Cause:** Learning rate too high, or inputs not normalised.  
**Fix:** Check that `cache_csv` has valid data.  Add `--stride 50` for a fast
sanity check.  If the issue persists, lower `lr_adam` in the YAML to `5e-4`.

### All D-scores = -inf in suggest_experiments

This was a known bug (second-order Hessian instability) and is now fixed.  
If it reappears, it means the checkpoint has extreme parameter values.  Retrain
with `--freeze-K` and then re-run `suggest_experiments`.

### `K_mod` converges to wrong value

This is the identifiability problem.  Solutions (in order of preference):
1. `--freeze-K --init-K 14.43` (best for production)
2. `--synthetic-aug` (augments training data)
3. Both together (maximum stability)

### `kappa0` and `gamma0` have huge uncertainty (±19 in log)

This is expected: their correlation = −1.0 with the current data.  The
recommended fix is to run a Chaste simulation at $\Lambda_\text{cc} = 2.0$
(first suggestion from `suggest_experiments`).  This excites the $\kappa_0/\gamma_0$
contrast direction.

### Validation R² < 0.5

Possible causes:
1. Held-out condition is very different (e.g. `cc_removed` with $\Lambda=0$):
   try a different `--val-condition-ids`.
2. Not enough Adam epochs: try `--n-epochs-adam 5000`.
3. Encoder capacity too small: try `--n-hidden 128`.

### L-BFGS loss increases

L-BFGS can occasionally diverge if Adam left the model in a bad region.  
Fix: re-run with more Adam epochs (`--n-epochs-adam 5000`) so the starting
point for L-BFGS is better conditioned.

---

## 14. Implementation & Expansion Guide

### 14.1 Adding a new simulation condition

1. Run the new Chaste simulation with the desired $(\Lambda_\text{cc}, \dot{n})$.
2. Add an entry to `dataset.py`:
   ```python
   ADHESION_CONDITIONS.append(
       (9, 'new_condition', 2.0, 1.0, 'Cell Adhesion Results/new_condition_dir')
   )
   ```
3. Delete the CSV cache: `Remove-Item extensions\pinn\cache\corpus_all.csv`
4. Re-run training with `--conditions all`.

### 14.2 Adding a new input feature

1. Compute the feature in `vtu_parser.py::frame_summary()`.
2. Add it to the `return` dict in `dataset.py::_process_frame()`.
3. Add the column name to `input_cols` in `dataset.py::to_tensors()`.
4. The model `n_inputs` is inferred from `X.shape[1]` — it adjusts automatically.

### 14.3 Modifying the constitutive law

The physics module is in `pinn_model.py::NHConstitutiveModule.forward()`.

Example: add an active stress term $\boldsymbol{\sigma}_\text{act} = \zeta \mathbf{I}$
proportional to the proliferation rate:

```python
# In NHConstitutiveModule.__init__():
self.log_zeta = nn.Parameter(torch.tensor(math.log(0.01)))

# In forward() (add zeta term to p):
zeta = self.log_zeta.exp()
p = 2.0 * K * (J - 1.0) + lam + zeta * prolif_rate_feature
```

You'd also need to pass `prolif_rate` through the encoder's output, or add it
as a separate input to the constitutive module.

### 14.4 Phase 2: Data-Driven G Tensor

The next phase aims to identify the full **anisotropic stiffness tensor**
$\mathbb{G}$ (or $\mathbf{G}$ in Voigt notation) rather than the four scalar
moduli.  Planned approach:

1. **GP emulator**: fit $f: (\Lambda_\text{cc}, \dot{n}, t) \to (J, \mathbf{M})$
   to replace the heuristic probes in `suggest_experiments.py`.
   
2. **G-tensor PINN**: generalise `NHConstitutiveModule` to:
   $$
   \boldsymbol{\sigma} = \mathbb{G}(\mathbf{M}, J) : \boldsymbol{\varepsilon}
   $$
   where $\mathbb{G}$ is parametrised as a small MLP or a set of invariant
   polynomial basis functions.

3. **Sequential Bayesian updating**: after each new Chaste simulation, update
   the posterior and re-score candidates.

Key files to modify:
- `pinn_model.py`: add `GTensorModule` class.
- `physics_loss.py`: add objectivity/symmetry loss for $\mathbb{G}$.
- `suggest_experiments.py`: replace heuristic probes with GP predictions.

### 14.5 Switching to GPU training

```powershell
# Check CUDA availability
conda run -n pymapdl_env python -c "import torch; print(torch.cuda.is_available())"

# Train on GPU
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --device cuda `
  --n-epochs-adam 10000 `
  --freeze-K --init-K 14.43
```

With a modern GPU, training is ~10–50× faster than CPU, enabling much higher
epoch counts and larger hidden layers (`--n-hidden 256`).

### 14.6 Running multiple experiments in parallel

Each run creates a unique checkpoint directory (§5), so it is safe to run
multiple instances simultaneously:

```powershell
# Terminal 1: standard run
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --freeze-K --run-tag "freezeK_h64"

# Terminal 2: larger network
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --n-hidden 128 --run-tag "h128"

# Terminal 3: synthetic augmentation
conda run -n pymapdl_env python -m extensions.pinn.run_pinn `
  --synthetic-aug --run-tag "synth_aug"
```

Compare the resulting `pinn_report.txt` files to choose the best configuration.

### 14.7 Integrating new results into MAPDL

After a run, `defaults_extended.yaml` is automatically updated with:

```yaml
material:
  params:
    K_mod:   14.4000
    gamma0:  2.4843
    kappa0:  0.7174
    Lambda0: 0.5519
```

These values are read by `extensions/usermat_extended.F` via the MAPDL
material data table.  No manual editing required — just re-run the MAPDL
simulation after a new PINN training run.

---

---

## 15. Bug History: What Broke, Why, and How It Was Fixed

This section is a candid post-mortem of every significant bug encountered
during the Phase 1 implementation.  Each entry explains the root cause,
the approaches that were attempted (including those that failed), and the
background knowledge that diagnosed the issue.  The goal is to help you
recognise the same symptoms if they recur — in this project or any other.

---

### Bug 1 — `UnboundLocalError: y_np` when using `--synthetic-aug`

**File:** `train_pinn.py`  
**Symptom:**
```
UnboundLocalError: local variable 'y_np' referenced before assignment
```
Only triggered when running with `--synthetic-aug`.  Ran fine without it.

**Root cause: variable scoping after a code refactor**

The original training code had a single linear path:
```python
X_np, y_np, feat_names = to_tensors(df)
X_tr_np = X_np[train_idx]
y_tr_np = y_np[train_idx]     # y_np defined here
X_va_np = X_np[val_idx]
y_va = torch.tensor(y_np[val_idx], ...)   # ← y_np used again
```

When the `--synthetic-aug` branch was added, it created a separate code path
that defined `X_va_np` and `y_va_np` directly (from the split DataFrame), but
the line `y_va = torch.tensor(y_np[val_idx], ...)` was left in a shared section
below both branches.  In the augmentation path, `y_np` was never created, so
Python raised `UnboundLocalError` when it reached that line.

**Background: Python scoping rules**

Python uses **LEGB scoping** (Local → Enclosing → Global → Built-in).  Unlike
C/Java, Python does not have block scope — an `if/else` branch does not create
a new scope.  However, a variable only exists in the local scope if it has been
*assigned* in that scope.  If both branches of an `if/else` need to produce
a variable `y_va`, both branches must define it, or the assignment must happen
after the `if/else` using the common intermediate names.

**What was tried first (incorrect):** The instinct was to move the validation
tensor construction inside each branch.  However, this duplicated code and made
both branches longer without fixing the underlying design.

**Correct fix:** Rename the intermediate arrays so both branches produce the
same variable names (`X_tr_np, y_tr_np, X_va_np, y_va_np`), then the shared
tensor construction below reads from those names in both cases:

```python
# BEFORE (broken in aug path):
y_va = torch.tensor(y_np[val_idx], ...)   # y_np undefined in aug path

# AFTER (correct):
y_va = torch.tensor(y_va_np, ...)         # y_va_np defined in both branches
```

**Lesson:** When adding a new code path to a function that previously had only
one path, immediately audit every variable defined in the original path to
check whether the new path also defines it.  Python's `UnboundLocalError` is
always a scoping or ordering problem — never a typo.

---

### Bug 2 — Parameter convergence plot showed Adam-final values, not L-BFGS-final values

**File:** `train_pinn.py`, `evaluate_pinn.py`  
**Symptom:** The dashed "final value" line on the parameter convergence plot
was inconsistent with the values printed in `pinn_report.txt`.  The plot
appeared to show $K_\text{mod} \approx 3.1$ at the end of Adam, but the report
showed the correct post-L-BFGS value of $14.43$.  A user reading the plot
would incorrectly conclude that the parameters hadn't converged.

**Root cause: `param_log` not updated after L-BFGS phase**

The `param_log` dictionary accumulated $K_\text{mod}, \gamma_0, \kappa_0,
\Lambda_0$ only during the Adam loop (every `log_every` epochs).  L-BFGS ran
silently for up to 1,000 steps and then ended.  The plotting function drew
a dashed horizontal line using the *last entry in `param_log`*, which was
the state after Adam — not the state after L-BFGS.

The fix involved two changes:
1. In `train_pinn.py`: append one extra record to `param_log` after the
   L-BFGS loop finishes, representing the true final state.
2. In `evaluate_pinn.py`: pass the `final_params` dict from the checkpoint's
   `param_summary` to the plot function, so the dashed line reflects the
   post-L-BFGS values regardless of what `param_log` says.

**Background: the Adam-to-L-BFGS handoff**

Adam is an iterative gradient descent method — it tracks a running history of
gradients and squared gradients (`m` and `v` moments) and makes incremental
steps.  L-BFGS is a quasi-Newton method that does large, curvature-aware steps.
A single L-BFGS step can move a parameter by an order of magnitude compared
with a single Adam step.  It is therefore entirely normal for the final
L-BFGS values to be very different from the end-of-Adam values, and the
convergence plot must show both clearly.

**Lesson:** When a training pipeline has multiple phases that each modify the
model, every phase must update the shared logging state.  Logging only in
Phase 1 gives a misleading picture.  A good rule of thumb: always log the
model state immediately before and after any phase transition.

---

### Bug 3 — Sequential runs silently overwrote each other's checkpoints

**File:** `run_pinn.py`  
**Symptom:** After running two experiments back-to-back (e.g. with different
`--n-hidden` values), the second run's `pinn_checkpoint.pt` and
`loss_curves.png` replaced the first run's files.  Both runs had effectively
the same output directory: `extensions/pinn/checkpoints/`.

**Root cause: static output directory with no disambiguation**

The original code wrote all outputs to the same directory regardless of
hyperparameters.  Two runs with different settings produced indistinguishable
checkpoint paths.

**Fix: auto-generated descriptive subdirectory names**

The run tag is built from the hyperparameters that most affect the result:
```python
parts = [
    f'adam{n_epochs_adam}',
    f'lbfgs{n_epochs_lbfgs}',
    f'h{n_hidden}',
    f'wt{w_thermo}',
]
if val_ids:      parts.append('val' + '-'.join(str(v) for v in val_ids))
if freeze_K:     parts.append('freezeK')
if synthetic_aug: parts.append('synth')
run_tag = '_'.join(parts)
```

This produces names like `adam3000_lbfgs1000_h64_wt5.0_val5_freezeK`, which
is unique for each distinct configuration and human-readable.  A `--run-tag`
override is provided for custom names.

**Background: experiment tracking**

This is a common problem in ML experimentation.  Professional solutions include
MLflow, Weights & Biases, and DVC.  For a small research codebase the
descriptive-name approach is an effective lightweight alternative, as long as
the naming scheme covers all the hyperparameters that meaningfully change
the result.  If two runs produce the same tag, they are genuinely equivalent
and overwriting is acceptable.

**Lesson:** Never hard-code the output directory in a script that is meant to
be run multiple times with different settings.  Encode the settings in the path.

---

### Bug 4 — NaN in the posterior uncertainty table (`suggest_experiments.py`)

**File:** `suggest_experiments.py :: compute_laplace_posterior()`  
**Symptom:**
```
RuntimeWarning: invalid value encountered in sqrt
Parameter correlation matrix:
   log_K    1.000   nan    nan  -0.950
   log_g      nan   nan    nan     nan   ← entire rows NaN
   log_k      nan   nan    nan     nan
```
The `gamma0` and `kappa0` rows were entirely `nan`.  The `±` uncertainty
column showed `±0.0000` for those parameters.

**Root cause: second-order autograd Hessian is numerically ill-conditioned**

The original `compute_laplace_posterior` computed the Hessian of the negative
log-likelihood by differentiating the gradient a second time:

```python
# Original (broken) approach:
nll = 0.5 * (residuals ** 2).sum() / noise_std**2
grad_nll = torch.autograd.grad(nll, params, create_graph=True)
H = torch.zeros(4, 4)
for i, g_i in enumerate(grad_nll):
    g2 = torch.autograd.grad(g_i.sum(), params, retain_graph=True)
    for j, g2_ij in enumerate(g2):
        H[i, j] = g2_ij.sum()
```

The problem: the parameters `log_g` and `log_k` are extremely sensitive — the
constitutive law changes rapidly with respect to small changes in these
parameters in the region where $J \approx 1$.  The diagonal entries $H_{11}$
and $H_{22}$ (for `log_g`, `log_k`) were many orders of magnitude larger than
$H_{00}$ (for `log_K`, which has near-zero sensitivity when $J \approx 1$).

This extreme conditioning ratio caused `torch.linalg.inv(H)` to produce tiny
negative diagonal entries in the output (e.g. $-10^{-7}$) due to
floating-point rounding.  When the code then computed `sqrt(cov[i,i])` to get
the standard deviation, it silently produced `nan` (square root of a negative number).

**What was tried first (incorrect):**  
Adding a pseudo-inverse fallback:
```python
try:
    cov = torch.linalg.inv(H_posterior).numpy()
except torch.linalg.LinAlgError:
    cov = np.linalg.pinv(H_posterior.numpy())   # ← still produced NaN
```
This didn't help because the matrix was not truly singular — it just had
negative diagonal entries from rounding, and `pinv` doesn't fix signed
numerical errors either.

**The correct fix: Gauss–Newton Fisher information**

The full Hessian of the NLL can be decomposed as:

$$
\mathbf{H} = \underbrace{\mathbf{J}^T \mathbf{J}/\sigma^2}_{\text{Gauss-Newton (PSD)}}
\;+\; \underbrace{\sum_n r_n \nabla^2_\theta \hat{\sigma}_n}_{\text{second-order term (indefinite)}}
$$

The second term (residual × second derivative) is what causes the negative
diagonal.  Dropping it gives the **Gauss–Newton approximation**, which is
**always positive semi-definite** because it is a sum of outer products
$\mathbf{g}\mathbf{g}^T \succeq 0$:

```python
F = np.zeros((4, 4))
for n in range(N):
    for c in range(3):
        grads = torch.autograd.grad(sigma_pred[n, c], params, ...)
        g = np.array([float(gr) for gr in grads])
        F += np.outer(g, g) / noise_std**2
```

**Eigenvalue-clamped inversion:**

Even with a PSD matrix, numerical inversion via `np.linalg.inv` can produce
slightly negative eigenvalues from floating-point cancellation.  The correct
approach is to use the eigendecomposition and clamp eigenvalues before
inverting:

```python
eigenvals, eigenvecs = np.linalg.eigh(H_posterior)   # eigh: symmetric solver
eigenvals = np.maximum(eigenvals, 1e-8)               # clamp near-zero modes
cov = eigenvecs @ np.diag(1.0 / eigenvals) @ eigenvecs.T
```

`np.linalg.eigh` (not `eig`) is used because it assumes symmetry and
returns real eigenvalues, which is necessary here.

**Background: why the Gauss–Newton approximation is standard practice**

In nonlinear least squares (Nocedal & Wright, *Numerical Optimization*, Ch. 10),
the Gauss–Newton method was developed precisely because the full Hessian is
expensive and numerically problematic near the solution.  Near convergence,
residuals $r_n$ are small, so the second-order term is small and dropping it
introduces negligible error.  Virtually all practical nonlinear least squares
solvers (scipy.optimize.curve_fit, MATLAB's lsqnonlin, etc.) use the
Gauss–Newton Hessian internally.  Applying this to the Laplace posterior is
the "observed Fisher information" formulation (as opposed to the "expected
Fisher information").

**Lesson:** Never invert a matrix with `inv()` without first checking its
condition number.  For covariance matrices in particular, always use
eigendecomposition + clamping.  Second-order autograd is expensive and
numerically fragile; the Gauss–Newton first-order approximation is both
cheaper and more stable.

---

### Bug 5 — All D-optimal scores equal `-inf` (`suggest_experiments.py`)

**File:** `suggest_experiments.py :: d_optimal_score()` and  
`suggest_experiments.py :: run_experiment_design()`  
**Symptom:**
```
Rank  λ_cc    prolif    D-score
1     0.000   0.000      -inf
2     0.100   0.000      -inf
...   (all -inf)
```
Every candidate condition scored $-\infty$, making the ranking completely
useless.

**Root cause: two compounding issues**

**Issue A — `H_current` was reconstructed from a numerically singular `cov`:**

```python
# Original (broken):
H_current = np.linalg.inv(cov + 1e-8 * np.eye(4))
```

The regularisation `1e-8 * I` was far too small.  The covariance from Bug 4
had diagonal entries that spanned many orders of magnitude — `cov[0,0]` (for
`log_K`, which was frozen) was essentially zero ($10^{-7}$), while `cov[2,2]`
(for `kappa0`) was enormous ($400$).  Adding $10^{-8}$ to a near-zero diagonal
entry does not help — the matrix remains ill-conditioned, and `inv()` returned
a result with condition number $\sim 10^{12}$.

**Issue B — `np.linalg.slogdet` returned `sign = 0` for a near-singular matrix:**

The D-score formula uses the log-determinant:
```python
sign1, ld1 = np.linalg.slogdet(H_new)
sign0, ld0 = np.linalg.slogdet(H_current)
if sign1 <= 0 or sign0 <= 0:
    return -np.inf      # ← triggered for all candidates
```

`slogdet` returns `(sign, logdet)` where `sign = +1, 0, or -1`.  For a
positive-definite matrix it should always be $+1$.  But because `H_current`
was assembled from a numerically corrupt inversion (Issue A), it was not truly
PD — it had near-zero or slightly negative eigenvalues, making `sign = 0`
(numerically singular determinant).  Every single candidate hit the `-inf`
guard.

Note: using `slogdet` instead of `det` then `log` is the *correct numerical
approach* — `det` underflows to zero for large matrices, making `log(det)` 
$= -\infty$ anyway.  The problem here was not the formula but the upstream
matrix.

**Fix: eigenvalue-clamped reconstruction of `H_current`**

```python
# Correct: rebuild H_current from the covariance via eigendecomposition
eigenvals, eigenvecs = np.linalg.eigh(cov)
eigenvals  = np.maximum(eigenvals, 1e-8)
H_current  = eigenvecs @ np.diag(1.0 / eigenvals) @ eigenvecs.T
```

And in `d_optimal_score`, add a small diagonal ridge before calling `slogdet`
to ensure strict positive-definiteness even if the accumulated Fisher
information is rank-deficient:

```python
R  = 1e-6 * np.eye(n)
sign1, ld1 = np.linalg.slogdet(H_new + R)
sign0, ld0 = np.linalg.slogdet(H_old + R)
```

**Background: `slogdet` and why log-determinants are numerically delicate**

For an $n \times n$ matrix, $\det(\mathbf{A})$ is a sum of $n!$ products of
entries — it grows or shrinks exponentially with $n$.  For $n = 4$ this is not
an issue, but the same principle applies: log-determinants are sensitive to
near-zero eigenvalues.  The `slogdet` decomposition returns the sign and
log-magnitude separately, which avoids overflow/underflow, but it cannot fix
an upstream matrix that is not genuinely positive-definite.  Always ensure
your matrix is PD (or near-PD with a known minimum eigenvalue) before taking
its log-determinant.

**Lesson:** The patterns "all scores are `-inf`" and "sign = 0 from slogdet"
always indicate an upstream matrix that is not positive-definite.  Trace
backwards through every matrix inversion in the pipeline and verify each result
is PD (e.g. check `np.linalg.eigvalsh(M).min() > 0`).  Never add a tiny
diagonal regularisation and assume it is sufficient — if `min_eigenvalue` is
$10^{-9}$ and you add $10^{-12}$, the matrix is still singular to all practical
purposes.

---

### Summary Table

| # | Bug | File | Root cause | Fix applied |
|---|-----|------|-----------|------------|
| 1 | `UnboundLocalError: y_np` | `train_pinn.py` | New code path didn't define `y_np`; shared code below used it | Rename array to `y_va_np`, defined in both branches |
| 2 | Convergence plot shows wrong final values | `train_pinn.py`, `evaluate_pinn.py` | `param_log` not appended after L-BFGS phase | Append post-L-BFGS entry to `param_log`; pass `final_params` to plot function |
| 3 | Sequential runs overwrite each other | `run_pinn.py` | Static output directory | Auto-generate checkpoint subdirectory from hyperparameter values |
| 4 | NaN correlation matrix, ±0.0000 uncertainty | `suggest_experiments.py` | Second-order autograd Hessian produces negative diagonal from ill-conditioning | Replace with Gauss–Newton $\mathbf{J}^T\mathbf{J}/\sigma^2$ + eigenvalue-clamped inversion |
| 5 | All D-scores = -inf | `suggest_experiments.py` | `H_current` from corrupt `cov` inversion; `slogdet` returns `sign=0` | Eigenvalue-clamped reconstruction of `H_current`; add diagonal ridge before `slogdet` |

---

*Document written March 2026 | Phase 1 PINN pipeline | D:\Projects\MAPDL*
