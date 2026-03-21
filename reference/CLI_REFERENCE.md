# CLI_REFERENCE.md — Command-Line Reference & Quick-Start Guide

> Every runnable script, its parameters, pass/fail criteria, and key outputs.
> All commands assume `conda activate pymapdl_env` and `cd d:\Projects\MAPDL`.

---

## Table of Contents

- [Intended Workflow](#intended-workflow)
0. [Single One-Off Runs](#0-single-one-off-runs)
1. [Individual Stage Tests](#1-individual-stage-tests)
2. [Compilation Scripts](#2-compilation-scripts)
3. [Sweep Scripts](#3-sweep-scripts)
4. [Batch Runner](#4-batch-runner)
5. [Environment Variables](#5-environment-variables)
6. [Output Directory Layout](#6-output-directory-layout)

---

## Intended Workflow

This section describes the recommended command sequence for the three most
common tasks: **first-time setup**, **exploring the current model**, and
**testing a new material model or loading condition**.

---

### Workflow 1 — First-time setup (run once per machine)

Verify the environment, compile the extended DLL, and confirm all 7 stages pass.

```powershell
# 1. Activate the conda environment
conda activate pymapdl_env
cd D:\Projects\MAPDL

# 2. Compile the extended USERMAT DLL
python extensions/compile_extended.py
#    Expected: "PASS  DLL exists: ... (XXXX KB)"

# 3. Run the full validation suite
python run_batch.py
#    Expected: all 7 stages print PASS
```

If any stage fails at step 3, run it individually to see the full error output
(e.g. `python tests/stage3_kappa.py`).  See §1 for per-stage pass criteria.

---

### Workflow 2 — Explore and visualise the current model

Use this sequence when you want to understand the current model's behaviour
before making any changes.

```powershell
# Step A — Quick single-run to see displacement output
#   Edit K_mod / kappa0 / gamma0 inline and check the printed result dict.
python run_one_extended.py          # see §0 for the script template

# Step B — Run the K × κ₀ phase-boundary sweep to see where your parameter
#           combination sits on the heatmap.
python extensions/run_sweep_kappa.py
#   Outputs:
#     results/sweep_kappa/sweep_kappa_results.csv
#     results/sweep_kappa/sweep_kappa_heatmap.png   ← open this first

# Step C — Run the full validation suite to confirm nothing is broken.
python run_batch.py
```

**Reading the heatmap:**
- Green (PHYSICAL) — your parameter set is in the biologically plausible zone.
- Orange (SOFT_SHEAR) — bulk stiffness K dominates; shear modes are very soft.
- Blue (STIFF_SHEAR) — shear stiffness dominates; unrealistic for most epithelia.
- Red (DIVERGED) — the solver did not converge; K or κ₀ is likely out of range.
- The dashed diagonal line is the analytical boundary $K_{\text{crit}} = 2\gamma_0 + \kappa_0$.

**To visualise stress relaxation behaviour** (how fast M_ij re-orients after a
step deformation):

```powershell
# Run the relaxation preset — produces an animated GIF
python tests/stage4_relax.py
#   GIF: results/stage4_relax_Dr05/animation_displacement_norm.gif
#   Increase D_r in relaxation.yaml to speed up relaxation.
```

**To visualise cyclic/oscillatory rheology:**

```powershell
python tests/stage5_cyclic.py
#   GIF: results/stage5_cyclic/animation_displacement_x.gif
#   Adjust freq and n_cycles in extensions/configs/cyclic_shear.yaml.
```

---

### Workflow 3 — Test a new material model or loading condition

Follow this sequence whenever you change Fortran physics, add a new property,
or introduce a new boundary condition type.  Each step is a checkpoint;
do not proceed to the next if the current step fails.

```
Step 1 — Edit the Fortran and/or config
    extensions/usermat_extended.F      ← physics changes
    extensions/configs/defaults_extended.yaml  ← new params / nparams bump
    extensions/boundary_extended.py    ← new BC type (if applicable)

Step 2 — Recompile
    python extensions/compile_extended.py
    # Must print: PASS  DLL exists ...
    # If LNK2005 error: run compile_extended.py --restore then retry.

Step 3 — Backward-compatibility check
    python tests/stage2_compat.py
    # All new params must default to zero / neutral value.
    # Any diff > 1e-8 means a code path is active when it should not be.

Step 4 — Targeted new-feature test
    python tests/stage3_kappa.py   ← if you changed kappa0 logic
    python tests/stage4_relax.py   ← if you changed D_r / M_ij logic
    python tests/stage6_wound.py   ← if you changed lambda_decay / coords
    # Or run your own one-off script (see §0) to check the new behaviour.

Step 5 — Full suite regression check
    python run_batch.py
    # All 7 stages must still PASS.

Step 6 — Sweep to map the new parameter's effect on the phase boundary
    python extensions/run_sweep_kappa.py
    # Compare new heatmap to the previous one — PHYSICAL zone should not
    # have shrunk unexpectedly.
```

**Shortcut for quick iteration (steps 2 + 3 only):**
```powershell
python extensions/compile_extended.py ; python tests/stage2_compat.py
```
This is the fastest sanity check after a small Fortran edit.

**To revert to the original DLL at any time:**
```powershell
python extensions/compile_extended.py --restore
python -m mapdl_toolbox.compiler     # rebuild the base (non-extended) DLL
```

For the full step-by-step guide to adding new features, see
`reference/EXTENSION_GUIDE.md`.

---

## 0  Single One-Off Runs

Use these patterns when you want to run a single simulation outside of the
formal test suite — for example, to try a new parameter value, debug a config,
or quickly compare behaviour between the base and extended models.

---

### Base model vs Extended model — what is the difference?

| | Base model | Extended model |
|---|---|---|
| **Runner** | `mapdl_toolbox/runner.py` → `run_test(cfg)` | `extensions/runner_extended.py` → `run_test_extended(cfg)` |
| **Config loader** | `mapdl_toolbox/config.py` → `load_config(path)` | `extensions/runner_extended.py` → `load_config_extended(path)` |
| **YAML defaults** | `configs/defaults.yaml` (4 material params) | `extensions/configs/defaults_extended.yaml` (7 material params) |
| **Fortran DLL** | Original `usermat.F` compiled by `mapdl_toolbox/compiler.py` | Extended `usermat_extended.F` spliced in by `compile_extended.py` |
| **Material params** | `K_mod`, `A0`, `gamma0`, `Lambda0` | + `kappa0`, `D_r`, `lambda_decay` |
| **State variables** | None (nstatev = 0) | `M_11`, `M_12`, `M_22` (cell-shape tensor) |
| **Solver modes** | static only | static \| relaxation \| cyclic |
| **BC types** | shear | shear \| cyclic \| wound_healing (and custom) |
| **When to use** | Baseline Neo–Hookean-style behaviour, no perimeter stiffness or relaxation | Any run involving κ₀, stress relaxation, cyclic loading, or spatial contractility gradients |

> **Rule of thumb:** if your YAML needs `kappa0`, `D_r`, `lambda_decay`, or a
> non-static solver mode, you are in the **extended** model.  Otherwise either
> model works; prefer the base model for simplicity.

---

### One-off run — Base model

The shortest path to a single base-model shear run is a small Python script:

```python
# run_one_base.py  (save anywhere under d:\Projects\MAPDL)
import sys
from pathlib import Path
ROOT = Path("d:/Projects/MAPDL")
sys.path.insert(0, str(ROOT))

from mapdl_toolbox.config import load_config
from mapdl_toolbox.runner import run_test

cfg = load_config(ROOT / "configs" / "4x4_shear.yaml")

# Override any parameters inline
cfg["material"]["params"]["K_mod"]  = 2.0
cfg["material"]["params"]["gamma0"] = 0.5
cfg["name"] = "my_base_run"
cfg["output"]["results_dir"] = "results/my_base_run"

result = run_test(cfg)
print(result)
```

Run it:
```
python run_one_base.py
```

**Available config keys** (from `configs/4x4_shear.yaml` / `configs/defaults.yaml`):

| Key | Default | Description |
|-----|---------|-------------|
| `material.params.K_mod` | 1.0 | Bulk area stiffness |
| `material.params.A0` | 1.0 | Preferred cell area |
| `material.params.gamma0` | 0.5 | Junction-tension coefficient |
| `material.params.Lambda0` | 0.1 | Active line tension |
| `mesh.nx` / `mesh.ny` | 4 / 4 | Number of cells in x / y |
| `boundary_conditions.magnitude` | 0.3 | Prescribed shear displacement |
| `solver.nsubsteps` | 10 | Number of load substeps |

---

### One-off run — Extended model (shear patch test)

Use `load_config_extended` + `run_test_extended`.  The config loader
deep-merges your YAML on top of `defaults_extended.yaml`, so you only need
to specify what changes.

```python
# run_one_extended.py
import sys, copy
from pathlib import Path
ROOT = Path("d:/Projects/MAPDL")
sys.path.insert(0, str(ROOT))

import os
os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

# Start from the 4×4 shear base config and override inline
cfg = load_config_extended(ROOT / "extensions" / "configs" / "4x4_shear_extended.yaml")

cfg["material"]["params"]["K_mod"]  = 1.5
cfg["material"]["params"]["kappa0"] = 0.1    # perimeter stiffness (base model has no kappa0)
cfg["material"]["params"]["D_r"]    = 0.0    # 0 = purely elastic; >0 enables relaxation
cfg["name"] = "my_extended_run"
cfg["output"]["results_dir"] = "results/my_extended_run"

result = run_test_extended(cfg)
print(result)
```

Run it:
```
python run_one_extended.py
```

**Extended-only config keys** (on top of the base keys above):

| Key | Default | Description |
|-----|---------|-------------|
| `material.params.kappa0` | 0.02 | Perimeter stiffness — adds deviatoric stress |
| `material.params.D_r` | 0.0 | Relaxation rate — 0 = elastic, >0 = viscoelastic |
| `material.params.lambda_decay` | 0.0 | Gaussian spatial decay of `Lambda0` from origin |
| `material.nstatev` | 3 | State variables for cell-shape tensor (do not change) |
| `solver.mode` | `"static"` | `static` \| `relaxation` \| `cyclic` |
| `boundary_conditions.freq` | 1.0 | Oscillation frequency (cyclic mode only) |
| `boundary_conditions.n_cycles` | 3 | Number of full cycles (cyclic mode only) |
| `output.animations` | `null` | `null` = auto, `true` = force GIF, `false` = suppress |

> **Prerequisite:** the extended DLL must already be compiled.  Run
> `python extensions/compile_extended.py` (Stage 1) before the first
> extended-model run in any new session.

---

### Quick inline parameter comparison

To compare two values of a single parameter without writing a full stage script:

```python
# compare_kappa.py — compare kappa0=0 vs kappa0=0.2
import sys, copy
from pathlib import Path
ROOT = Path("d:/Projects/MAPDL")
sys.path.insert(0, str(ROOT))
import os; os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

base = load_config_extended(ROOT / "extensions" / "configs" / "4x4_shear_extended.yaml")

for kappa in [0.0, 0.2]:
    cfg = copy.deepcopy(base)
    cfg["material"]["params"]["kappa0"] = kappa
    cfg["name"] = f"cmp_kappa{kappa}"
    cfg["output"]["results_dir"] = f"results/cmp_kappa{kappa}"
    r = run_test_extended(cfg)
    print(f"kappa0={kappa:4.2f}  max_ux={r['max_displacement_x']:.6g}  "
          f"max_uy={r['max_displacement_y']:.6g}  norm={r['max_displacement_norm']:.6g}")
```

---

## 1  Individual Stage Tests

Run any stage in isolation.  Each script is self-contained and prints
`PASS` or `FAIL` with details.

---

### Stage 1 — Compile Extended DLL

```
python tests/stage1_compile.py
```

**What it does:** Patches `usermat.F` with the extended epithelial deck
(`extensions/usermat_extended.F`) and compiles the ANSYS USERMAT DLL via
`ANSUSERSHARED.BAT`.

**Parameters:** None (source path is auto-detected from the ANSYS installation).

**Pass criterion:**
- DLL file exists in the ANSYS custom directory.
- DLL size > 0 bytes.

**Key output:**
```
PASS  DLL exists: D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.dll  (1234 KB)
```

**Common failures:**
| Error | Cause | Fix |
|-------|-------|-----|
| `LNK2005 "usermat" already defined` | Stale backup `.F` in ANSYS dir | Delete `usermat_base_backup.F` from winx64 dir |
| `DLL not found at ...` | Build script did not run | Check `ANSUSERSHARED.BAT` path in `configs/build.yaml` |

---

### Stage 2 — Backward Compatibility

```
python tests/stage2_compat.py
```

**What it does:** Runs the base 4×4 shear patch test twice — once with the
original model, once with the extended model at `kappa0=D_r=lambda_decay=0`.
Compares three displacement quantities.

**Pass criterion:** All three quantities match to within `1e-8`.

**Quantities checked:**

| Key | Meaning |
|-----|---------|
| `max_displacement_x` | Peak horizontal displacement under shear BC |
| `min_displacement_y` | Maximum inward lateral displacement |
| `max_displacement_y` | Maximum outward lateral displacement |

**Key output:**
```
  PASS  max_displacement_x          base=0.3000000000  ext=0.3000000000  diff=0.00e+00
  PASS  min_displacement_y          base=-0.00843...   ext=-0.00843...   diff=1.2e-15
  PASS  max_displacement_y          base=0.00843...    ext=0.00843...    diff=1.2e-15
OVERALL: PASS — extended model is backward-compatible
```

---

### Stage 3 — κ₀ (Perimeter Stiffness) Effect

```
python tests/stage3_kappa.py
```

**What it does:** Runs two shear patch tests comparing `kappa0=0` vs `kappa0=0.1`.
A non-zero κ₀ adds a deviatoric perimeter-stiffness term that produces a
Poynting-like lateral displacement difference.

**Config base:** `extensions/configs/4x4_shear_extended.yaml`

**Pass criterion:** At least one displacement quantity differs by `> 1e-6`
between the two runs.

**Quantities checked:** `max_displacement_x`, `min_displacement_y`,
`max_displacement_y`, `max_displacement_norm`

**Key output:**
```
  DIFF  max_displacement_y          k=0: -0.00843  k=0.1: -0.00891  diff=4.8e-04
OVERALL: PASS — kappa0 is affecting the solution
```

**If FAIL:** Check that `prop(5)` is being read in the Fortran routine (not
`prop(4)` — verify parameter ordering in `material.py`).

---

### Stage 4 — Stress Relaxation

```
python tests/stage4_relax.py
```

**What it does:** Two sub-tests using `extensions/configs/relaxation.yaml`:

- **4a** — Elastic run (`D_r=0`): verifies convergence to prescribed displacement.
- **4b** — Viscoelastic run (`D_r=0.5`): verifies convergence + GIF animation produced.

**Config base:** `extensions/configs/relaxation.yaml`

**Pass criteria:**
- 4a: `abs(max_displacement_x - magnitude) < magnitude * 0.05` (within 5 %)
- 4b: Same convergence check AND `results/stage4_relax_Dr05/animation_displacement_norm.gif` exists and is > 1 KB.

**Key output:**
```
  PASS  elastic max_ux=0.300000  (expected ~0.3)
  PASS  viscoelastic max_ux=0.300000  (expected ~0.3)
  PASS  GIF exists: results/stage4_relax_Dr05/animation_displacement_norm.gif  (87 KB)
OVERALL: PASS
```

**If GIF missing:** Pillow not installed — run `pip install Pillow`.

---

### Stage 5 — Cyclic Shear Rheology

```
python tests/stage5_cyclic.py
```

**What it does:** Applies `n_cycles` full sinusoidal cycles of shear via an
ANSYS TABLE boundary condition (`UX = mag * sin(2π * freq * t)`).
At the end of an integer number of cycles sin returns to zero.

**Config base:** `extensions/configs/cyclic_shear.yaml`

**Key parameters (in cyclic_shear.yaml):**

| Key | Default | Meaning |
|-----|---------|---------|
| `boundary_conditions.magnitude` | 0.3 | Peak shear amplitude |
| `boundary_conditions.freq` | 1.0 | Oscillation frequency (Hz or model units) |
| `boundary_conditions.n_cycles` | 3 | Number of full cycles |

**Pass criteria:**
- `abs(final max_ux) < magnitude * 0.05` (returns near zero at end of cycle)
- `results/stage5_cyclic/animation_displacement_x.gif` exists and is > 1 KB

**Key output:**
```
  PASS  final max_ux=0.000123  (expected ~0, amplitude=0.3)
  PASS  GIF exists: results/stage5_cyclic/animation_displacement_x.gif  (142 KB)
OVERALL: PASS
```

---

### Stage 6 — Wound Healing (Spatial Contractility Gradient)

```
python tests/stage6_wound.py
```

**What it does:** Compares two runs with `lambda_decay=0` (uniform contractility)
vs `lambda_decay=0.4` (Gaussian decay from origin).  The spatial gradient breaks
symmetry and drives net displacements.

**Config base:** `extensions/configs/wound_healing.yaml`

**Spatial modulation formula:**

$$
\Lambda(r) = \Lambda_0 \exp(-\lambda_\text{decay} \cdot r^2)
$$

**Pass criterion:** At least one displacement quantity differs by `> 1e-6`
between uniform and spatial runs.

**Key output:**
```
  DIFF  max_displacement_y     uniform=0.0  spatial=0.004531  diff=4.5e-03
OVERALL: PASS — spatial Lambda0 gradient alters the displacement field
```

**If FAIL:** Verify `coords(1)` and `coords(2)` are correctly passed to the
Fortran USERMAT and that `prop(7)` maps to `lambda_decay` (not some other prop).

---

### Stage 7 — K × κ₀ Phase-Boundary Sweep

```
python tests/stage7_sweep.py
```

**What it does:** Runs a full `K_mod × kappa0` parameter sweep on the extended
shear patch test.  Classifies each combination as PHYSICAL / SOFT_SHEAR /
STIFF_SHEAR / DIVERGED.  Writes a CSV and a heatmap PNG.

**Grid (current):**

| Axis | Values |
|------|--------|
| `K_mod` | 0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 5.0, 10.0 |
| `kappa0` | 0.0, 0.01, 0.05, 0.1, 0.25, 0.5 |

Total: 8 × 6 = **48 runs**

**Pass criteria:**
- All 48 runs complete without Python exception.
- `results/stage7_sweep/sweep_kappa_results.csv` written with 48 rows.
- `results/stage7_sweep/sweep_kappa_heatmap.png` exists.
- At least one PHYSICAL and one SOFT_SHEAR classification appear.

**Output files:**

| File | Description |
|------|-------------|
| `results/stage7_sweep/sweep_kappa_results.csv` | One row per (K, κ₀) combo with R, class, displacements |
| `results/stage7_sweep/sweep_kappa_heatmap.png` | Colour-coded heatmap with analytical phase boundary |

**Classification thresholds:**

| Class | R range | Colour |
|-------|---------|--------|
| PHYSICAL | 0.25 ≤ R ≤ 0.60 | Green |
| SOFT_SHEAR | R < 0.25 | Orange |
| STIFF_SHEAR | R > 0.60 | Blue |
| DIVERGED | No convergence | Red |

---

## 2  Compilation Scripts

### Compile Extended DLL

```
python extensions/compile_extended.py
```

Patches `usermat.F` and builds the extended DLL.  Equivalent to running Stage 1
directly.

**Options:**

| Flag | Description |
|------|-------------|
| *(none)* | Auto-detect ANSYS source path and compile |
| `--src PATH` | Override the path to the original `usermat.F` |
| `--restore` | Restore the original (backed-up) `usermat.F` without compiling |

**Example — override source path:**
```
python extensions/compile_extended.py --src "D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F"
```

**Example — restore original:**
```
python extensions/compile_extended.py --restore
```

After `--restore`, rebuild the base DLL:
```
python -m mapdl_toolbox.compiler
```

---

## 3  Sweep Scripts

### Base Model Sweep (K × γ₀ × A₀ × Λ₀)

```
python run_sweep.py [OPTIONS]
```

Sweeps the **base** (non-extended) model over combinations of elastic parameters.

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--k-vals V [V ...]` | `0.5 1.0 2.0 5.0` | K_mod values to sweep |
| `--g-vals V [V ...]` | `0.25 0.5 1.0` | gamma0 values to sweep |
| `--a0-vals V [V ...]` | `1.0` | A0 values to sweep |
| `--lambda0-vals V [V ...]` | `0.1` | Lambda0 values to sweep |
| `--output-dir DIR` | `results/sweep` | Directory for CSV and heatmap |
| `--compile PATH` | *(skip)* | Path to usermat.F to compile before sweep |

**Example — 4×3 K × γ₀ sweep:**
```
python run_sweep.py --k-vals 0.5 1.0 2.0 5.0 --g-vals 0.25 0.5 1.0
```

**Output:**
```
results/sweep/
├── sweep_results.csv
└── sweep_heatmap.png
```

---

### Extended Model Sweep (K × κ₀)

```
python extensions/run_sweep_kappa.py [OPTIONS]
```

Sweeps the **extended** model over `K_mod` and `kappa0` at a fixed `gamma0`.

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--k-vals V [V ...]` | `0.1 0.25 0.5 1.0 2.0 5.0 10.0` | K_mod values |
| `--kappa-vals V [V ...]` | `0.0 0.005 0.01 0.05 0.1 0.25 0.5` | kappa0 values |
| `--gamma0 FLOAT` | `0.5` | Fixed junction-tension coefficient |
| `--output-dir DIR` | `results/sweep_kappa` | Output directory |

**Example — 4×4 grid for fast validation:**
```
python extensions/run_sweep_kappa.py --k-vals 0.5 1.0 2.0 5.0 --kappa-vals 0.0 0.05 0.1 0.5
```

**Example — full grid with custom gamma0:**
```
python extensions/run_sweep_kappa.py --gamma0 0.3 --k-vals 0.25 0.5 1.0 1.25 1.5 2.0 5.0 10.0 --kappa-vals 0.0 0.01 0.05 0.1 0.25 0.5
```

**Output:**
```
results/sweep_kappa/
├── sweep_kappa_results.csv   # All results with R, kappa_ratio, class
└── sweep_kappa_heatmap.png   # Heatmap with analytical phase boundary K = 2γ₀ + κ₀
```

**CSV columns:**

| Column | Description |
|--------|-------------|
| `K_mod` | Bulk stiffness |
| `kappa0` | Perimeter stiffness |
| `gamma0` | Junction tension |
| `R` | Shear ratio C₁₂₁₂/C₁₁₁₁ |
| `kappa_ratio` | κ₀/(γ₀+κ₀) |
| `class` | PHYSICAL / SOFT_SHEAR / STIFF_SHEAR / DIVERGED |
| `max_displacement_x` | Peak UX at final substep |
| `parasitic_y` | Max |UY| (Poynting diagnostic — not used for classification) |
| `converged` | True/False |

---

## 4  Batch Runner

```
python run_batch.py [OPTIONS]
```

Runs all stages sequentially.  Any stage that prints `FAIL` causes the batch
to exit with a non-zero code.

**Options:**

| Option | Description |
|--------|-------------|
| `--stages 1 2 3` | Run only the specified stages (default: all) |
| `--compile` | Force re-compilation before running any tests |
| `--no-stop` | Continue past failures (collect all results) |

**Example — run stages 1–4 only:**
```
python run_batch.py --stages 1 2 3 4
```

**Example — compile then run all:**
```
python run_batch.py --compile
```

---

## 5  Environment Variables

| Variable | Required by | Description |
|----------|-------------|-------------|
| `ANS_USER_PATH` | All stages 2–7 | Path to ANSYS custom user directory, e.g., `D:\ANSYS Inc\v252\ansys\custom\user\winx64` |
| `MAPDL_PORT` | Optional | gRPC port override (default: 50052) |

All stage scripts set `ANS_USER_PATH` automatically at the top of the file.
If running outside the scripts, set it manually:

```powershell
$env:ANS_USER_PATH = "D:\ANSYS Inc\v252\ansys\custom\user\winx64"
```

---

## 6  Output Directory Layout

All outputs land under `results/` in the project root:

```
results/
├── stage2_compat/
│   └── *.rst                          # ANSYS result files
├── stage3_kappa0/
├── stage3_kappa01/
├── stage4_relax_elastic/
├── stage4_relax_Dr05/
│   └── animation_displacement_norm.gif
├── stage5_cyclic/
│   └── animation_displacement_x.gif
├── stage6_wound_uniform/
├── stage6_wound_spatial/
├── stage7_sweep/
│   ├── sweep_kappa_results.csv
│   ├── sweep_kappa_heatmap.png
│   └── _scratch/                      # Temporary per-run MAPDL files
└── sweep/
    ├── sweep_results.csv
    └── sweep_heatmap.png
```

The `_scratch/` subdirectory is created by sweeps to store MAPDL working files
(`.rst`, `.db`, etc.) without polluting the sweep output directory.
It can be safely deleted after a sweep completes.
