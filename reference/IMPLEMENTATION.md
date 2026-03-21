# IMPLEMENTATION.md — Coding & Debugging Guide for the Epithelial USERMAT Suite

> Covers the project architecture, config system, known bugs and their fixes,
> and a catalogue of PyMAPDL/NumPy/matplotlib pitfalls encountered during development.
> For physics/math see `SCIENCE.md`.

---

## Table of Contents

1. [Project Architecture](#1-project-architecture)
2. [Configuration System](#2-configuration-system)
3. [Compile Pipeline](#3-compile-pipeline)
4. [Fortran USERMAT Internals](#4-fortran-usermat-internals)
5. [PyMAPDL Patterns and Pitfalls](#5-pymapdl-patterns-and-pitfalls)
6. [Post-Processing Utilities](#6-post-processing-utilities)
7. [Sweep Engine](#7-sweep-engine)
8. [Bug Catalogue](#8-bug-catalogue)

---

## 1  Project Architecture

```
d:\Projects\MAPDL\
├── mapdl_toolbox/          # Reusable toolbox (config, runner, material, postproc)
│   ├── config.py           # load_config() — YAML loader with schema validation
│   ├── runner.py           # connect_mapdl(), run_test() — base model runner
│   ├── material.py         # prepare_environment(), tbdata helpers
│   ├── compiler.py         # compile_usermat() — calls ANSUSERSHARED.BAT
│   └── postproc.py         # extract_results(), make_animation()
│
├── extensions/             # Extended epithelial model
│   ├── usermat_extended.F  # Fortran USERMAT source (splice target)
│   ├── compile_extended.py # Patch + compile pipeline
│   ├── runner_extended.py  # run_test_extended(), load_config_extended()
│   ├── solver_extended.py  # solve_static(), solve_relaxation(), solve_cyclic()
│   ├── boundary_extended.py# apply_bc_extended(), write_uxtab()
│   ├── run_sweep_kappa.py  # K × κ₀ sweep engine
│   └── configs/
│       ├── defaults_extended.yaml   # Full schema with all 7 material params
│       ├── 4x4_shear_extended.yaml  # Base shear patch test (4×4 mesh)
│       ├── relaxation.yaml          # Stress-relaxation preset
│       ├── cyclic_shear.yaml        # Cyclic oscillatory shear preset
│       └── wound_healing.yaml       # Wound-healing spatial preset
│
├── tests/
│   ├── stage1_compile.py   # Compilation smoke test
│   ├── stage2_compat.py    # Backward compatibility
│   ├── stage3_kappa.py     # κ₀ effect
│   ├── stage4_relax.py     # Stress relaxation
│   ├── stage5_cyclic.py    # Cyclic shear
│   ├── stage6_wound.py     # Wound healing
│   └── stage7_sweep.py     # Phase-boundary sweep
│
├── configs/                # Base (non-extended) configs
│   └── 4x4_shear.yaml
├── run_sweep.py            # (K, γ₀, A₀, Λ₀) sweep engine (base model)
├── run_batch.py            # Run all stages sequentially
└── reference/              # This documentation folder
```

### 1.1  Three-Tier Separation

| Tier | Responsibility |
|------|---------------|
| `mapdl_toolbox/` | Generic MAPDL utilities — no epithelial physics |
| `extensions/` | Extended USERMAT and all epithelial-specific logic |
| `tests/` | Lightweight scripts that compose the above and assert pass criteria |

Tests never import from each other.  All shared state passes through the
public API of `mapdl_toolbox/` and `extensions/`.

---

## 2  Configuration System

### 2.1  Schema (defaults_extended.yaml)

```yaml
name: "unnamed"
mapdl:
  start_instance: false
  hostname: "localhost"
  port: 50052
  loglevel: "WARNING"
material:
  nparams: 7          # Must match actual prop() reads in Fortran
  nstatev: 3          # M11, M12, M22
  params:
    K_mod: 1.0
    A0: 1.0
    gamma0: 0.5
    Lambda0: 0.1
    kappa0: 0.02
    D_r: 0.0
    lambda_decay: 0.0
mesh:
  nx: 4
  ny: 4
  element_type: "PLANE183"
boundary_conditions:
  type: "shear"
  magnitude: 0.3
  freq: 1.0           # used for cyclic mode only
  n_cycles: 3         # used for cyclic mode only
solver:
  mode: "static"      # static | relaxation | cyclic
  nsubsteps: 10
  max_substeps: 50
  min_substeps: 2
output:
  results_dir: "results/unnamed"
  plots: true
  csv: true
  animations: null    # null = auto, true = force, false = suppress
```

### 2.2  Deep-Merge Override

`load_config_extended(path)` loads the defaults YAML, then deep-merges
the user YAML on top.  A missing key in the user file silently inherits
from defaults.  This means a minimal override file like `4x4_shear_extended.yaml`
only needs to specify what changes:

```yaml
# 4x4_shear_extended.yaml — minimal override
mesh:
  nx: 4
  ny: 4
material:
  params:
    K_mod: 1.0
    gamma0: 0.5
    kappa0: 0.02
```

**YAML null trap:** In YAML, `animations:` (no value) is parsed as `None`/`null`.
If the sentinel is the bare key with no value, it is indistinguishable from an
intentional `null`.  Reading `cfg["output"].get("animations")` returns `None`
in both cases; the post-processing code treats `None` as "auto" (produce
animations only when a relaxation or cyclic solver mode is active).

### 2.3  Parameter Ordering

The Fortran routine reads `prop(1)` through `prop(7)` in a fixed order.  The
Python side must build the `TBDATA` call in exactly that order:

```
prop(1) = K_mod
prop(2) = A0
prop(3) = gamma0
prop(4) = Lambda0
prop(5) = kappa0
prop(6) = D_r
prop(7) = lambda_decay
```

If parameters are inserted or reordered, `nparams` in the YAML must also be
updated and the Fortran `prop()` indexing must change to match.

---

## 3  Compile Pipeline

### 3.1  Entry Points

```
python extensions/compile_extended.py          # patch + compile
python extensions/compile_extended.py --src PATH  # override source path
python extensions/compile_extended.py --restore   # revert to original
```

### 3.2  Step-by-Step

1. `compile_extended(src_override=None)` in `compile_extended.py`:
   a. Resolves the canonical `usermat.F` path in the ANSYS custom directory.
   b. Reads the original source with `encoding="latin-1"`.
   c. Finds the `subroutine usermat(` block header and replaces the body
      with the content of `usermat_extended.F`.
   d. Backs up the original to a path **outside** the ANSYS build directory
      (stored at `_BACKUP_F`).  This is critical — the ANSYS batch script
      compiles every `.F` file in the directory; leaving the backup inside
      causes a duplicate-symbol linker error (LNK2005).
   e. Removes any stale `usermat_base_backup.*` artifacts from a previous run.
   f. Writes the patched source to `usermat.F`.
   g. Calls `compile_usermat(dest_f, cfg["build"])` from `mapdl_toolbox/compiler.py`.

2. `restore_original()`:
   a. Reads the backup from `_BACKUP_F` (or legacy location).
   b. Overwrites `usermat.F` with the original content.
   c. Logs a reminder to re-compile the base DLL.

### 3.3  LNK2005 Duplicate-Symbol Root Cause

The ANSYS custom build script (`ANSUSERSHARED.BAT`) compiles *all* `.F` files
it finds in the target directory.  If both `usermat.F` (patched) and
`usermat_base_backup.F` (original) are present in the same directory, the
linker sees two definitions of `usermat` and fails with:

```
LNK2005: "usermat" already defined in usermat.obj
```

**Fix:** Back up to a path outside the ANSYS directory.

### 3.4  TBDATA 6-Constant Chunking

ANSYS `TBDATA` accepts at most 6 constants per command.  When `nparams > 6`
the material constant block must be split:

```apdl
TBDATA,1,K_mod,A0,gamma0,Lambda0,kappa0,D_r
TBDATA,7,lambda_decay
```

The Python helper in `material.py` chunkes the constant list automatically:

```python
for i in range(0, len(constants), 6):
    chunk = constants[i:i+6]
    mapdl.tbdata(i+1, *chunk)
```

---

## 4  Fortran USERMAT Internals

### 4.1  Deformation Gradient from Strain

ANSYS passes engineering strains, not the deformation gradient.  The
deformation gradient must be reconstructed:

```fortran
! In 2D plane-stress, Voigt order: [e11, e22, e12]
F(1,1) = 1.0d0 + Strain(1) + dStrain(1)
F(2,2) = 1.0d0 + Strain(2) + dStrain(2)
F(1,2) = 0.5d0 * (Strain(3) + dStrain(3))   ! engineering shear → tensor shear
F(2,1) = 0.5d0 * (Strain(3) + dStrain(3))
F(3,3) = 1.0d0                               ! plane-stress out-of-plane component
```

### 4.2  Stress Voigt Ordering

ANSYS uses the ordering `[σ₁₁, σ₂₂, σ₃₃, σ₁₂]` for 2D problems.  The
shear component `σ₁₂` is a true (not engineering) shear stress.

### 4.3  State Variable Layout

```
statev(1) = M_11   ! cell-shape tensor component
statev(2) = M_12   ! off-diagonal component
statev(3) = M_22   ! second diagonal component
```

Initialisation (first increment, `isubst == 0`):

```fortran
if (isubst .eq. 0) then
    statev(1) = 0.5d0
    statev(2) = 0.0d0
    statev(3) = 0.5d0
end if
```

### 4.4  Spatial Coordinates

Integration-point coordinates are available via the `coords` array:

```fortran
x_coord = coords(1)
y_coord = coords(2)
! Apply Gaussian spatial modulation
lambda_local = prop(4) * exp(-prop(7) * (x_coord**2 + y_coord**2))
```

### 4.5  Tangent Stiffness

The algorithmic tangent `dsdePl` is the 4×4 (2D) matrix
$\partial \boldsymbol{\sigma}/\partial \boldsymbol{\varepsilon}$ in Voigt
notation.  For the extended model it includes contributions from all three
terms in $W$.  An incorrect or zero tangent will cause ANSYS to fall back
to the material stiffness (secant), resulting in poor Newton convergence or
oscillations.

---

## 5  PyMAPDL Patterns and Pitfalls

### 5.1  Connecting to a Running Instance

```python
from mapdl_toolbox.runner import connect_mapdl
mapdl = connect_mapdl(cfg["mapdl"])
# cfg["mapdl"]["start_instance"] = false → uses ansys.mapdl.core.launch_mapdl
# cfg["mapdl"]["start_instance"] = true  → connects to existing gRPC server
```

Always call `mapdl.clear()` followed by `mapdl.prep7()` at the start of each
new test run.  This resets the database without restarting the process.

### 5.2  `mapdl.set()` — Result Set Selection

To read results from a specific load step and substep:

```python
mapdl.post1()
mapdl.set(load_step, sub_step)   # NOT mapdl.set(nset=i)
```

Using `nset=i` with a keyword argument instead of positional arguments has
caused silent failures where the wrong substep is read.  Always use positional
arguments.

### 5.3  Running Raw APDL for TABLE BCs

The PyMAPDL Python bindings do not expose `*DIM` and `*SET` for TABLE arrays.
Use `mapdl.run()` to send raw APDL strings:

```python
mapdl.run(f"*DIM,UXTAB,TABLE,{n_rows},1,1,TIME,UX")
for i, (t, u) in enumerate(zip(times, disps), start=1):
    mapdl.run(f"*SET,UXTAB({i},1),{t}")
    mapdl.run(f"*SET,UXTAB({i},2),{u}")
mapdl.run("D,top_nodes,UX,%UXTAB%")
```

The `%VARNAME%` syntax is how ANSYS resolves TABLE parameters inside `D` commands.

### 5.4  `mesh.elem` Node Index Offset

`mapdl.mesh.elem` returns a 2D array where the first 10 columns are element
metadata (material, type, real, section, etc.) and columns 10+ are the node
numbers.  Always slice with `[row, 10:]` to get the actual node indices:

```python
for row in mapdl.mesh.elem:
    node_ids = row[10:]   # correct — skip 10 metadata columns
```

Using `row[0:]` or `row[1:]` returns garbage node IDs.

### 5.5  Selecting Node Sets by Location

```python
# All nodes on the top edge (y ≈ height)
mapdl.nsel("S", "LOC", "Y", height - tol, height + tol)
top_nodes = mapdl.mesh.nnum   # array of node numbers in current selection
mapdl.nsel("ALL")             # restore full selection
```

### 5.6  Reading Nodal Displacements

```python
mapdl.post1()
mapdl.set(load_step, sub_step)
ux_all = mapdl.post_processing.nodal_displacement("X")   # shape (n_nodes,)
uy_all = mapdl.post_processing.nodal_displacement("Y")
```

---

## 6  Post-Processing Utilities

### 6.1  `extract_results()` in postproc.py

Returns a dict with keys:

| Key | Description |
|-----|-------------|
| `max_displacement_x` | max(UX) across all nodes at final substep |
| `min_displacement_y` | min(UY) |
| `max_displacement_y` | max(UY) |
| `max_displacement_norm` | max(√(UX²+UY²)) |

### 6.2  Animation Production

`make_animation(mapdl, result_key, output_path, cfg)` iterates over
all substeps, renders each frame with matplotlib, and assembles them into a GIF
using Pillow.

**Viewport normalisation (two-pass pattern):** To keep the colour scale and
axes fixed across all frames, the full range of values is computed in a first
pass before any frames are drawn:

```python
# Pass 1: compute global min/max
all_vals = []
for step in range(1, n_substeps + 1):
    mapdl.set(load_step, step)
    all_vals.extend(mapdl.post_processing.nodal_displacement("X"))
vmin, vmax = min(all_vals), max(all_vals)

# Pass 2: render frames with fixed scale
frames = []
for step in range(1, n_substeps + 1):
    mapdl.set(load_step, step)
    ...
    im = ax.scatter(..., vmin=vmin, vmax=vmax)
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()   # correct API (vs deprecated tostring_rgb)
    frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), buf))
```

**matplotlib API:**
- `fig.canvas.buffer_rgba()` — correct; `tostring_rgb()` is deprecated and raises
  `AttributeError` in matplotlib ≥ 3.8.
- `np.ptp()` — deprecated; use `np.max() - np.min()`.

---

## 7  Sweep Engine

### 7.1  run_sweep.py (Base Model)

Sweeps `(K_mod, gamma0, A0, Lambda0)`.  For each combination:

1. Deep-copies the base config and patches params.
2. Suppresses per-run CSV and plots; routes scratch files to `_scratch/`.
3. Calls `runner.run_test(cfg)` (base model).
4. Computes `R = shear_ratio(K, g)`.
5. Checks convergence and `deform_ratio = max_ux / prescribed_magnitude`.
6. Classifies as PHYSICAL / SOFT_SHEAR / STIFF_SHEAR / DIVERGED.

### 7.2  run_sweep_kappa.py (Extended Model)

Identical structure; sweeps `(K_mod, kappa0)` at fixed `gamma0`.
Uses `run_test_extended(cfg)` from `runner_extended.py`.

Adds a `kappa_ratio` column to the CSV:

$$
\kappa_\text{ratio} = \frac{\kappa_0}{\gamma_0 + \kappa_0}
$$

Measures how much of the shear stiffness comes from perimeter stiffness vs.
junction tension.

### 7.3  Classification Thresholds

```python
SHEAR_RATIO_LO = 0.25   # R < 0.25 → SOFT_SHEAR
SHEAR_RATIO_HI = 0.60   # R > 0.60 → STIFF_SHEAR
DEFORM_TOL     = 0.10   # |deform_ratio - 1| > 0.10 → DIVERGED
```

The Poynting effect (lateral displacement under shear) is **not** used as a
divergence criterion.  It is a physical consequence of the nonlinear model and
scales as $\sim \gamma_0/K$; using it would misclassify every physically
correct stiff case.

---

## 8  Bug Catalogue

### Bug 01 — LNK2005 Duplicate Symbol
- **Symptom:** DLL build fails with `LNK2005: "usermat" already defined`
- **Root cause:** Backup `.F` file left inside the ANSYS winx64 directory
- **Fix:** Back up to a path outside the ANSYS directory (`_BACKUP_F`)

### Bug 02 — TBDATA Chunk > 6 Constants
- **Symptom:** ANSYS silently ignores props beyond index 6; `prop(7)` reads as 0
- **Root cause:** Single `TBDATA` call with 7+ values — only 6 are accepted
- **Fix:** Split into two `TBDATA` calls starting at slots 1 and 7

### Bug 03 — Wrong `mapdl.set()` Call Signature
- **Symptom:** Post-processing reads the wrong substep (usually substep 1)
- **Root cause:** `mapdl.set(nset=i)` does not work as expected — use positional args
- **Fix:** `mapdl.set(load_step, sub_step)` with positional arguments

### Bug 04 — `mesh.elem` 10-Column Offset
- **Symptom:** Node IDs read from `mesh.elem` are nonsensical (metadata values)
- **Root cause:** First 10 columns of `mesh.elem` are element metadata, not nodes
- **Fix:** Slice with `row[10:]` to get actual node numbers

### Bug 05 — `buffer_rgba` vs `tostring_rgb`
- **Symptom:** `AttributeError: 'FigureCanvasAgg' has no attribute 'tostring_rgb'`
- **Root cause:** `tostring_rgb()` removed in matplotlib ≥ 3.8
- **Fix:** Use `fig.canvas.buffer_rgba()` and `Image.frombuffer("RGBA", ...)`

### Bug 06 — `np.ptp` Deprecation
- **Symptom:** `AttributeError: module 'numpy' has no attribute 'ptp'`
- **Root cause:** `np.ptp()` removed in NumPy 2.0
- **Fix:** Replace with `np.max(arr) - np.min(arr)`

### Bug 07 — YAML `null` Trap for `animations`
- **Symptom:** Animations always or never produced, regardless of config
- **Root cause:** `animations:` (bare key) parses as `None`; `False` is not
  the same as `None` in Python
- **Fix:** Check `cfg["output"]["animations"] is False` explicitly to suppress;
  treat `None` as "auto"

### Bug 08 — `statev` Initialisation Missing
- **Symptom:** M_ij diverges immediately; unrealistic stress on load step 1
- **Root cause:** State variables default to 0; $M_{11} = M_{22} = 0$ is not
  the reference state ($M_{11} = M_{22} = 0.5$)
- **Fix:** Add explicit initialisation block gated on `isubst .eq. 0`

### Bug 09 — Plane-Stress Shear Strain Factor ×0.5
- **Symptom:** Shear response is twice as stiff as expected
- **Root cause:** ANSYS delivers *engineering* shear strain $\gamma_{12}$; the
  Cauchy–Green tensor needs the *tensor* shear $\varepsilon_{12} = \gamma_{12}/2$
- **Fix:** Multiply `Strain(3)` and `dStrain(3)` by 0.5 when populating F(1,2)

### Bug 10 — Deep-Merge Not Applied for Nested Dicts
- **Symptom:** Override YAML clobbers entire sub-dict (e.g., all material params
  reset to defaults when only one is overridden)
- **Root cause:** Shallow `dict.update()` replaces the nested dict rather than
  merging it
- **Fix:** Implement recursive `deep_merge(base, override)` in `config.py`

### Bug 11 — `coords` Not Passed to Extended Fortran
- **Symptom:** `lambda_decay > 0` has no spatial effect; wound healing test fails
- **Root cause:** `coords` array not declared or wrongly dimensioned in the
  extended USERMAT interface
- **Fix:** Declare `real*8 coords(3)` in the Fortran argument list and verify
  the calling convention matches the base USERMAT signature

### Bug 12 — Two-SOLVE Protocol Missing `TIME` Reset
- **Symptom:** Second SOLVE errors with "current time less than previous"
- **Root cause:** `TIME` command must be incremented before the second `SOLVE`
- **Fix:** Call `mapdl.time(t_relax)` with a value strictly greater than the
  end time of the first solve

### Bug 13 — TABLE BC Applied Before `*DIM` Commit
- **Symptom:** ANSYS error: "undefined parameter UXTAB"
- **Root cause:** `mapdl.run("D,...,%UXTAB%")` called before all rows are set
- **Fix:** Populate all rows of the table before issuing the `D` command

### Bug 14 — Post-Processing Only Reads Final Load Step
- **Symptom:** Relaxation GIF shows no motion; all frames identical
- **Root cause:** `mapdl.set("LAST")` reads the final time point only
- **Fix:** Iterate `mapdl.set(ls, ss)` over all load step / substep combinations
  returned by `mapdl.post_processing.time_history`
