# EXTENSION_GUIDE.md — How to Extend the Epithelial MAPDL Toolbox

> Step-by-step recipes for the three most common extension types:
>
> 1. **New loading condition** — add a new boundary-condition preset (e.g., biaxial cyclic)
> 2. **New Fortran material model** — add physics to `usermat_extended.F`
> 3. **New parameter sweep** — sweep any parameter pair and produce a heatmap

All paths are relative to `d:\Projects\MAPDL\` unless noted.

---

## Table of Contents

1. [Recipe A — New Loading Condition](#recipe-a--new-loading-condition)
2. [Recipe B — New Fortran Material Model](#recipe-b--new-fortran-material-model)
3. [Recipe C — New Parameter Sweep](#recipe-c--new-parameter-sweep)
4. [Checklist Summary](#checklist-summary)

---

## Recipe A — New Loading Condition

**Goal:** Add a *biaxial cyclic* mode — simultaneous oscillatory shear in X
*and* Y — as a new solver/BC preset.

### A.1  Add a YAML Config

Create `extensions/configs/biaxial_cyclic.yaml`:

```yaml
# Inherits all defaults from defaults_extended.yaml
name: "biaxial_cyclic"
boundary_conditions:
  type: "biaxial_cyclic"      # new type name you will implement
  magnitude: 0.2
  freq: 1.0
  n_cycles: 2
solver:
  mode: "cyclic"              # reuse existing cyclic solver mode
  nsubsteps: 20
  max_substeps: 100
  min_substeps: 4
output:
  results_dir: "results/biaxial_cyclic"
  animations: null
```

### A.2  Add the BC Application Function

Open `extensions/boundary_extended.py`.  Find the function `apply_bc_extended(mapdl, cfg)`.
It dispatches on `cfg["boundary_conditions"]["type"]`.  Add a new branch:

```python
def _apply_biaxial_cyclic(mapdl, bc_cfg: dict, mesh_cfg: dict) -> None:
    """Apply simultaneous sinusoidal UX and UY to the top edge."""
    mag   = float(bc_cfg["magnitude"])
    freq  = float(bc_cfg.get("freq", 1.0))
    n_cyc = int(bc_cfg.get("n_cycles", 3))
    t_end = n_cyc / freq

    # Build time arrays
    n_rows = int(n_cyc * 20) + 2            # 20 substeps per cycle
    times  = [i * t_end / (n_rows - 1) for i in range(n_rows)]
    import math
    ux_vals = [mag * math.sin(2 * math.pi * freq * t) for t in times]
    uy_vals = [mag * 0.5 * math.sin(2 * math.pi * freq * t) for t in times]

    # Write TABLE arrays via raw APDL
    _write_table(mapdl, "UXTAB", times, ux_vals)
    _write_table(mapdl, "UYTAB", times, uy_vals)

    # Identify and constrain top-edge nodes
    height = float(mesh_cfg["ny"])
    mapdl.nsel("S", "LOC", "Y", height - 1e-6, height + 1e-6)
    top_nodes = mapdl.mesh.nnum
    mapdl.nsel("ALL")

    for node in top_nodes:
        mapdl.run(f"D,{node},UX,%UXTAB%")
        mapdl.run(f"D,{node},UY,%UYTAB%")

    # Fix bottom edge
    mapdl.nsel("S", "LOC", "Y", -1e-6, 1e-6)
    mapdl.d("ALL", "ALL", 0.0)
    mapdl.nsel("ALL")
```

Add a helper to write a generic 1D TABLE:

```python
def _write_table(mapdl, name: str, times: list, values: list) -> None:
    n = len(times)
    mapdl.run(f"*DIM,{name},TABLE,{n},1,1,TIME,VAL")
    for i, (t, v) in enumerate(zip(times, values), start=1):
        mapdl.run(f"*SET,{name}({i},0),{t}")
        mapdl.run(f"*SET,{name}({i},1),{v}")
```

Then register the new type in the dispatch:

```python
def apply_bc_extended(mapdl, cfg: dict) -> None:
    bc  = cfg["boundary_conditions"]
    bc_type = bc.get("type", "shear")

    if bc_type == "shear":
        _apply_shear(mapdl, bc, cfg["mesh"])
    elif bc_type == "cyclic":
        _apply_cyclic(mapdl, bc, cfg["mesh"])
    elif bc_type == "biaxial_cyclic":           # ← new branch
        _apply_biaxial_cyclic(mapdl, bc, cfg["mesh"])
    else:
        raise ValueError(f"Unknown BC type: {bc_type!r}")
```

### A.3  Add a Stage Test

Create `tests/stage8_biaxial.py`:

```python
"""Stage 8 — Biaxial cyclic loading.

Applies simultaneous oscillatory UX and UY.  At the end of an integer number
of cycles both displacements return to zero.

Run:
    python tests/stage8_biaxial.py
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

cfg  = load_config_extended(ROOT / "extensions" / "configs" / "biaxial_cyclic.yaml")
mag  = float(cfg["boundary_conditions"]["magnitude"])
r    = run_test_extended(cfg)

final_ux = r.get("max_displacement_x", float("nan"))
final_uy = r.get("max_displacement_y", float("nan"))

ok_ux = abs(final_ux) < mag * 0.05
ok_uy = abs(final_uy) < mag * 0.05

print(f"  {'PASS' if ok_ux else 'FAIL'}  final max_ux={final_ux:.6g}")
print(f"  {'PASS' if ok_uy else 'FAIL'}  final max_uy={final_uy:.6g}")
print("OVERALL: " + ("PASS" if ok_ux and ok_uy else "FAIL"))
```

### A.4  Register in Batch Runner (Optional)

In `run_batch.py`, add `8` to the list of available stages and point it at
`tests/stage8_biaxial.py`.

### A.5  Checklist

- [ ] New YAML in `extensions/configs/`
- [ ] New `_apply_*` function in `boundary_extended.py`
- [ ] New dispatch branch in `apply_bc_extended()`
- [ ] New stage test in `tests/`
- [ ] Docs: add entry in `CLI_REFERENCE.md`

---

## Recipe B — New Fortran Material Model

**Goal:** Add an **active tension** term — a prescribed isotropic active stress
$\sigma_\text{act} = T_\text{act} \mathbf{I}$ — as a new material property
`T_act` (prop(8)).  `T_act` can be spatially modulated by a Gaussian, just like
`lambda_decay`.

### B.1  Add the Fortran Change

Open `extensions/usermat_extended.F`.  Locate the `prop` reads section:

```fortran
      K_mod        = prop(1)
      A0           = prop(2)
      gamma0       = prop(3)
      Lambda0      = prop(4)
      kappa0       = prop(5)
      D_r          = prop(6)
      lambda_decay = prop(7)
```

Add:

```fortran
      T_act        = prop(8)
```

Locate the stress assembly (where `stress(1..4)` are set).  Add the active
contribution after all other terms:

```fortran
!     Active isotropic tension
      stress(1) = stress(1) + T_act
      stress(2) = stress(2) + T_act
      stress(3) = stress(3) + T_act
!     Note: shear component stress(4) is unaffected by isotropic T_act
```

Active tension also contributes to the diagonal tangent moduli.  In the
`dsdePl` block add:

```fortran
!     dsdePl is already populated; active tension adds dT_act/d_eps = 0
!     for a prescribed T_act, so no change to dsdePl is needed.
```

(If `T_act` depends on strain or state variables in a future model, its
derivative must be added to `dsdePl`.)

### B.2  Bump nparams

In `extensions/configs/defaults_extended.yaml`, update:

```yaml
material:
  nparams: 8          # was 7
  params:
    T_act: 0.0        # new — default off
```

In `material.py` (or wherever `TBDATA` is built), the `params` dict is
iterated in order.  Make sure `T_act` is appended last:

```python
PARAM_ORDER = ["K_mod", "A0", "gamma0", "Lambda0", "kappa0", "D_r", "lambda_decay", "T_act"]
constants = [float(cfg["material"]["params"][k]) for k in PARAM_ORDER]
```

### B.3  Recompile

```
python extensions/compile_extended.py
```

### B.4  Verify with a Quick Test

Write an ad-hoc script to confirm the active stress shifts the solution:

```python
# scratch_active.py
import sys, copy
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from extensions.runner_extended import run_test_extended, load_config_extended

base = load_config_extended("extensions/configs/4x4_shear_extended.yaml")

cfg0 = copy.deepcopy(base); cfg0["material"]["params"]["T_act"] = 0.0
cfg1 = copy.deepcopy(base); cfg1["material"]["params"]["T_act"] = 0.1

r0 = run_test_extended(cfg0)
r1 = run_test_extended(cfg1)

print("max_disp_norm  T_act=0:", r0["max_displacement_norm"])
print("max_disp_norm  T_act=0.1:", r1["max_displacement_norm"])
print("diff:", abs(r1["max_displacement_norm"] - r0["max_displacement_norm"]))
```

### B.5  Add to defaults_extended.yaml

Also update the `wound_healing.yaml` and other presets if you want `T_act`
available there:

```yaml
material:
  params:
    T_act: 0.05
```

### B.6  Checklist

- [ ] Add `prop(8)` read in Fortran `usermat_extended.F`
- [ ] Add `T_act` contribution to `stress(1..3)` in Fortran
- [ ] Update `dsdePl` if the new term depends on strain or state
- [ ] Bump `nparams: 8` in `defaults_extended.yaml`
- [ ] Add `T_act: 0.0` entry to `material.params` in defaults
- [ ] Confirm `PARAM_ORDER` in `material.py` appends `T_act` last
- [ ] Recompile with `python extensions/compile_extended.py`
- [ ] Write a quick test to verify the term is active
- [ ] Docs: update `SCIENCE.md` (new physics section) and `CLI_REFERENCE.md`

---

## Recipe C — New Parameter Sweep

**Goal:** Sweep `K_mod` against the new `T_act` parameter (added in Recipe B)
and produce a heatmap showing regions where active tension drives instability.

The template is `extensions/run_sweep_kappa.py`.  Follow these steps to create
`extensions/run_sweep_tact.py`.

### C.1  Copy and Rename the Template

```powershell
Copy-Item extensions\run_sweep_kappa.py extensions\run_sweep_tact.py
```

### C.2  Update the Module Docstring and Defaults

At the top of `run_sweep_tact.py`:

```python
"""K_mod × T_act sweep using the extended epithelial USERMAT.

Maps how active tension (T_act) destabilises the patch as bulk stiffness K varies.

Usage
-----
    python extensions/run_sweep_tact.py
    python extensions/run_sweep_tact.py --k-vals 0.5 1.0 2.0 5.0 --tact-vals 0.0 0.05 0.1 0.2
"""

_DEFAULT_K_VALS    = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
_DEFAULT_TACT_VALS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
_DEFAULT_DIR       = _ROOT / "results" / "sweep_tact"
```

### C.3  Update the Config Builder

Replace the `kappa0` patch with `T_act`:

```python
def _build_cfg_tact(base_cfg, K_mod, T_act, tag, sweep_dir):
    cfg = copy.deepcopy(base_cfg)
    cfg["name"] = tag
    cfg["material"]["params"]["K_mod"]  = K_mod
    cfg["material"]["params"]["T_act"]  = T_act
    cfg["output"]["results_dir"] = str(sweep_dir / "_scratch")
    cfg["output"]["plots"] = False
    cfg["output"]["csv"]   = False
    return cfg
```

### C.4  Implement the Sweep Function

```python
def run_sweep_tact(
    k_vals: list[float],
    tact_vals: list[float],
    gamma0: float,
    sweep_dir: Path,
    mapdl,
) -> list[dict]:
    base_cfg = load_config_extended(_BASE_CONFIG)
    base_cfg["material"]["params"]["gamma0"] = gamma0
    results = []
    total = len(k_vals) * len(tact_vals)
    done  = 0

    for K in k_vals:
        for T in tact_vals:
            done += 1
            tag = f"K{K:.4g}_T{T:.4g}"
            log.info("[%d/%d]  %s", done, total, tag)

            R   = shear_ratio(K, gamma0)     # analytical shear ratio (T_act doesn't enter R)
            cfg = _build_cfg_tact(base_cfg, K, T, tag, sweep_dir)

            converged    = True
            max_disp_x   = float("nan")
            deform_ratio = float("nan")
            try:
                r = run_test_extended(cfg)
                max_disp_x   = r.get("max_displacement_x", float("nan"))
                prescribed   = float(base_cfg["boundary_conditions"]["magnitude"])
                deform_ratio = max_disp_x / prescribed if prescribed else float("nan")
            except Exception as exc:
                log.warning("Run %s failed: %s", tag, exc)
                converged = False

            classification = classify(converged, R, deform_ratio)
            results.append({
                "K_mod": K, "T_act": T, "gamma0": gamma0,
                "R": R, "class": classification,
                "max_displacement_x": max_disp_x,
                "converged": converged,
            })

    return results
```

### C.5  Implement the Heatmap

```python
def make_tact_heatmap(results: list[dict], out_path: Path, gamma0: float) -> None:
    """Heatmap: K_mod × T_act coloured by classification."""
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    k_vals    = sorted(set(r["K_mod"] for r in results))
    tact_vals = sorted(set(r["T_act"] for r in results))
    grid      = np.full((len(tact_vals), len(k_vals)), -1, dtype=int)

    idx_k = {v: i for i, v in enumerate(k_vals)}
    idx_t = {v: i for i, v in enumerate(tact_vals)}

    for row in results:
        ci = _CLASS_INT[row["class"]]
        grid[idx_t[row["T_act"]], idx_k[row["K_mod"]]] = ci

    fig, ax = plt.subplots(figsize=(8, 5))
    colours = [_COLOURS[c] for c in [CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED]]
    cmap    = plt.matplotlib.colors.ListedColormap(colours)
    ax.imshow(grid, origin="lower", aspect="auto",
              cmap=cmap, vmin=-0.5, vmax=3.5,
              extent=[min(k_vals) - 0.5, max(k_vals) + 0.5,
                      min(tact_vals) - 0.005, max(tact_vals) + 0.005])
    ax.set_xlabel("K_mod")
    ax.set_ylabel("T_act")
    ax.set_title(f"K × T_act sweep  (γ₀={gamma0})")
    legend = [Patch(color=_COLOURS[c], label=c)
              for c in [CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED]]
    ax.legend(handles=legend, loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Heatmap saved: %s", out_path)
```

### C.6  Add the CLI Entry Point

At the bottom of `run_sweep_tact.py`:

```python
def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="K_mod × T_act sweep")
    p.add_argument("--k-vals",    nargs="+", type=float, default=_DEFAULT_K_VALS)
    p.add_argument("--tact-vals", nargs="+", type=float, default=_DEFAULT_TACT_VALS)
    p.add_argument("--gamma0",    type=float, default=0.5)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_DIR)
    args = p.parse_args()

    from mapdl_toolbox.material import prepare_environment
    from mapdl_toolbox.runner import connect_mapdl

    base_cfg  = load_config_extended(_BASE_CONFIG)
    mapdl_cfg = base_cfg["mapdl"]
    prepare_environment(mapdl_cfg)
    mapdl = connect_mapdl(mapdl_cfg)

    try:
        results = run_sweep_tact(
            k_vals=args.k_vals,
            tact_vals=args.tact_vals,
            gamma0=args.gamma0,
            sweep_dir=args.output_dir,
            mapdl=mapdl,
        )
    finally:
        if mapdl_cfg.get("start_instance", False):
            mapdl.exit()

    csv_path     = args.output_dir / "sweep_tact_results.csv"
    heatmap_path = args.output_dir / "sweep_tact_heatmap.png"
    write_csv(results, csv_path)
    make_tact_heatmap(results, heatmap_path, gamma0=args.gamma0)
    print_summary(results)


if __name__ == "__main__":
    main()
```

### C.7  Run It

```
python extensions/run_sweep_tact.py
python extensions/run_sweep_tact.py --k-vals 0.5 1.0 2.0 5.0 --tact-vals 0.0 0.05 0.1 0.2
```

### C.8  Add a Stage Test

Create `tests/stage9_tact_sweep.py` following the same pattern as
`tests/stage7_sweep.py`, but calling `run_sweep_tact` and checking for
at least one PHYSICAL and one DIVERGED classification.

### C.9  Checklist

- [ ] Copy `run_sweep_kappa.py` → `run_sweep_tact.py`
- [ ] Update module docstring and `_DEFAULT_*` constants
- [ ] Replace `kappa0` with `T_act` in `_build_cfg_*` function
- [ ] Implement `run_sweep_tact()` with correct parameter substitution
- [ ] Implement `make_tact_heatmap()` (or reuse `make_kappa_heatmap()` with axis relabelling)
- [ ] Add CLI `main()` with argparse
- [ ] Add stage test in `tests/`
- [ ] Docs: update `CLI_REFERENCE.md` → Sweep Scripts section

---

## Checklist Summary

| Task | Key Files | Key Config Changes |
|------|-----------|-------------------|
| New BC preset | `boundary_extended.py`, new YAML, new stage test | `boundary_conditions.type` |
| New Fortran physics | `usermat_extended.F`, `material.py`, recompile | `nparams` bump, new `params` key |
| New sweep | New `run_sweep_*.py`, new stage test | No config changes needed |

### General Tips

1. **Always recompile after any Fortran change.**  Stale DLLs are the most
   common source of "mysterious" failures where the code looks right but
   results don't change.

2. **Test backward compatibility first.**  Every new Fortran parameter should
   default to zero (or its neutral value) and the extended model at defaults
   must still pass Stage 2.

3. **Add to `PARAM_ORDER` last.**  Inserting a new prop in the middle of the
   list shifts all subsequent prop indices in both Python and Fortran.

4. **Use the deep-merge config system.**  Override only the keys that change;
   never duplicate the entire defaults YAML.

5. **Check the tangent `dsdePl`.**  For any stress term that depends on strain
   or state variables, the corresponding derivative must be added to `dsdePl`.
   An incorrect tangent degrades Newton convergence or causes oscillations.
