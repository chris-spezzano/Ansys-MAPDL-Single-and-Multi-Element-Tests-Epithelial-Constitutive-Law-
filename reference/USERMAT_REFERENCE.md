# USERMAT Developer Reference
*Epithelial Tissue Constitutive Model — ANSYS MAPDL v25.2*

---

## Table of Contents

1. [USERMAT Fortran Interface](#1-usermat-fortran-interface)
2. [Constitutive Law](#2-constitutive-law)
3. [Project Architecture](#3-project-architecture)
4. [Boundary Conditions](#4-boundary-conditions)
5. [Execution Flow](#5-execution-flow)
6. [Bug History & Fixes](#6-bug-history--fixes)
7. [Command Reference](#7-command-reference)

---

## 1. USERMAT Fortran Interface

### Entry Point

```fortran
subroutine usermatps(matId, elemId, kDomIntPt, kLayer, kSectPt,
&                    ldstep, isubst, keycut,
&                    nDirect, nShear, ncomp, nStatV, nProp,
&                    Time, dTime, Temp, dTemp,
&                    stress, ustatev, dsdePl, sedEl, sedPl, epseq,
&                    Strain, dStrain, epsPl, prop, coords,
&                    var0, defGrad, dpsdePl, nIterN)
```

This subroutine is called **once per integration point per Newton-Raphson iteration** during the solution phase.

### Critical Responsibilities

| Variable | Direction | Description |
|----------|-----------|-------------|
| `stress(ncomp)` | **write** | Cauchy stress at end of substep |
| `dsdePl(ncomp,ncomp)` | **write** | Consistent tangent stiffness matrix |
| `ustatev(nStatV)` | read/write | User state variables (persistent across substeps) |
| `defGrad(3,3)` | read | Deformation gradient at end of substep |
| `prop(nProp)` | read | Material constants from TBDATA |
| `coords(3)` | read | Current integration point coordinates |

### Element Setup (PLANE182, plane stress)

- `ncomp = 3`: stress/strain components are (σ₁₁, σ₂₂, σ₁₂)
- `keyopt_3 = 0`: plane stress mode
- `nProp` = number of entries set via `mapdl.tbdata()`
- State variables declared via `mapdl.tb("STATE", matid, nStatV=N)`

### Prop Array Layout (current implementation)

| Index | Variable | Description |
|-------|----------|-------------|
| `prop(1)` | `K_mod` | Bulk/area modulus |
| `prop(2)` | `A0` | Reference area (target area) |
| `prop(3)` | `gamma0` | Cortical tension / shear stiffness |
| `prop(4)` | `Lambda0` | Pre-stress / active contractility |

> **Planned extension:** `prop(5)` = `kappa0` (perimeter stiffness, from Farhadifar model)

### DLL Loading

MAPDL loads the custom subroutine from `usermatLib.dll`. The directory containing this DLL must be set **before** launching MAPDL:

```python
import os
os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"
```

Confirmed by the string `"linked by Licensee"` appearing in MAPDL startup output.

---

## 2. Constitutive Law

### Theoretical Basis

Based on **Ishihara et al. (2017)** *Physical Review E* — a continuum field theory for epithelial monolayers derived from vertex model energy:

$$E = \sum_\alpha \left[ K_\alpha (A_\alpha - A_0)^2 + \gamma_\alpha L_\alpha + \Lambda_\alpha P_\alpha \right]$$

Where $A_\alpha$ = cell area, $L_\alpha$ = perimeter, $P_\alpha$ = projected perimeter.

### Strain Energy Density (current implementation)

$$W = \frac{K_\text{mod}}{2}(J - A_0)^2 + \gamma_0 \ln J + \Lambda_0 (J - 1) - \text{pre-stress terms}$$

The Cauchy stress in plane stress, expressed in terms of the left Cauchy-Green tensor $B_{ij} = F_{ik}F_{jk}$:

$$\sigma_{ij} = p_\text{bulk} \delta_{ij} + \frac{\gamma_0}{J} B_{ij} - \gamma_0 \delta_{ij}$$

where $p_\text{bulk} = K_\text{mod}(J - A_0) + \Lambda_0$.

### Fortran Implementation

```fortran
! --- Extract material parameters from prop() array (REQUIRED — do not omit)
      K_mod   = prop(1)
      A0      = prop(2)
      gamma0  = prop(3)
      Lambda0 = prop(4)

! --- Extract deformation gradient components
      F11 = defGrad(1,1)
      F12 = defGrad(1,2)
      F21 = defGrad(2,1)
      F22 = defGrad(2,2)

! --- Kinematic quantities
      J_det = F11*F22 - F12*F21
      B11   = F11*F11 + F12*F12
      B22   = F21*F21 + F22*F22
      B12   = F11*F21 + F12*F22

! --- Stress
      p_bulk   = K_mod*(J_det - A0) + Lambda0
      gJ       = gamma0 / J_det
      sig0_ref = gamma0

      stress(1) = p_bulk + gJ*B11 - sig0_ref
      stress(2) = p_bulk + gJ*B22 - sig0_ref
      stress(3) =          gJ*B12

! --- Tangent moduli (must be recomputed each call — never freeze)
      dsdePl(1,1) = K_mod*J_det + 2.0d0*gJ*B11
      dsdePl(2,2) = K_mod*J_det + 2.0d0*gJ*B22
      dsdePl(1,2) = K_mod*J_det
      dsdePl(2,1) = K_mod*J_det
      dsdePl(3,3) = gJ * (B11 + B22) * 0.5d0
```

### Shear Ratio R

The dimensionless ratio $R$ characterizes the shear-to-bulk stiffness balance:

$$R = \frac{\gamma_0}{K_\text{mod} + 2\gamma_0}$$

| R range | Classification | Physical meaning |
|---------|---------------|-----------------|
| $R < 0.25$ | SOFT_SHEAR | Area-dominated; too compliant in shear |
| $0.25 \leq R \leq 0.60$ | PHYSICAL | Biologically realistic operating envelope |
| $R > 0.60$ | STIFF_SHEAR | Shear-dominated; unphysical stiffness anisotropy |

> The PHYSICAL band $[0.25, 0.60]$ corresponds to $\gamma_0 \in [\frac{K}{2}, 3K]$ approximately.

### Pre-stress Condition

At $F = I$ (undeformed state), $J=1$, $B_{ij} = \delta_{ij}$:

$$\sigma_{11} = K_\text{mod}(1-A_0) + \Lambda_0 + \gamma_0 - \gamma_0 = K_\text{mod}(1-A_0) + \Lambda_0$$

Setting $A_0 = 1$, $\Lambda_0 = 0$ gives $\sigma = 0$ at the reference configuration. The `sig0_ref = gamma0` subtraction cancels the $\gamma_0 B_{ij}/J$ term at $F=I$.

### Missing Terms (vs. Ishihara 2017)

| Term | Variable | Status | Notes |
|------|----------|--------|-------|
| Perimeter stiffness | `kappa0`, `prop(5)` | **Not implemented** | Needed for jamming transition |
| Shape tensor | `M_ij`, `ustatev(1..3)` | **Not implemented** | Enables viscoelastic rearrangement |
| Active contractility gradient | `Lambda0(x,y)` | **Not implemented** | Needed for wound healing models |
| Viscous relaxation | `eta`, `D_r` | **Not implemented** | Rate-dependent tissue response |

---

## 3. Project Architecture

```
D:\Projects\MAPDL\
├── run_sweep.py            # Parameter sweep engine (K_mod × gamma0 grid)
├── run_batch.py            # Batch runner for explicit YAML list
├── sweep.bat               # Windows launcher for run_sweep.py
├── configs/
│   ├── defaults.yaml       # Base config (deep-merged with all tests)
│   ├── 1x1_tension.yaml
│   ├── 4x4_shear.yaml
│   └── ...
├── mapdl_toolbox/
│   ├── config.py           # YAML loader with deep-merge & {name} substitution
│   ├── runner.py           # Single-test orchestrator
│   ├── mesh.py             # build_mesh() dispatcher → _build_2d()
│   ├── material.py         # apply_material() → mapdl.tb() + tbdata()
│   ├── boundary.py         # Named BC presets (tension, shear, biaxial)
│   ├── solver.py           # run_solution() — static, NLGEOM ON, NSUBST
│   ├── postproc.py         # extract_results() → nodal CSV + plots
│   └── compiler.py         # Fortran compile pipeline (ifx via BAT)
└── reference/
    └── USERMAT_REFERENCE.md   # This document
```

### Key Module Responsibilities

#### `config.py`
- `load_config(path)`: loads a YAML, deep-merges with `defaults.yaml`, substitutes `{name}` placeholder
- Deep merge: keys in test YAML override defaults; nested dicts merged recursively (not replaced)

#### `runner.py`
- `run_test(config_path, mapdl=None)`: accepts `str | Path | dict` — dict path used by sweep for in-memory config modification
- `_build_summary(results)`: returns dict with keys `max_displacement_x`, `min_displacement_y`, etc.
- `connect_mapdl(cfg)`: shared connection; exposed for batch/sweep use

#### `compiler.py`
- Patches `ANSUSERSHARED.BAT`: replaces `IFX_COMPILER23` → `IFX_COMPILER25` and fixes path
- Runs subprocess with `"usermat\n\n"` piped to stdin (interactive BAT prompts)
- Deletes stale DLL before compile to force full rebuild
- Returns path to compiled `usermatLib.dll`

#### `postproc.py`
- `extract_results()`: enters POST1, reads nodal displacements, writes CSV
- `_COMPONENT_MAP`: maps qty names → MAPDL component identifiers (`UX`, `UY`, `USUM`)

#### `solver.py`
- `run_solution()`: `STATIC` analysis, `NLGEOM ON/OFF` (configurable), `NSUBST(10,100,1)`, `OUTRES ALL,ALL`, `SOLVE`

---

## 4. Boundary Conditions

All BCs use `mapdl.nsel("S","LOC",axis,coord-tol,coord+tol)` with tolerance `= min(Lx,Ly) * 1e-6`. Node numbers are never hardcoded — all selections are geometry-based and mesh-density independent.

### Tension (`_tension`)

```
Left edge:  UX = 0 (axial roller — NOT all DOFs fixed)
Corner(0,0): UY = 0 (prevents rigid body rotation)
Right edge: UX = displacement_magnitude
```

### Shear (`_shear`)

```
Bottom edge: ALL = 0 (fully clamped)
Top edge:    UX = displacement_magnitude
             UY = 0  ← CRITICAL: prevents Poynting-effect false divergence
```

> **Why UY=0 on top?** In nonlinear shear, free faces develop normal displacement (Poynting effect). This is real physics, but was initially misclassified as divergence. Constraining UY=0 on the top edge eliminates this effect for classification purposes.

### Biaxial (`_biaxial`)

```
Corner(0,0): ALL = 0
Right edge:  UX = displacement_magnitude
Top edge:    UY = displacement_magnitude
```

---

## 5. Execution Flow

### Single Test

```
1. load_config(yaml_path)       → merged cfg dict
2. connect_mapdl(cfg)           → MAPDL instance (shared or new)
3. build_mesh(mapdl, cfg)       → RECTNG + LESIZE + AMESH (PLANE182)
4. apply_material(mapdl, cfg)   → TB,USER + TBDATA with prop() values
5. apply_boundary(mapdl, cfg)   → NSEL by location + D commands
6. run_solution(mapdl, cfg)     → STATIC + NLGEOM + SOLVE
7. extract_results(mapdl, cfg)  → nodal CSV + displacement plots
8. _build_summary(results)      → summary dict with max/min per qty
```

### Parameter Sweep (`run_sweep.py`)

```
1. Compile Fortran (optional --compile flag)
2. Launch single shared MAPDL instance
3. For each (K_mod, gamma0) in 7×7 grid:
   a. _build_cfg(K, g) → in-memory config dict
   b. runner.run_test(cfg, mapdl) → summary
   c. classify(converged, R, deform_ratio) → zone label
4. write_csv(results) → sweep_results.csv
5. make_heatmap(results) → sweep_heatmap.png
6. print_summary(results) → console table
7. save_representatives(results, mapdl) → re-run one per zone with full plots
```

### Classification Logic

```python
SHEAR_RATIO_LO = 0.25
SHEAR_RATIO_HI = 0.60
DEFORM_TOL     = 0.10   # max_ux / Lx must be within 10% of applied strain

def classify(converged, R, deform_ratio):
    if not converged:                         return CLASS_DIVERGED
    if abs(deform_ratio - 1.0) > DEFORM_TOL: return CLASS_DIVERGED
    if R < SHEAR_RATIO_LO:                   return CLASS_SOFT
    if R > SHEAR_RATIO_HI:                   return CLASS_STIFF
    return CLASS_PHYSICAL
```

### MAPDL Connection

```python
from ansys.mapdl.core import launch_mapdl

mapdl = launch_mapdl(
    exec_file=r"D:\ANSYS Inc\v252\ansys\bin\winx64\ansys252.exe",
    port=50052,
    start_instance=True,
)
```

---

## 6. Bug History & Fixes

### Bug 1 — `prop()` Array Never Read *(critical)*

**Symptom:** Interior nodes showed exactly `0.0` displacement (machine-exact, not approximately zero). Newton-Raphson converged in 1 iteration with no warnings.

**Root cause:** `K_mod`, `A0`, `gamma0`, `Lambda0` were declared as local Fortran variables but **never assigned from `prop()`**. All four remained exactly zero → zero stiffness → zero residual everywhere → N-R "converged" trivially. Prescribed BCs on boundary nodes still worked, hiding the error.

**Fix:**
```fortran
! Add immediately after variable declarations:
      K_mod   = prop(1)
      A0      = prop(2)
      gamma0  = prop(3)
      Lambda0 = prop(4)
```

**Lesson:** Always read props at the very top of `usermatps`. Zero stiffness is invisible because prescribed-displacement BCs apply regardless of material response.

---

### Bug 2 — F11, F12 Never Assigned *(critical)*

**Symptom:** Shear stress always zero; $B_{12} = 0$ always; shear response completely absent.

**Root cause:** A Fortran comment line was present instead of actual code:
```fortran
c --- F12 = defGrad(1,2)   ! This is a COMMENT — does nothing
```
`F11` and `F12` remained zero; `B12 = F11*F21 + F12*F22 = 0`.

**Fix:**
```fortran
      F11 = defGrad(1,1)   ! actual Fortran assignment
      F12 = defGrad(1,2)   ! actual Fortran assignment
```

**Lesson:** In fixed-form Fortran, any line beginning with `c` (column 1) is a comment and is completely ignored by the compiler. The `c ---` prefix is a common convention for commented-out code.

---

### Bug 3 — Poynting Effect Misclassified as DIVERGED

**Symptom:** After fixing Bugs 1 and 2, a full sweep classified 47 of 49 cases as DIVERGED.

**Root cause:** The `classify()` function checked `parasitic_y = max|UY| / Lx > threshold`. In nonlinear shear, free lateral faces develop normal displacement (the **Poynting effect** — a well-known, real nonlinear phenomenon). This physical response triggered the divergence criterion.

**Fix (two-part):**
1. Added `mapdl.d("ALL", "UY", 0)` on the top edge in `_shear()` to eliminate the Poynting displacement in classification runs
2. Removed `parasitic_y` parameter entirely from `classify()`

**Result:** 26 PHYSICAL, 23 SOFT_SHEAR, 0 DIVERGED across all 49 runs.

**Lesson:** Validate divergence criteria independently of real nonlinear physics. Poynting effect is not a solver error — it is correct behavior.

---

### Bug 4 — Pre-stress at Reference Configuration

**Symptom:** Non-zero residual stress at $F = I$ caused immediate divergence or spurious deformation under zero applied load.

**Root cause:** The $\gamma_0 B_{ij}/J$ term does not vanish at $F=I$ ($B_{ij}=\delta_{ij}$, $J=1$), leaving residual $\gamma_0$ on diagonal stress components.

**Fix:** Subtract `sig0_ref = gamma0` from normal stress components:
```fortran
      sig0_ref  = gamma0
      stress(1) = p_bulk + gJ*B11 - sig0_ref
      stress(2) = p_bulk + gJ*B22 - sig0_ref
```

---

### Bug 5 — Frozen Tangent Stiffness

**Symptom:** N-R required many more iterations than expected; convergence was slow or failed for large strains.

**Root cause:** `dsdePl` was computed once and held constant across N-R iterations (or substeps) rather than being updated from the current deformation state.

**Fix:** Recompute all entries of `dsdePl` from the current `J_det` and `B` tensor at every subroutine call. The tangent must be *consistent* (matching the stress update) for quadratic N-R convergence.

---

## 7. Command Reference

### Build & Run

```bat
:: Compile Fortran and run full sweep
sweep.bat --compile "D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F"

:: Run sweep without recompiling
sweep.bat

:: Run batch of explicit YAML configs
conda activate pymapdl_env
python run_batch.py configs\ --compile "D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F"

:: Run single test
python -c "
import os, sys; sys.path.insert(0,'.')
os.environ['ANS_USER_PATH']=r'D:\ANSYS Inc\v252\ansys\custom\user\winx64'
from mapdl_toolbox import runner
print(runner.run_test('configs/4x4_shear.yaml'))
"
```

### Validate Single Parameter Combo

```python
import os, sys
sys.path.insert(0, r'D:\Projects\MAPDL')
os.environ['ANS_USER_PATH'] = r'D:\ANSYS Inc\v252\ansys\custom\user\winx64'

from mapdl_toolbox.config import load_config
from mapdl_toolbox import runner

cfg = load_config('configs/4x4_shear.yaml')
cfg['material']['params']['K_mod'] = 1.0
cfg['material']['params']['gamma0'] = 0.5
print(runner.run_test(cfg))
```

### Compile Only

```python
from mapdl_toolbox.compiler import compile_usermat
dll_path = compile_usermat(r'D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F')
print("DLL:", dll_path)
```

### MAPDL Debug Session (interactive)

```python
import os
os.environ['ANS_USER_PATH'] = r'D:\ANSYS Inc\v252\ansys\custom\user\winx64'
from ansys.mapdl.core import launch_mapdl
mapdl = launch_mapdl(
    exec_file=r'D:\ANSYS Inc\v252\ansys\bin\winx64\ansys252.exe',
    port=50052
)
mapdl.prep7()
# ... build model interactively
```

### Sweep Output Files

| File | Description |
|------|-------------|
| `outputs/sweep_results.csv` | All 49 (K, γ, R, zone, converged) rows |
| `outputs/sweep_heatmap.png` | Color-coded K×γ heatmap |
| `outputs/representatives/PHYSICAL_*/` | Full plots for representative PHYSICAL run |
| `outputs/representatives/SOFT_SHEAR_*/` | Full plots for representative SOFT_SHEAR run |
| `outputs/_scratch/` | Shared MAPDL working files (non-representative runs) |

---

## 8. Next Implementation Steps

### Priority 1 — Add `kappa0` Perimeter Stiffness

Add `prop(5) = kappa0` to Fortran. This adds a term $\kappa_0 L^2$ to the energy, contributing:

$$\sigma_{ij}^\kappa = \frac{\kappa_0}{\sqrt{\det B}} \cdot \text{tr}(B) \cdot \delta_{ij}$$

Update `configs/defaults.yaml`:
```yaml
material:
  nparams: 5
  params:
    kappa0: 0.02
```

### Priority 2 — Shape Tensor State Variables (Viscoelasticity)

Store cell shape tensor $M_{ij}$ in `ustatev(1..3) = [M11, M12, M22]`. Integrate the shape tensor evolution equation each substep:

$$\dot{M} = (\nabla v - D_r) M + M (\nabla v - D_r)^T$$

This enables the tissue to exhibit stress relaxation and creep.

### Priority 3 — New BC Presets

Add to `boundary.py`:
- `relaxation`: step strain + hold for creep/relaxation experiments
- `creep`: step force application
- `cyclic_shear`: sinusoidal `UX(t) = A sin(ωt)`

### Priority 4 — Active Stress Gradient (Wound Healing)

Use `coords(1)`, `coords(2)` in Fortran to make `Lambda0` spatially varying:

```fortran
      r_wound = sqrt(coords(1)**2 + coords(2)**2)
      Lambda_local = Lambda0 * exp(-r_wound / lambda_decay)
      p_bulk = K_mod*(J_det - A0) + Lambda_local
```

---

*Last updated: 2026-03-14 | ANSYS MAPDL v25.2 | Intel oneAPI 2025 (ifx)*
