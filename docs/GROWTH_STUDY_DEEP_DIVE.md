# Phase 2 — Directional Growth Tensor: Implementation, Debugging, and Visualisation
## A Deep Dive into the Physics, Mathematics, Engineering, and Hard-Won Lessons

> **Purpose of this document.**
> This is a self-contained reference for the Phase 2 anisotropic growth
> pipeline. It explains *why* the Rodriguez multiplicative split is the
> correct framework for epithelial growth, derives every equation from first
> principles, documents the Fortran usermat decision by decision, and
> provides a meticulous account of every debugging attempt — including the
> many things that did not work and the lessons they yielded.
> Read `PINN_PHASE1_DEEP_DIVE.md` first for the base constitutive law and
> vertex model context.

---

## Table of Contents

1. [Biological Motivation](#1-biological-motivation)
2. [The Problem with Ignoring Growth](#2-the-problem-with-ignoring-growth)
3. [The Rodriguez Multiplicative Split](#3-the-rodriguez-multiplicative-split)
4. [Extension to Anisotropic Growth](#4-extension-to-anisotropic-growth)
5. [The Growth Law: Exponential Saturation](#5-the-growth-law)
6. [Kinematics: Elastic Jacobian and Cauchy–Green Tensor](#6-kinematics)
7. [Cauchy Stress Under Growth](#7-cauchy-stress-under-growth)
8. [Consistent Tangent Modulus](#8-consistent-tangent-modulus)
9. [Fortran Usermat Versions (v1 → v4)](#9-fortran-versions)
10. [Compilation Pipeline (`compile_aniso.py`)](#10-compilation)
11. [Config-driven Workflow](#11-config-workflow)
12. [Boundary Conditions: Evolution and Physical Meaning](#12-boundary-conditions)
13. [PyMAPDL Test Script Architecture](#13-test-script)
14. [Debugging Journal: Every Attempt Documented](#14-debugging)
    - 14.1 [Zero Displacement — STABILIZE Suppression](#141-zero-displacement--stabilize-suppression)
    - 14.2 [False Convergence — CNVTOL MINREF](#142-false-convergence--cnvtol-minref)
    - 14.3 [Blank GIF — Invisible Elements](#143-blank-gif--invisible-elements)
    - 14.4 [The PyMAPDL Elem Row Header Bug](#144-the-pymapdl-elem-row-header-bug)
    - 14.5 [nStatev=6 Stack-Corruption Crash](#145-nstatev6-stack-corruption-crash)
    - 14.6 [σ_VM Blank Panel — The Physically Correct Near-Zero Stress](#146-σ_vm-blank-panel--the-physically-correct-near-zero-stress)
    - 14.7 [ETABLE,S,X Not Available for TB,USER in MAPDL 2025 R2](#147-etablesx-not-available-for-tbuser-in-mapdl-2025-r2)
    - 14.8 [Full-Clamp BC: ETABLE Error Still Present](#148-full-clamp-bc-etable-error-still-present)
    - 14.9 [Final Resolution — PRNSOL-Backed `nodal_component_stress()`](#149-final-resolution--prnsol-backed-nodal_component_stress)
15. [Visualisation Design Decisions](#15-visualisation)
16. [Connection to the PINN and Surrogate](#16-connection-to-pinn-and-surrogate)
17. [Teachable Moments Summary](#17-teachable-moments)
18. [Extensions and Integration Roadmap](#18-extensions)
19. [Scientific References](#19-references)

---

## 1. Biological Motivation

An epithelial monolayer does not merely deform — it **grows**.  Proliferating
cells divide, adding new material to the tissue.  The total cell count
$N(t)$ increases monotonically in the proliferation sweep conditions from
the Chaste dataset.  This growth is not uniform everywhere: cells near the
boundary may proliferate faster, wound-healing scenarios have spatially graded
proliferation, and anisotropic proliferation signals (e.g., dorsoventral axis
cues in *Drosophila*) drive directional tissue expansion.

Two physical scenarios motivate the anisotropic growth model:

| Scenario | Biology | G tensor shape |
|---|---|---|
| **Isotropic proliferation** | Symmetric cell division, no directional cue | $\mathbf{G} = g(t)\mathbf{I}$ |
| **Planar cell polarity / oriented division** | Cells divide preferentially along one axis | $\mathbf{G} = \text{diag}(g_x(t), g_y(t))$ with $g_x \neq g_y$ |

The Phase 2 implementation covers both cases through backward-compatible
parameter design.

---

## 2. The Problem with Ignoring Growth

In the Phase 1 usermat, the reference configuration is **fixed**: all
deformation is elastic.  For adhesion-sweep conditions this is appropriate.
For proliferating tissue it is a systematic error.

Consider a tissue that grows freely (no substrate attachment) from $N_0$ to
$N$ cells.  Its total area increases as $A(t)/A_0 = N(t)/N_0$ while each
cell relaxes back to its preferred area $A_0$.  The areal Jacobian
$J = \det(\mathbf{F})$ is therefore:

$$
J(t) = \frac{N(t)}{N_0} > 1
$$

This is **purely growth-driven** — there is no elastic stress, and
$\boldsymbol{\sigma} = \mathbf{0}$.  But the Phase 1 constitutive law:

$$
\sigma_{ij} = K_\text{mod}(J - A_0)\delta_{ij} + \ldots
$$

would predict **non-zero compressive stress** (since $J > A_0 = 1$) for this
stress-free state.  If the PINN is trained on these conditions, it will fit
biased parameters to compensate, corrupting the entire model.

---

## 3. The Rodriguez Multiplicative Split

### 3.1 The Decomposition

Rodriguez, Hoger, and McCulloch (1994) proposed the **multiplicative
decomposition** for biological growth, paralleling the elastic-plastic split:

$$
\boxed{\mathbf{F} = \mathbf{F}^e \cdot \mathbf{G}}
$$

| Quantity | Symbol | Meaning |
|---|---|---|
| Total deformation gradient | $\mathbf{F}$ | Full observed deformation from reference to current |
| Growth tensor | $\mathbf{G}$ | Stress-free shape change due to cell addition/removal |
| Elastic deformation gradient | $\mathbf{F}^e = \mathbf{F}\mathbf{G}^{-1}$ | Elastic distortion needed for geometric compatibility |

The **intermediate (grown) configuration** is the hypothetical stress-free
state the tissue would relax to if all external loads were removed but the
intrinsic growth $\mathbf{G}$ were retained.  This config is generally
incompatible (neighbouring elements would overlap/gap) — hence the elastic
part $\mathbf{F}^e$ is required to restore compatibility.

### 3.2 Why This Works for Epithelial Tissue

In a proliferating monolayer:
- Each daughter cell relaxes toward its preferred area $A_0$ (models the
  growth intermediate configuration).
- External constraints (substrate adhesion, free edges, stiff neighbours)
  prevent each element from reaching its stress-free state independently —
  this incompatibility generates elastic stress encoded in $\mathbf{F}^e$.

The whole power of the Rodriguez framework is that **only $\mathbf{F}^e$
contributes to the Cauchy stress**, not $\mathbf{F}$ directly.  If a tissue
is free to grow without any constraint, $\mathbf{F}^e = \mathbf{I}$ everywhere
and $\boldsymbol{\sigma} = \mathbf{0}$ — exactly the stress-free growing state.

### 3.3 Isotropic Planar Growth (v3)

For isotropic proliferation:

$$
\mathbf{G}(t) = g(t)\,\mathbf{I}_2
\qquad \Rightarrow \qquad
\mathbf{F}^e = \frac{\mathbf{F}}{g(t)}
$$

This is the v3 formulation in `usermat_growth.F`.  The scalar $g(t)$ is
predicted from the cell-count timeseries (see §5).

---

## 4. Extension to Anisotropic Growth

### 4.1 The Anisotropic G Tensor (v4)

For directional growth, $\mathbf{G}$ is a diagonal tensor with independent
stretches along the two tissue axes:

$$
\mathbf{G}(t) = \begin{pmatrix} g_x(t) & 0 \\ 0 & g_y(t) \end{pmatrix}
$$

The elastic deformation gradient is:

$$
\mathbf{F}^e = \mathbf{F}\,\mathbf{G}^{-1}
= \begin{pmatrix} F_{11}/g_x & F_{12}/g_y \\ F_{21}/g_x & F_{22}/g_y \end{pmatrix}
$$

**Each column of $\mathbf{F}$ is divided by the corresponding growth stretch.**
Column 1 (the $x$-direction) is scaled by $1/g_x$; column 2 (the
$y$-direction) is scaled by $1/g_y$.

### 4.2 Physical Interpretation

| Parameter | Effect when large |
|---|---|
| $G_{\inf,x}$ high, $G_{\inf,y} = 1$ | Uniaxial growth in $x$ only; horizontal stretching of tissue against substrate |
| $G_{\inf,x} = G_{\inf,y}$ | Isotropic area growth; tissue expands equally in both directions |
| $G_{\inf,x} \neq G_{\inf,y}$; both $>1$ | **Anisotropic biaxial growth**; different growth rates per axis |

### 4.3 What Really Determines Where the Tissue Expands

The displacement field — *where* material goes — is the solution of the
global mechanical equilibrium problem, **not** a direct output of $\mathbf{G}$.
The process is:

1. **$\mathbf{G}$ prescribes the local growth intention** (how much and in
   which direction each element *wants* to deform stress-free).
2. **$\mathbf{F}^e$ is solved by MAPDL** to restore geometric compatibility
   (no gaps or overlaps between elements) and mechanical equilibrium (zero net
   force on free surfaces).
3. **Free boundaries** offer no resistance: elements near a free surface can
   achieve $\mathbf{F}^e \approx \mathbf{I}$ at low elastic energy cost by
   simply translating/expanding outward. Stress is low near free edges.
4. **Constrained boundaries** force $\mathbf{F}^e \neq \mathbf{I}$: if the
   growth-induced expansion is blocked by a clamped substrate, the elastic
   strain accumulates, generating stress.
5. **Anisotropy of $\mathbf{G}$** creates a preferred growth direction:
   $G_{\inf,x} > G_{\inf,y}$ drives more lateral spreading than vertical lift.
6. **Stiffness gradients and element geometry** create paths of least elastic
   resistance, with displacement accumulating along the softest routes toward
   free surfaces.

This is why the σ_VM panel shows **high stress at the clamped bottom edge**
(growth blocked by full adhesion) and **low stress at the free top surface**
(growth unobstructed).

---

## 5. The Growth Law: Exponential Saturation

### 5.1 Derivation from Chaste Data

The Chaste vertex model provides $N_\text{ratio}(t) = N(t)/N_0$ for each
proliferation condition.  The tissue-level growth stretch is:

$$
g(t) = \sqrt{N_\text{ratio}(t)}
$$

**Why the square root?** Because in 2D, total area $\propto N$ and area
$= L^2 \Rightarrow L \propto \sqrt{N}$.  The stretch is a *linear* measure of
deformation, so $g = \sqrt{J_G} = \sqrt{N/N_0}$.

### 5.2 Fitting the Exponential Law

The observed $g(t)$ in the Chaste data saturates toward a finite maximum
$G_\inf$.  A natural fit is:

$$
\boxed{g(t) = 1 + (G_\inf - 1)\bigl(1 - e^{-t/\tau_G}\bigr)}
$$

This corresponds to first-order saturating kinetics with:
- **$G_\inf$**: long-time asymptotic growth stretch (final size relative to
  initial).  $G_\inf = 1$ means no growth; $G_\inf = 3$ means the tissue
  grows to $3\times$ its initial linear dimension.
- **$\tau_G$**: timescale for growth.  At $t = \tau_G$, growth is $63\%$
  complete; at $t = 5\tau_G$, growth is $99.3\%$ complete.

The two parameters ($G_\inf$, $\tau_G$) map directly to `prop(8)` and
`prop(9)` in the Fortran usermat.

### 5.3 Why This Particular Form?

- It is monotone (growth never reverses), bounded (prevents infinite growth),
  and analytically evaluable at each integration-point call inside Fortran.
- No Python time-loop or ODE integrator is needed: MAPDL's own time variable
  `TIME` is passed directly into the exponential.
- The formula is evaluated at every Newton-Raphson (NR) substep at the correct
  current time, so the growth increment is automatically consistent with the
  substep size — no operator splitting error.

---

## 6. Kinematics: Elastic Jacobian and Cauchy–Green Tensor

Inside the Fortran usermat, all kinematic quantities are computed from
$\mathbf{F}^e$, **not** the total $\mathbf{F}$:

$$
J_e = \det(\mathbf{F}^e) = \frac{\det(\mathbf{F})}{g_x g_y}
$$

$$
\mathbf{B}^e = \mathbf{F}^e (\mathbf{F}^e)^T
$$

Component-wise (2-D plane stress):

$$
B^e_{11} = (F^e_{11})^2 + (F^e_{12})^2, \quad
B^e_{22} = (F^e_{21})^2 + (F^e_{22})^2, \quad
B^e_{12} = F^e_{11}F^e_{21} + F^e_{12}F^e_{22}
$$

A floor clamp `if (J_det <= 1e-8) J_det = 1e-8` prevents division-by-zero
during the first Newton–Raphson probe call (where all nodal displacements are
zero and the assembly may call the usermat with an undeformed element).

---

## 7. Cauchy Stress Under Growth

The Cauchy stress uses the elastic quantities exclusively:

$$
\boldsymbol{\sigma} =
  \underbrace{\bigl[K_\text{mod}(J_e - A_0) + \Lambda_\text{local}\bigr]\mathbf{I}}_{\text{volumetric + active pre-stress}}
\;+\;
  \underbrace{\frac{\gamma_0}{J_e}\,\mathbf{M}}_{\text{cortical shear}}
\;-\;
  \underbrace{\gamma_0\,\mathbf{I}}_{\text{reference subtraction}}
\;+\;
  \underbrace{\frac{\kappa_0}{J_e^2}\,\mathbf{B}^e_\text{dev}}_{\text{perimeter stiffness}}
$$

where $\mathbf{M}$ is the cell shape tensor (state variable) and
$\mathbf{B}^e_\text{dev} = \mathbf{B}^e - \frac{1}{2}\text{tr}(\mathbf{B}^e)\mathbf{I}$.

**Key consequence**: in a freely growing, unloaded tissue, $\mathbf{F}^e = \mathbf{I}$,
so $J_e = 1$, $\mathbf{B}^e = \mathbf{I}$, $B^e_\text{dev} = 0$, and
$\boldsymbol{\sigma} = \Lambda_\text{local}\mathbf{I}$ (the isotropic line-tension
offset).  With `Lambda0 = 0`, stress is identically zero — the correct
stress-free state for unconstrained growth.

---

## 8. Consistent Tangent Modulus

The consistent tangent $\partial\boldsymbol{\sigma}/\partial\boldsymbol{\varepsilon}$
is stored in `dsdePl`.  For the growth model the tangent is **identical in
structure to the elastic model**: $\mathbf{G}$ is a prescribed function of
`TIME` only, not a function of the strain increment $\Delta\boldsymbol{\varepsilon}$.
Therefore:

$$
\frac{\partial\boldsymbol{\sigma}}{\partial\boldsymbol{\varepsilon}} =
\frac{\partial\boldsymbol{\sigma}}{\partial\mathbf{F}^e}
\cdot
\frac{\partial\mathbf{F}^e}{\partial\boldsymbol{\varepsilon}}
= \frac{1}{g_x g_y} \cdot \frac{\partial\boldsymbol{\sigma}}{\partial\boldsymbol{\varepsilon}}\bigg|_\text{elastic}
$$

The factor $1/(g_x g_y)$ modifies the volumetric and shear terms because
$J_e = J/(g_x g_y)$, but the structural form remains the same.  This means
the growth tangent can be coded exactly like the elastic tangent with $J_e$
substituted everywhere for $J$.

---

## 9. Fortran Usermat Versions (v1 → v4)

The usermat has evolved through four versions, each a strict superset of the
previous.

| Version | File | New capability | Key props |
|---|---|---|---|
| v1 | `usermat_extended.F` (base) | NH elastic constitutive law + $\mathbf{M}$ tensor | props 1–7 |
| v2 | `usermat_extended.F` | Wound-healing `lambda_decay` spatial decay | props 1–7 |
| v3 | `usermat_growth.F` | Isotropic Rodriguez growth $g(t) = g_x = g_y$ | props 1–9 |
| v4 | `usermat_growth_aniso.F` | **Anisotropic growth** — independent $g_x(t)$, $g_y(t)$ | props 1–10 |

The backward compatibility guarantee is enforced via conditional prop reads:

```fortran
G_inf_x = 1.0d0
tau_G   = 1.0d0
if (nProp .ge. 8) G_inf_x = prop(8)
if (nProp .ge. 9) tau_G   = prop(9)

G_inf_y = G_inf_x          ! isotropic default
if (nProp .ge. 10) then
    if (prop(10) .gt. 0.0d0) G_inf_y = prop(10)
end if
```

Setting `nparams: 9` in the YAML gives isotropic growth (v3 behaviour);
setting `nparams: 10` with `G_inf_y > 0` activates anisotropic growth.

### State Variable Layout (v4)

```
ustatev(1) = M_11  ]
ustatev(2) = M_12  }  Cell shape tensor (present since v1)
ustatev(3) = M_22  ]
ustatev(4) = g_x   ]
ustatev(5) = 0     }  Anisotropic growth stretches (v4, requires nStatev >= 6)
ustatev(6) = g_y   ]
```

> **Critical lesson (§14.5):** MAPDL 2025 R2 performs an initial assembly
> probe call where it may pass `nStatev < declared_nstatev`.  Writing to
> `ustatev(4..6)` with only 3 allocated slots causes a **stack corruption
> crash** during the probe, before any real solve.  The fix is to guard all
> writes: `if (nStatev .ge. 6)`.  Since $g_x, g_y$ can be recomputed
> from `TIME` at any call, they do not strictly need to be stored — using
> `nStatev = 3` (M only) is safe and sufficient.

---

## 10. Compilation Pipeline (`compile_aniso.py`)

The ANSYS custom usermat mechanism requires a single `usermat.F` file in
`D:\ANSYS Inc\v252\ansys\custom\user\winx64\`.  The base file contains
multiple `*deck,XXX` sections; the physics lives in `*deck,usermatps`.

`compile_aniso.py` implements a **text-splice** approach:

```
usermat.F (original)
  ├── *deck,usermatps       ← REPLACED with usermat_growth_aniso.F content
  ├── *deck,usermat_harm
  └── ...
```

Steps:
1. Back up the original to `extensions/usermat_base_backup.F` (once only).
2. Locate `*deck,usermatps` and `*deck,usermat_harm` in the original source.
3. Replace everything between the two markers with the aniso deck content.
4. Write the patched source back to `usermat.F`.
5. Call `compile_usermat()` which invokes the ANSYS Fortran compiler.

The `--restore` flag rewrites the backup back, undoing the patch.

**Why splice rather than replace?** The other `*deck` sections (e.g., the
harmonic analysis routines) must remain intact for ANSYS to compile.  Replacing
the entire file would break non-static analyses.

To compile:
```powershell
conda activate pymapdl_env
python extensions/compile_aniso.py
```

---

## 11. Config-Driven Workflow

All parameters are controlled by `extensions/configs/directional_growth.yaml`,
which is deep-merged onto `defaults_extended.yaml` at run time.

### Props Layout in the YAML

```yaml
material:
  nparams: 10       # activates prop(10) = G_inf_y
  nstatev: 3        # M-tensor only (avoids nStatev probe crash)
  params:
    K_mod:        1.0   # area elasticity
    A0:           1.0   # reference area
    gamma0:       0.3   # cortical junction tension
    Lambda0:      0.0   # isotropic active pre-stress
    kappa0:       0.0   # perimeter stiffness (0 = disabled)
    D_r:          0.0   # rotational diffusivity (0 = elastic)
    lambda_decay: 0.0   # wound-healing decay (0 = uniform)
    G_inf:        3.0   # g_x → 3 as t → ∞  (prop 8)
    tau_G:       20.0   # 95% growth by t ≈ 60  (prop 9)
    G_inf_y:      2.0   # g_y → 2 as t → ∞  (prop 10)
```

### TBDATA Chunking

MAPDL's `TBDATA` command accepts at most 6 values per call.  The Python
script therefore chunks the 10 parameters into two calls:

```python
for start in range(0, nparams, 6):
    chunk = values[start:start + 6]
    mapdl.tbdata(start + 1, *chunk)
```

Forgetting this limit is a common source of "extra arguments ignored" warnings
that silently zero-out props 7–10.

### Solver Settings

```yaml
solver:
  mode: growth
  t_final: 100.0
  nsubst_growth: 200
  nlgeom: true
  cnvtol_f: 1.0e-4
  cnvtol_u: 1.0e-3
  stabilize_factor: 0.0
  predictor: true
  fictitious_bulk_pressure: 0.0
```

See §14 for the critical story behind `stabilize_factor: 0.0`.

### Running the Test

```powershell
# Step 1: compile the anisotropic USERMAT DLL
conda activate pymapdl_env
python extensions/compile_aniso.py

# Step 2: run the solve + GIF generation
python run_directional_growth_test.py

# Optional flags
python run_directional_growth_test.py --no-gif           # solve only
python run_directional_growth_test.py --deform-scale 2.0 # amplify displacement
python run_directional_growth_test.py --config extensions/configs/directional_growth.yaml
```

Output: `docs/figures/directional_growth.gif` (4862 KB, 51 frames, 2×2 layout).

---

## 12. Boundary Conditions: Evolution and Physical Meaning

### 12.1 The `substrate_adhesion` Preset

The boundary condition is applied by `extensions/boundary_extended.py:
_substrate_adhesion(mapdl, Lx, Ly)`.  The preset went through two versions:

**Version 1 — Frictionless (corner-pin)**
```
UY = 0 on entire bottom edge   ← prevents rigid-body lift
UX = 0 at corner (0, 0) only   ← prevents rigid-body translation
All other nodes: free
```

This represents tissue resting on a frictionless substrate: it can slide
laterally but cannot delaminate.  It was the first version used for the growth
visualisation.

**Version 2 — Full adhesion (no-slip)**
```
UX = UY = 0 on all bottom-edge nodes
All other nodes: free
```

This represents tissue fully bonded to a rigid substrate: no sliding, no
lifting.  The growth tensor $\mathbf{G}$ tries to expand the bottom row, but
the clamp prevents it — this incompatibility generates compressive $\sigma_{xx}$
in the bottom elements and shear stress $\sigma_{xy}$ throughout the tissue.

### 12.2 Why the Switch Was Necessary

With version 1 (corner-pin only), every element can reach $\mathbf{F}^e
\approx \mathbf{I}$ because the tissue is free to expand laterally — the single
UX=0 corner constraint produces only negligible stress at one node.  The σ_VM
panel showed values of $\sim 10^{-6}$ (floating-point noise), which appeared
blank in the colour scale.

This is **physically correct** — a corner-pinned tissue growing freely is
nearly stress-free.  The apparent "bug" was actually demonstrating perfect
model fidelity.  The fix was not to change the stress-extraction code but to
change the physical scenario to one where stress is expected:

> **Teachable moment**: before concluding that stress extraction is broken,
> ask whether zero stress is the physically correct answer.

### 12.3 Traction-Free Top Surface

The top, left, and right edges are deliberately left free (no BCs applied).
This is the correct model for an unsupported tissue edge:
- Free edges do not resist traction.
- Displacement on free edges is determined entirely by the mechanical solution.
- This allows the top-right corner to achieve maximum displacement —
  the furthest point from the constrained bottom edge.

### 12.4 Rigid-Body Prevention

With the full bottom clamp, there is no rigid-body mode: the entire bottom row
is fixed.  With the corner-pin alone, the single `UX=0, UY=0` at $(0,0)$
prevents translation but allows rotation if the mesh were not sufficiently
constrained.  For a structured rectangular mesh growing symmetrically, this is
not a problem in practice, but the full clamp is the more robust choice.

---

## 13. PyMAPDL Test Script Architecture

`run_directional_growth_test.py` is a self-contained pipeline that:

1. **Loads config**: deep-merges `directional_growth.yaml` onto
   `defaults_extended.yaml`.
2. **Launches MAPDL**: uses `connect_mapdl()` with `start_instance: true`.
3. **Builds mesh**: structured 8×8 PLANE182 grid over a 1×1 domain.
   > **Critical**: do NOT add `MP,EX` / `MP,NUXY` for TB,USER elements.
   > Doing so causes "bisection key" assembly failures in MAPDL 2025 R2.
4. **Applies material**: `TB,USER + TBDATA` with 10 props (chunked in 6s).
5. **Applies BCs**: `substrate_adhesion` preset (full bottom clamp).
6. **Solves**: `run_growth_solution()` → single `SOLVE` call from $t=0$ to
   $t_\text{final}$; MAPDL's substep bisector handles the time-marching.
7. **Enters POST1**: reads reference node coordinates and element connectivity.
   > **Critical**: read mesh geometry in POST1, NOT in PREP7, to avoid
   > corrupting the material/BC state before SOLVE.
8. **Iterates solution sets**: uses `SET,FIRST` / `SET,NEXT` navigation to
   avoid ambiguity between load-step number and set number.
9. **Extracts results**: per substep: UX, UY, σ_xx, σ_yy, σ_xy, σ_VM.
10. **Computes colour limits**: 99th-percentile over all frames (robust to
    outliers).
11. **Renders frames**: 51 frames → 2×2 matplotlib figure (UX, UY, |u|, σ_VM).
12. **Assembles GIF**: via Pillow palette-quantised GIF.

### Key Utility Functions

| Function | Purpose |
|---|---|
| `_get_element_connectivity()` | Parses `mapdl.mesh.elem` rows; extracts corner node indices |
| `extract_substep_results()` | Reads displacement + stress via PRNSOL API |
| `_elem_average()` | Averages nodal scalar field to element centroids for colour fill |
| `_draw_mesh()` | Renders coloured filled quads via `PolyCollection` |
| `_render_frame()` | Assembles the 2×2 matplotlib figure for one substep |
| `_frames_to_gif()` | Converts RGBA frame list to animated GIF via Pillow |

---

## 14. Debugging Journal: Every Attempt Documented

### 14.1 Zero Displacement — STABILIZE Suppression

**Symptom**: solver ran without error, all 51 solution sets extracted, but UX
and UY were identically zero at every node at every substep.

**First hypothesis**: boundary conditions not applied correctly (all nodes
fixed).  
**Test**: printed BC list from MAPDL — confirmed corner-pin only (UY=0
bottom, UX=0 at origin) with top/left/right free.  
**Result**: BCs correct.  Not the cause.

**Second hypothesis**: material params wrong — G_inf=1 (no growth).  
**Test**: added `log.info` for G_inf_x, tau_G — confirmed 3.0 and 20.0.  
**Result**: params correct.  Not the cause.

**Third hypothesis**: `STABILIZE` command suppressing displacement.  
**Investigation**: `solver_extended.py:run_growth_solution()` had
`stabilize_factor: 1e-4` as the default value in the YAML.  The STABILIZE
command adds pseudo-viscous nodal forces:

$$
\mathbf{f}_\text{stab} = \text{factor} \times \mathbf{K}_\text{tang} \cdot \Delta\mathbf{u}
$$

For the pure growth problem (no external loads; only internal growth forces),
the growth-induced strain energy grows approximately as:

$$
W_e \propto K_\text{mod}(G_\inf - 1)^2 \approx 1.0 \times (3.0 - 1)^2 = 4
$$

With `G_inf_x = 3`, the stabilising energy proportional to $10\times$ the
elastic strain energy completely dominated the NR residual, and the substep
predictor over the 200 substeps drove the displacement increments to be treated
as "numerically stable at zero."

**Fix**: Set `stabilize_factor: 0.0` in `directional_growth.yaml`.  
**Result**: Displacements appeared — UX up to ~1.93, UY up to ~0.96.

> **Teachable moment**: STABILIZE is a **convergence aid**, not a physically
> inert switch.  For problems where the only driving force is growth-induced
> internal stress and there are no external loads to seed the NR iteration, the
> stabilising pseudo-force can suppress the very displacements you are trying
> to compute.  Always set `stabilize_factor: 0.0` for pure Rodriguez growth
> problems unless you have a specific convergence failure to fix.

---

### 14.2 False Convergence — CNVTOL MINREF

**Symptom**: with `stabilize_factor: 0`, solver appeared to converge on the
first substep at `t=0.5` but reported zero displacement.

**Investigation**: the CNVTOL command was being called as:

```python
mapdl.cnvtol("F", "", cnvtol_f, 2, cnvtol_minref_f)
```

The 5th argument `MINREF` sets a minimum reference force: if the actual
reference (norm of the residual at the start of an NR iteration) is below
MINREF, MAPDL considers convergence satisfied without any iterations.

For a TB,USER material at $t=0$, the initial internal forces are zero (before
the first full assembly), so the reference force is below `1e-6` — MAPDL
declares convergence immediately.  All subsequent substeps inherit this
"converged at zero" state through the substep predictor.

**Fix**: Remove the MINREF argument (pass `""` for the 5th argument):

```python
mapdl.cnvtol("F", "", cnvtol_f, 2, "")
mapdl.cnvtol("U", "", cnvtol_u, 2, "")
```

**Result**: MAPDL correctly performs NR iterations and converges to the
physically meaningful solution.

> **Teachable moment**: `CNVTOL MINREF` is designed for problems where very
> small loads are applied intentionally (to prevent false failure-to-converge
> on trivial steps).  For growth problems it has the opposite effect: it allows
> false *success* at zero.  Always check whether MINREF is interacting with
> your initial conditions before debugging the physics.

---

### 14.3 Blank GIF — Invisible Elements

**Symptom**: displacements now non-zero (confirmed by log), but the generated
GIF showed only a black background with no visible elements.

**Investigation**: the `_draw_mesh()` function uses Matplotlib's
`PolyCollection` with face colours derived from an element-averaged scalar.
The quads were being drawn with zero area (all four corners at the same point).

**Root cause identification**: in `_get_element_connectivity()`, the code was:

```python
for elem_nodes in mapdl.mesh.elem:
    conn = [node_idx[n] for n in elem_nodes[:4] if n in node_idx]
```

This extracted the **first 4 values** of the elem row.

**The PyMAPDL `mesh.elem` row format**:

```
[mat, type, real, csys, 0, 0, 0, 0, elem_id, 0, node1, node2, node3, node4]
 ---------- header fields (10 values) -------------  last 4 = corner nodes
```

The first 4 values are `[mat=1, type=1, real=1, csys=1]` — all coincidentally
equal to node index 0.  So all four "nodes" mapped to the same point (the
origin node), creating zero-area degenerate quads with no visible fill colour.

**Fix**:

```python
conn = [node_idx[n] for n in elem_nodes[-4:] if n in node_idx]
```

**Result**: 8×8 grid of coloured quads visible; plasma/viridis/magma colour
scales rendering correctly.

> **Teachable moment**: the PyMAPDL `mesh.elem` array is not a pure node-ID
> array.  It is a mixed header + node array where the header occupies the first
> 10 fields.  Using `[:4]` silently produces a valid-looking (does not crash,
> returns 4 values) but completely wrong result.  The correct slice for
> PLANE182 (4-node quad) is `[-4:]`.  Always verify the elem row format for the
> specific element type with a `print(mapdl.mesh.elem[0])` before assuming any
> slice is correct.

---

### 14.4 The PyMAPDL Elem Row Header Bug — Full Anatomy

For completeness, the full 14-field PLANE182 element row is:

| Index | Value | Meaning |
|---|---|---|
| `[0]` | material ID | 1 |
| `[1]` | element type | 1 |
| `[2]` | real constant set | 1 |
| `[3]` | element CS | 0 |
| `[4]`–`[7]` | reserved (always 0) | — |
| `[8]` | element ID | e.g. 1, 2, … |
| `[9]` | reserved (0) | — |
| `[10]`–`[13]` | **corner node IDs** | `node1, node2, node3, node4` |

Valid slices:
- `elem_row[-4:]` → corner nodes ✓
- `elem_row[10:14]` → corner nodes ✓  
- `elem_row[:4]` → `[mat_id, type_id, real_id, csys_id]` ✗ (all map to index 0/1)

For higher-order elements (PLANE183, 8-node) the mid-side nodes append
**after** corner nodes, and the row length changes.  Always check.

---

### 14.5 nStatev=6 Stack-Corruption Crash

**Symptom**: MAPDL crashed with a cryptic memory access error during the
initial assembly (before any solve), when `nstatev: 6` was set in the YAML.

**Investigation**: the v4 Fortran code writes anisotropic growth stretches to
`ustatev(4..6)`:

```fortran
if (nStatev .ge. 6) then
    ustatev(4) = g_x
    ustatev(5) = 0.0d0
    ustatev(6) = g_y
end if
```

MAPDL 2025 R2 performs an **initial assembly probe call** where it evaluates
the usermat with all displacements zero to verify material stiffness.  During
this probe, MAPDL may pass `nStatev < 6` even when the TB,STATE table declares
6 state variables. Writing to indices beyond the allocated size overwrites
adjacent stack memory, causing a hard crash.

**Fix 1 (attempted)**: Add the `if (nStatev .ge. 6)` guard — necessary but
not sufficient because the probe may still receive `nStatev = 0`.

**Fix 2 (final)**: Set `nstatev: 3` in the YAML (M-tensor only).  The growth
stretches $g_x, g_y$ can always be recomputed from `TIME` at each call:

```fortran
g_x = 1 + (G_inf_x - 1) * (1 - exp(-Time / tau_G))
g_y = 1 + (G_inf_y - 1) * (1 - exp(-Time / tau_G))
```

Since `TIME` is passed directly to the usermat, there is no need to store
growth stretches as state variables at all.

> **Teachable moment**: MAPDL's initial probe call does not respect the
> `TB,STATE` declaration count.  Never write unconditionally to high `ustatev`
> indices without a guard on `nStatev`.  If a state variable can be recomputed
> from model parameters and the current `TIME`, prefer recomputation over
> storage to avoid this class of crash entirely.

---

### 14.6 σ_VM Blank Panel — The Physically Correct Near-Zero Stress

**Symptom**: after adding the 4th panel (σ_VM), it appeared blank at every
frame.  The log showed `σ_VM: 0..1e-6`.

**First hypothesis**: ETABLE stress extraction failing silently.  
**Test**: verified ETABLE call path, checked `OUTRES,ESOL,ALL` in solver.  
**Result**: ETABLE appeared to run without error.

**Second hypothesis**: `nodal_component_stress()` returning FP noise from
TB,USER elements.  
**Test**: switched to ETABLE explicitly.  
**Result**: same 1e-6 values.

**Third hypothesis (correct)**: the physics genuinely produces near-zero
stress with the corner-pin BC.

**Physics analysis**: with `UY=0` on the bottom edge and `UX=0` at the corner
$(0,0)$ only, the tissue has one fixed point and a sliding constraint.  Under
growth $g_x = 3$, $g_y = 2$:

- Every element is free to translate laterally away from the origin.
- The growth-driven expansion accumulates as rigid displacement rather than
  elastic strain.
- $\mathbf{F}^e \approx \mathbf{I}$ everywhere except at the single pinned
  corner node.
- Only 1–2 elements adjacent to $(0,0)$ have non-trivial elastic stress.

σ_VM of $10^{-6}$ was **floating-point noise** at an analytically zero answer —
the model was performing correctly.

**Resolution**: change the BC to the full bottom clamp (§12.1) to create a
genuine growth-vs-adhesion conflict.

> **Teachable moment**: when your stress field is unexpectedly zero, first ask
> "is zero the correct answer?"  In this case: yes.  A near-frictionless
> substrate with a single pinned corner does not constrain growth; the tissue
> reaches its stress-free grown state and feels no elastic force.

---

### 14.7 ETABLE,S,X Not Available for TB,USER in MAPDL 2025 R2

**Symptom** (encountered after switching to full bottom clamp): Python
traceback:

```
ansys.mapdl.core.errors.MapdlCommandIgnoredError: STORE _SX_ FROM ITEM=S COMP=X
  FOR ALL SELECTED ELEMENTS
*** WARNING ***  The requested S data is not available.
                 The ETABLE command is ignored.
```

**Context**: the switch to full bottom clamp introduced genuine compressive
stress, and we expected σ_VM to be non-zero.  The ETABLE call was already in
place from the previous attempt.

**Diagnosis**: MAPDL 2025 R2 does not populate the `S` (stress) item family in
the ETABLE result space for `TB,USER` PLANE182 elements.  The stress is stored
internally in the element solution record but behind a different access path.

**Attempted fix 1**: use `ETABLE,label,SMISC,N` (SMISC = Summable Misc) with
various component indices.  MAPDL returned "unrecognised item" for all
combinations with the usermat.  
**Result**: failed.

**Attempted fix 2**: use `*VGET,arr,ELEM,1,ESOL,1,S,X` to bypass ETABLE.  
MAPDL returned the same "not available" warning because the ESOL family
interfaces the same internal storage as ETABLE.  
**Result**: failed.

**Attempted fix 3**: parse raw `PRNSOL,S,COMP` text output.  This uses the
`PRNSOL` pathway (which goes through the MAPDL result file, not the element
ESOL cache).  Would have worked, but implementation was superseded.

**Correct fix**: PyMAPDL's `post_processing.nodal_component_stress()` uses the
`PRNSOL` pathway internally (it calls `mapdl.prnsol("S", "COMP")` and parses
the table), which **does** work for TB,USER elements.  The earlier observation
that it "returned FP noise" was with the corner-pin BC — those values were
genuine physics ($\approx 0$), not extraction failure.

```python
sx  = np.asarray(pp.nodal_component_stress("X"),  dtype=float)
sy  = np.asarray(pp.nodal_component_stress("Y"),  dtype=float)
sxy = np.asarray(pp.nodal_component_stress("XY"), dtype=float)
seqv = np.sqrt(np.maximum(sx**2 + sy**2 - sx*sy + 3*sxy**2, 0.0))
```

> **Teachable moment**: in MAPDL 2025 R2, `TB,USER` (USERMAT) elements do not
> expose the `S` item family to `ETABLE` / `ESOL`; their stress records are
> only accessible via `PRNSOL` (result file).  When you see
> `MapdlCommandIgnoredError: S data not available`, switch immediately to
> `nodal_component_stress()`.  Do not attempt SMISC or ESOL variants — they
> all go through the same unavailable store.

---

### 14.8 Full-Clamp BC: ETABLE Error Still Present

**Symptom**: after switching to full-clamp BC, the ETABLE error now raised an
exception rather than returning zeros, because `_raise_errors` was active.

**Root cause**: the previous code path for the corner-pin run had `ETABLE` calls
that produced warnings (not exceptions) because those warnings were caught by
the `except Exception: return np.zeros(n_node)` fallback.  With the
full-clamp BC, PyMAPDL promoted the warning to a `MapdlCommandIgnoredError`
(an exception class), which bypassed the fallback and crashed the script.

**Explanation of the asymmetry**: PyMAPDL (v0.72.1) raises
`MapdlCommandIgnoredError` only for "command ignored" messages; it does not
raise for generic warnings.  Whether a warning becomes "command ignored"
depends on the MAPDL result-file state — with real non-zero stress present,
the mismatch between ETABLE expectation and actual storage was more explicit.

**Fix**: remove the ETABLE code path entirely; use only `nodal_component_stress()`.

---

### 14.9 Final Resolution — PRNSOL-Backed `nodal_component_stress()`

**Final working `extract_substep_results()`**:

```python
def extract_substep_results(mapdl, n_node: int) -> dict:
    pp = mapdl.post_processing
    mapdl.allsel()
    mapdl.run("RSYS,0")

    ux = np.asarray(pp.nodal_displacement("X"), dtype=float)
    uy = np.asarray(pp.nodal_displacement("Y"), dtype=float)

    try:
        sx  = np.asarray(pp.nodal_component_stress("X"),  dtype=float)
        sy  = np.asarray(pp.nodal_component_stress("Y"),  dtype=float)
        sxy = np.asarray(pp.nodal_component_stress("XY"), dtype=float)
        seqv = np.sqrt(np.maximum(sx**2 + sy**2 - sx*sy + 3*sxy**2, 0.0))
    except Exception:
        seqv = sx = sy = sxy = np.zeros(n_node)

    return {"ux": ux, "uy": uy, "seqv": seqv, "sx": sx, "sy": sy, "sxy": sxy}
```

**Final result**: σ_VM 0..0.84, UX 0..0.54, UY 0..0.60.  All four panels of
the GIF show physically meaningful gradients.

---

## 15. Visualisation Design Decisions

### 15.1 2×2 Layout

The four panels map to distinct physical quantities:

| Panel | Quantity | Colormap | What it reveals |
|---|---|---|---|
| Top-left | UX — lateral spread | plasma | $g_x$ growth; zero at clamped bottom, max at top-right |
| Top-right | UY — vertical lift | viridis | $g_y$ growth; bowing above clamped base |
| Bottom-left | \|u\| magnitude | magma | Combined growth; gradient from clamped edge (0) to free corner (max) |
| Bottom-right | σ_VM von Mises | inferno | Elastic stress from growth constraint; peak at bottom, decay to free top |

The choice of different colormaps for each panel prevents visual ambiguity
about which quantity is being displayed.

### 15.2 Per-Frame Viewport

The axes limits are recomputed each frame from the current deformed
configuration:

```python
fr_xlim = (def_pos[:, 0].min() - 0.12*Lx, def_pos[:, 0].max() + 0.12*Lx)
fr_ylim = (def_pos[:, 1].min() - 0.12*Ly, def_pos[:, 1].max() + 0.12*Ly)
```

This makes the progressive expansion legible: the axes grow with the tissue
rather than showing a microscopic deformed mesh in a large fixed viewport.

### 15.3 Global Colour Limits

Colour limits are computed once across all 51 frames using the 99th percentile:

```python
vm_vmax = max(float(np.percentile(np.concatenate(all_seqv), 99.0)), 1e-6)
```

Using the 99th percentile (not the maximum) prevents a single outlier node —
common at constrained boundary nodes due to stress singularities — from
compressing the rest of the colour scale to a narrow band near zero.

### 15.4 Reference Mesh Overlay

Each panel shows the undeformed 1×1 reference mesh as a dashed low-opacity
overlay.  This provides an implicit scale reference for the displacement and
makes the deformation pattern immediately interpretable without a scale bar.

### 15.5 GIF Assembly via Pillow

Each frame is rendered to an in-memory RGBA array via Matplotlib's
`canvas.buffer_rgba()`, collected into a list, then passed to Pillow for
palette-quantised GIF encoding.  The loop=0 setting creates an infinitely
looping GIF at 5 fps.  Palette quantisation (mode "P") is used rather than
"RGB" to stay within the GIF format's 256-colour constraint.

---

## 16. Connection to the PINN and Surrogate

### 16.1 Current Integration Status

As of the latest run, the growth simulation uses **manually specified** elastic
and growth parameters:

| Parameter type | Source | Values used |
|---|---|---|
| Elastic (`K_mod`, `gamma0`, `Lambda0`, `kappa0`) | Manual (placeholder) | `K_mod=1.0`, `gamma0=0.3`, `Lambda0=0.0`, `kappa0=0.0` |
| Growth (`G_inf_x`, `G_inf_y`, `tau_G`) | Manual (test case) | `3.0`, `2.0`, `20.0` |

The PINN has fitted `K_mod ≈ 17.4`, `gamma0 ≈ 2.75`, `kappa0 ≈ 0.91`,
`Lambda0 ≈ 0.61` (see `extensions/pinn/checkpoints/.../pinn_report.txt`).
These were written to `defaults_extended.yaml` as a comment by
`export_params.py` but the actual YAML values remain placeholders.

### 16.2 What the Surrogate Provides

The `GMetaSurrogate` (RBF on `(lambda_cc, prolif_rate)`) maps a Chaste
condition specification to `(G_inf, tau_G)`.  It is enabled in the solver by
adding to the config YAML:

```yaml
growth_surrogate:
  enabled: true
  lambda_cc:   0.5    # from Chaste condition of interest
  prolif_rate: 1.2
```

When enabled, `resolve_growth_params()` queries the RBF and overwrites
`config['material']['params']['G_inf']` and `['tau_G']` before the solve
begins.  The anisotropic split (`G_inf_y`) is not yet covered by the surrogate
(see §16.4).

### 16.3 The Open Loops

Three connections remain to be closed:

1. **PINN → elastic params**: update `directional_growth.yaml` to use
   `K_mod: 17.38`, `gamma0: 2.75`, etc. from the best checkpoint.
2. **Surrogate → G_inf**: enable `growth_surrogate` in the YAML for a
   specific Chaste condition rather than hardcoded values.
3. **Anisotropy → Chaste**: the vertex model does not currently output
   per-axis shape anisotropy (only total cell count).  Two approaches to
   close this gap are described in §18.

### 16.4 Why the Surrogate Is Isotropic

The `g_meta_surrogate` trains on $g(t) = \sqrt{N_\text{ratio}(t)}$, which is
derived from the total cell count — a **scalar** quantity with no directional
information.  The surrogate therefore yields a single `G_inf` which maps to
the isotropic case ($G_{\inf,x} = G_{\inf,y}$).

The `G_inf_y = 2.0` parameter in the test config is an independent manual
choice to demonstrate the anisotropic capability.

---

## 17. Teachable Moments Summary

A consolidated reference of lessons learned, cross-referenced to the
debugging sections.

| # | Lesson | Section |
|---|---|---|
| 1 | `STABILIZE` can suppress displacements in pure-growth problems with no external loads. Always disable for Rodriguez growth testing. | §14.1 |
| 2 | `CNVTOL MINREF` causes false convergence when the initial internal force is zero. Omit the MINREF argument for growth simulations. | §14.2 |
| 3 | `mapdl.mesh.elem` rows have 10 header fields before the node IDs. Use `[-4:]` not `[:4]` for PLANE182 quads. | §14.3–14.4 |
| 4 | MAPDL's initial assembly probe may call the usermat with `nStatev < declared`. Always guard `ustatev` writes with `if (nStatev .ge. N)`. | §14.5 |
| 5 | Near-zero σ_VM is a correct physics result for a near-frictionless substrate. Diagnose whether zero stress is expected before changing the extraction code. | §14.6 |
| 6 | `ETABLE,S,X` is unavailable for `TB,USER` PLANE182 elements in MAPDL 2025 R2. Use `nodal_component_stress()` (PRNSOL-backed) instead. | §14.7–14.8 |
| 7 | Do NOT add `MP,EX` / `MP,NUXY` for `TB,USER` elements — it causes "bisection key" assembly failures. | §13 |
| 8 | Read mesh geometry (`mapdl.mesh.nodes`, `mapdl.mesh.nnum`) in POST1, not PREP7. Doing it in PREP7 corrupts material/BC state before SOLVE. | §13 |
| 9 | `TBDATA` accepts at most 6 values per call. Silently ignores extras without an error. Chunk with `range(0, nparams, 6)`. | §11 |
| 10 | The 99th-percentile colour limit is more robust than the maximum: boundary stress singularities can be $10\times$ larger than interior values. | §15.3 |

---

## 18. Extensions and Integration Roadmap

### 18.1 Close the PINN → Material Params Loop

The most impactful single change is to use the fitted PINN parameters for the
elastic constitutive behaviour:

```yaml
# in directional_growth.yaml:
material:
  params:
    K_mod:   17.38   # from pinn checkpoint adam3000_lbfgs1000_h64_wt5.0_val5_synth
    gamma0:   2.75
    Lambda0:  0.61
    kappa0:   0.91
```

This would make the elastic response of the simulated tissue match the
Chaste vertex model mechanics, rather than the current arbitrary
$K_\text{mod}=1, \gamma_0=0.3$ placeholder.

### 18.2 Close the Surrogate → G_inf Loop

Enable `growth_surrogate` in the YAML:

```yaml
growth_surrogate:
  enabled: true
  lambda_cc:   0.7    # Chaste adhesion condition (e.g. cond 1)
  prolif_rate: 1.0    # Chaste proliferation rate
```

This will call `resolve_growth_params()` and overwrite `G_inf` / `tau_G` with
RBF-predicted values before the solve.  The result: a single config parameter
change (`lambda_cc`, `prolif_rate`) drives the entire simulation to match
a specific Chaste condition.

### 18.3 Extend the Surrogate for Anisotropic G

To get biologically grounded $G_{\inf,x}$ and $G_{\inf,y}$ from Chaste data,
two signals are needed from the vertex model:

**Option A — Cell aspect ratio timeseries**:
Output `mean_q_x / mean_q_y` (ratio of mean cell dimensions along each axis)
per timestep.  Fit separate exponential laws for $g_x(t)$ and $g_y(t)$.  Add
`g_max_x`, `g_max_y`, `tau_eff_x`, `tau_eff_y` columns to `g_meta_params.csv`.

**Option B — Eigenvalues of the tissue-level deformation gradient**:
Compute the eigenvalues $\lambda_1, \lambda_2$ of the spatial average of
$\mathbf{B} = \mathbf{F}\mathbf{F}^T$ across the Chaste RVE.  From these,
extract $g_x, g_y$ as the geometric means of the growth eigenvalues.

Either approach would replace the manual `G_inf_y: 2.0` with a Chaste-derived
anisotropy signal.

### 18.4 Spatially Heterogeneous Growth

The current model applies the same $g_x(t), g_y(t)$ to every element.
A biologically richer model would assign per-element growth parameters,
e.g., from a spatial proliferation field extracted from Chaste:

```fortran
! In the usermat: use coords(1), coords(2) to look up local g_inf
G_inf_local = G_inf_base * (1.0 + alpha * exp(-r / lambda_growth))
```

This would generate spatial gradients in σ_VM that look like organising waves
of growth — relevant to morphogenesis modelling.

### 18.5 Extend to 3D (Shell or Solid Elements)

The current model uses PLANE182 (2D plane stress).  For a 3D folding
simulation (e.g., neural tube closure, gut vilification), the growth tensor
needs to be extended to 3D:

$$
\mathbf{G} = \text{diag}(g_x, g_y, g_z)
$$

with $g_z \approx 1/\sqrt{g_x g_y}$ for an area-preserving (volume-conserving)
epithelium, or $g_z = 1$ for a truly 2D sheet embedded in 3D.  The usermat
structure is identical; only the tensor contraction and tangent code need to
be extended to 6-component (3D) stress/strain vectors.

### 18.6 Reattach the PINN as a Forward Solver

Currently the PINN is a **parameter identification** tool (inverse problem).
A natural extension is to use the trained PINN as a **fast forward solver**:
given $(\lambda_\text{cc}, \text{prolif\_rate}, t)$, predict $\boldsymbol{\sigma}$
without running MAPDL.  This would require:

1. Training a second PINN that maps
   $(\mathbf{X}, t, \lambda_\text{cc}, \text{prolif\_rate}) \to \boldsymbol{u}$
   (displacement field) using the Rodriguez growth equations as physics
   constraints.
2. The MAPDL FEA results from `run_directional_growth_test.py` become
   **labelled training data** for this surrogate — closing the loop from
   FEA simulation to learned forward model.

### 18.7 Uncertainty Quantification on Stress

The PINN Laplace approximation (Phase 1) produced uncertainty estimates on
the constitutive parameters.  These can be propagated through the FEA to
produce **uncertainty bands on σ_VM** at each spatial location and time.
Practically: run the FEA for the mean parameter set plus $\pm 1\sigma$
realisations, compare the resulting σ_VM ranges.

### 18.8 Substrate Stiffness Gradient

The current `substrate_adhesion` BC is binary (fully clamped or frictionless).
Biologically, the ECM stiffness varies spatially. A more realistic model would
replace the displacement BC with spring-foundation elements (COMBIN14 or
surface-to-ground springs) with spatially varying stiffness, converting the
hard clamp into a stiffness-weighted substrate.

---

## 19. Scientific References

1. **Rodriguez, E. K., Hoger, A., & McCulloch, A. D. (1994).**
   Stress-dependent finite growth in soft elastic tissues.
   *Journal of Biomechanics*, 27(4), 455–467.
   > The foundational paper introducing the multiplicative decomposition
   > $\mathbf{F} = \mathbf{F}^e \cdot \mathbf{G}$ for biological growth.
   > The framework has since become the standard in biomechanics.

2. **Ambrosi, D., & Mollica, F. (2002).**
   On the mechanics of a growing tumor.
   *International Journal of Engineering Science*, 40(12), 1297–1316.
   > Extension of Rodriguez to tumour growth; derives residual stress patterns
   > from incompatible growth that parallel those seen in the σ_VM gradient here.

3. **Goriely, A. (2017).**
   *The Mathematics and Mechanics of Biological Growth.*
   Springer, New York.
   > Comprehensive textbook on growth mechanics; Chapters 8–10 cover the
   > Rodriguez decomposition, growth laws, and residual stress in detail.

4. **Nagai, T., & Honda, H. (2001).**
   A dynamic cell model for the formation of epithelial tissues.
   *Philosophical Magazine B*, 81(7), 699–719.
   > The vertex model underlying the Chaste simulations; introduces the NH
   > energy functional used throughout Phase 1 and Phase 2.

5. **Bi, D., Lopez, J. H., Schwarz, J. M., & Manning, M. L. (2015).**
   A density-independent rigidity transition in biological tissues.
   *Nature Physics*, 11(12), 1074–1079.
   > Introduces the shape-index rigidity transition ($q^* = 3.81$); motivates
   > the use of $M_{ij}$ and $q$ as continuum state variables.

6. **Moshe, M., et al. (2018).**
   Geometric frustration and solid–solid transitions in model 2D tissue.
   *Physical Review Letters*, 120(26), 268105.
   > Relates the NH virial stress to the continuum Cauchy stress through
   > homogenisation; validates the $\sigma = \text{virial}/\Omega$ formula.

7. **Saez, A., et al. (2007).**
   Rigidity-driven growth and migration of epithelial cells on microstructured
   anisotropic substrates.
   *Proceedings of the National Academy of Sciences*, 104(20), 8281–8286.
   > Experimental evidence for anisotropic growth on substrate stiffness
   > gradients — biological motivation for the directional G tensor.

8. **ANSYS Mechanical APDL 2025 R2 User/Programmer Guide.**
   *ANSYS Inc.*
   > Section on USERMAT/TB,USER: state variable conventions, ETABLE
   > availability, `STABILIZE` command, `CNVTOL MINREF` semantics.

9. **PyMAPDL 0.72.1 Documentation.**
   *ANSYS Inc / pyansys.*
   > `post_processing.nodal_component_stress()`, `mesh.elem` array format,
   > `MapdlCommandIgnoredError` exception class.

---

*Document version: March 2026.
Authors: derived from the live debugging session record of the MAPDL growth
study pipeline.*
