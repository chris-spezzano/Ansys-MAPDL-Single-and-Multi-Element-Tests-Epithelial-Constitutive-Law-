# Phase 2 — Rodriguez Growth Tensor Implementation
## A Deep Dive into the Physics, Mathematics, and Computational Design

> **Purpose of this document.**
> This is a self-contained reference for the Phase 2 growth tensor pipeline.
> It explains *why* the Rodriguez multiplicative split is the correct
> framework for epithelial growth, derives every equation from first principles,
> documents the Fortran implementation decision by decision, and describes the
> data-calibration and meta-surrogate workflow.
> Read `PINN_PHASE1_DEEP_DIVE.md` first for the base constitutive law and
> vertex model context.

---

## Table of Contents

1. [Why Growth Needs Special Treatment](#1-why-growth-needs-special-treatment)
2. [The Rodriguez Multiplicative Split](#2-the-rodriguez-multiplicative-split)
3. [The Growth Law: Calibrating g(t) from Chaste Data](#3-the-growth-law)
4. [Kinematics: Elastic Jacobian and Left Cauchy–Green Tensor](#4-kinematics)
5. [The Cauchy Stress Under Growth](#5-cauchy-stress-under-growth)
6. [Why M Tracks Total F, Not Fe](#6-m-tensor-choice)
7. [Fortran Implementation (`usermat_growth.F`)](#7-fortran-implementation)
8. [Backward Compatibility Design](#8-backward-compatibility)
9. [Extracting g(t) from the Chaste Corpus](#9-extracting-g)
10. [The G Meta-Surrogate: Generalising Across Condition Space](#10-meta-surrogate)
11. [Config-Driven Workflow](#11-config-workflow)
12. [Verification: Stage 8 Tests](#12-verification)
13. [Limitations and Future Extensions](#13-limitations)
14. [Scientific References](#14-references)

---

## 1. Why Growth Needs Special Treatment

In the Phase 1 USERMAT, the tissue is treated as a **non-growing elastic
solid**: the reference configuration is fixed, and all deformation is elastic.
This is appropriate for the adhesion-sweep conditions (λ_cc variation at
constant proliferation rate), where the tissue reaches a quasi-static
equilibrium.

For the proliferation-sweep conditions — especially condition 6 (2× prolif
rate) — the tissue **grows continuously**: new cells are added, increasing
total tissue area even at zero mechanical load.  If we ignore this and treat
the observed deformation gradient $\mathbf{F}$ as purely elastic, we commit
a systematic error:

- A growing tissue at rest ($\boldsymbol{\sigma} = \mathbf{0}$) has $\mathbf{F} \neq \mathbf{I}$.
- The Phase 1 model would predict non-zero stress for this configuration.
- The PINN parameters fitted to growing conditions would be biased to compensate.

The correct approach — and the one used universally in biomechanics since
Rodriguez et al. (1994) — is to **decompose** $\mathbf{F}$ into a growth part
$\mathbf{G}$ and an elastic part $\mathbf{F}^e$:

$$
\mathbf{F} = \mathbf{F}^e \cdot \mathbf{G}
$$

Only $\mathbf{F}^e$ enters the stress; $\mathbf{G}$ specifies the
stress-free growth configuration.

---

## 2. The Rodriguez Multiplicative Split

### 2.1 The General Framework

Rodriguez, Hoger, and McCulloch (1994) proposed the **multiplicative
decomposition** for biological growth.  The idea parallels the elastic-plastic
split in plasticity theory:

| Continuum mechanics | Growth mechanics |
|---|---|
| $\mathbf{F} = \mathbf{F}^e \cdot \mathbf{F}^p$ | $\mathbf{F} = \mathbf{F}^e \cdot \mathbf{G}$ |
| $\mathbf{F}^p$: plastic flow (stress-free intermediate config) | $\mathbf{G}$: growth (stress-free grown config) |
| $\mathbf{F}^e$: elastic distortion of plastically-deformed body | $\mathbf{F}^e$: elastic distortion of grown body |

The **intermediate (grown) configuration** is the configuration the body would
relax to if all external loads were removed but the growth state $\mathbf{G}$
was retained.  It is stress-free by definition.

### 2.2 Isotropic Planar Growth

For an epithelial monolayer, proliferation adds cells uniformly in-plane.
Assuming no preferred direction, $\mathbf{G}$ is **isotropic**:

$$
\mathbf{G}(t) = g(t)\, \mathbf{I}_2
$$

where $g(t) \geq 1$ is the scalar **growth stretch** and $\mathbf{I}_2$ is
the 2-D identity.  This is the simplest and most physically motivated choice
for a tissue making equal-sized daughter cells with no orientational preference.

The elastic deformation gradient follows directly:

$$
\mathbf{F}^e = \mathbf{F} \cdot \mathbf{G}^{-1} = \frac{1}{g(t)}\,\mathbf{F}
$$

This is a **scalar rescaling** of the total deformation gradient — simple to
implement in Fortran, exact, and numerically stable.

### 2.3 Physical Interpretation

Consider a tissue element in equilibrium at $t = 0$ ($\mathbf{F} = \mathbf{I}$,
$\boldsymbol{\sigma} = \mathbf{0}$).  At time $t > 0$, growth alone gives:

$$
\mathbf{F} = \mathbf{G}(t) = g(t)\,\mathbf{I}, \quad
\mathbf{F}^e = \mathbf{I}, \quad
\boldsymbol{\sigma} = \mathbf{0}
$$

The tissue has expanded area by a factor $g^2$, but the **elastic stress is
zero** — exactly the right physics for free-floating tissue with no boundary
constraints.  If the tissue boundary is clamped, $\mathbf{F}$ is constrained,
$\mathbf{F}^e \neq \mathbf{I}$, and compressive growth stresses develop.

### 2.4 The Elastic Jacobian

$$
J^e = \det(\mathbf{F}^e) = \det(\mathbf{F}) \cdot \det(\mathbf{G}^{-1}) = \frac{J}{g^2}
$$

where $J = \det(\mathbf{F})$.  In the free-growing case at $t = 0$:
$J = g^2$, $J^e = 1$ — confirming no elastic volume change.

---

## 3. The Growth Law: Calibrating g(t) from Chaste Data

### 3.1 What Measures g(t)?

A key insight determines the correct data source:

> **Cell area vs. cell count are not equivalent growth measures.**

In the Chaste vertex model, each cell maintains a *target* area $A_0 = 1$
(Nagai–Honda energy term $K(A - A_0)^2$).  When a cell divides, two daughter
cells form with area $A_0/2$ each, then grow toward $A_0$.  The mean cell area
$\langle A \rangle(t)$ therefore oscillates near $A_0$ and does **not**
reflect proliferation-driven tissue expansion.

The correct tissue-level areal Jacobian is:

$$
J_G(t) = \frac{N(t)}{N_0}
$$

where $N(t)$ is the total cell count at time $t$ and $N_0 = N(0)$.
Total tissue area $\Omega(t) \approx N(t)\, A_0$, so $J_G = \Omega(t)/\Omega_0$
is the fraction by which the tissue has grown.

The isotropic growth stretch follows:

$$
g(t) = \sqrt{J_G(t)} = \sqrt{\frac{N(t)}{N_0}}
$$

The factor of $\frac{1}{2}$ in the exponent corresponds to equal in-plane
growth in both spatial directions (2-D tissue, $\det(\mathbf{G}) = g^2$).

### 3.2 The Fitted Growth Law

We parameterise $g(t)$ with an exponential saturation form that matches the
USERMAT prop layout:

$$
\boxed{g(t) = 1 + (G_\infty - 1)\left(1 - e^{-t/\tau_G}\right)}
$$

| Parameter | Symbol | Physical meaning | USERMAT prop |
|---|---|---|---|
| Asymptotic stretch | $G_\infty$ | $g(t \to \infty)$ — maximum growth | prop(8) |
| Timescale | $\tau_G$ | 63.2% of growth achieved at $t = \tau_G$ | prop(9) |

The characteristic time $\tau_G$ uses the standard first-order time-constant
convention: at $t = \tau_G$, $g = 1 + 0.632(G_\infty - 1)$.

**Limiting cases:**
- $G_\infty = 1$: no growth, $g = 1$ always, $\mathbf{F}^e = \mathbf{F}$ — identical to Phase 1
- $G_\infty \to \infty$, $t \ll \tau_G$: linear growth $g \approx 1 + t/\tau_G$
- $G_\infty = 6.06$, $\tau_G = 802{,}060$ (condition 6): effectively linear
  across the Chaste simulation window ($T = 135$ time units $\ll \tau_G$)

### 3.3 Per-Condition Results

Derived targets from `extensions/growth/g_meta_params.csv`:

| Cond | λ_cc | prolif | g_max | τ_eff |
|------|------|--------|-------|-------|
| 0 | 0.25 | 1.0 | 5.66 | 101.8 |
| 1 | 0.70 | 1.0 | 5.66 | 101.8 |
| 2 | 1.15 | 1.0 | 5.66 | 101.8 |
| 4 | 0.70 | 0.5 | 8.59 | 66.1 |
| 5 | 0.70 | 0.75 | 8.01 | 96.7 |
| 6 | 0.70 | 2.0 | 2.08 | 89.4 |
| 7 | 0.70 | 0.0 | 1.00 | ∞ |
| 8 | 0.70 | 1.0 | 5.66 | 101.8 |

**Observation:** g_max is non-monotone in prolif_rate.  Conditions 4 and 5
show larger g_max than condition 6 (2× prolif) because higher proliferation
rates also trigger more cell division *events*, each temporarily reducing
N_ratio before cell growth restores it.  Condition 7 (no proliferation) has
$g = 1$ throughout — correct.

---

## 4. Kinematics: Elastic Jacobian and Left Cauchy–Green Tensor

### 4.1 Component Form

The USERMAT receives $\mathbf{F}$ as a $3 \times 3$ array (`defGrad`).
For plane-stress PLANE182 elements, the relevant components are:

$$
\mathbf{F} = \begin{pmatrix} F_{11} & F_{12} \\ F_{21} & F_{22} \end{pmatrix}
$$

After the Rodriguez split ($g_t = g(t)$, $\text{inv\_g} = 1/g_t$):

$$
\mathbf{F}^e = \frac{1}{g_t}\begin{pmatrix} F_{11} & F_{12} \\ F_{21} & F_{22} \end{pmatrix}
$$

### 4.2 Elastic Left Cauchy–Green Tensor

$$
\mathbf{B}^e = \mathbf{F}^e (\mathbf{F}^e)^T
$$

Component expansion:

$$
B^e_{11} = (F^e_{11})^2 + (F^e_{12})^2 = \frac{F_{11}^2 + F_{12}^2}{g^2}
$$

$$
B^e_{22} = (F^e_{21})^2 + (F^e_{22})^2 = \frac{F_{21}^2 + F_{22}^2}{g^2}
$$

$$
B^e_{12} = F^e_{11}F^e_{21} + F^e_{12}F^e_{22} = \frac{F_{11}F_{21} + F_{12}F_{22}}{g^2}
$$

$$
\text{tr}(\mathbf{B}^e) = B^e_{11} + B^e_{22} = \frac{\text{tr}(\mathbf{B})}{g^2}
$$

Note that $\mathbf{B}^e = \mathbf{B}/g^2$ is **not** used as a shortcut in the
implementation — the full computation from $\mathbf{F}^e$ components is
performed to maintain numerical consistency with the rest of the code structure
and to preserve correctness if $\mathbf{G}$ ever becomes anisotropic.

### 4.3 Elastic Jacobian

$$
J^e = \det(\mathbf{F}^e) = F^e_{11}F^e_{22} - F^e_{12}F^e_{21}
= \frac{F_{11}F_{22} - F_{12}F_{21}}{g^2} = \frac{J}{g^2}
$$

Guarded against degenerate configurations: $J^e$ is clamped to $10^{-8}$
if it falls below this threshold (Fortran section 5).

---

## 5. The Cauchy Stress Under Growth

### 5.1 The Stress Formula

The Cauchy stress is computed from the elastic quantities $J^e$, $\mathbf{B}^e$,
and the cell shape tensor $\mathbf{M}$ (section 6).  The formula is structurally
identical to Phase 1 / v2 — only the kinematic inputs have changed:

$$
\boldsymbol{\sigma} = \underbrace{\left[K(J^e - A_0) + \Lambda_\text{loc}\right]\mathbf{I}}_{\text{area pressure}}
+ \underbrace{\frac{\gamma_0}{J^e}\mathbf{M}}_{\text{junction tension}}
- \underbrace{\gamma_0\,\mathbf{I}}_{\text{isotropic reference}}
+ \underbrace{\frac{\kappa_0}{(J^e)^2}\mathbf{B}^e_\text{dev}}_{\text{perimeter stiffness}}
$$

where $\mathbf{B}^e_\text{dev} = \mathbf{B}^e - \frac{1}{2}\text{tr}(\mathbf{B}^e)\mathbf{I}$ is the deviatoric part.

**Key point:** because all kinematic quantities are elastic ($J^e$, $\mathbf{B}^e$),
the stress is zero when the tissue is in its stress-free grown configuration
($\mathbf{F}^e = \mathbf{I}$, $J^e = 1$, $\mathbf{B}^e = \mathbf{I}$) —
which is the correct physics.

### 5.2 Stress at Full Growth (Clamped Boundary)

For a clamped tissue with $\mathbf{F} = \mathbf{I}$ (zero macroscopic displacement),
the elastic gradient is $\mathbf{F}^e = (1/g)\mathbf{I}$, giving:
$J^e = 1/g^2$, $\mathbf{B}^e = (1/g^2)\mathbf{I}$, $\mathbf{B}^e_\text{dev} = \mathbf{0}$.

The stress becomes purely hydrostatic:

$$
\boldsymbol{\sigma} = \left[K\left(\frac{1}{g^2} - A_0\right) + \Lambda_0\right]\mathbf{I}
$$

For $g > 1$, $J^e < 1$: the tissue is compressed.  This compressive growth
stress is the continuum-mechanical signature of constrained proliferation.

**Stage 8c verification:**  
With $G_\infty = 2$, $t \gg \tau_G$ (so $g \approx 2$, $J^e \approx 0.25$),
shear loading $\delta = 0.1$:
- Theory predicts $\sigma_{xx} \approx -0.749$, $\sigma_{yy} \approx -0.750$
- Stage 8c Python test confirmed these values ✓

---

## 6. Why M Tracks Total F, Not F^e

### 6.1 The biological rationale

The cell shape tensor $\mathbf{M}_{ij}$ is defined from the **physical cell
boundaries** — the actual positions of vertices in the Chaste simulation.
Cell edges are physical structures (actin cortex); they track the real
displacement of material points.

When the tissue grows, newly divided cells contribute new edges to the network.
These edges respond to **total tissue motion** — both the elastic distortion and
the growth accommodation.  There is no mechanism by which a cell edge "subtracts"
the growth component of its motion.

Therefore, the M-tensor advection equation uses the **total** velocity gradient:

$$
\dot{\mathbf{M}} = \mathbf{L}\mathbf{M} + \mathbf{M}\mathbf{L}^T + 2D_r\mathbf{I}
$$

where $\mathbf{L} = \dot{\mathbf{F}}\mathbf{F}^{-1}$ is computed from the total
$\mathbf{F}$ and $\mathbf{F}_\text{prev}$ (Fortran section 6b).

### 6.2 The mechanical rationale

An alternative approach would use $\mathbf{L}^e = \dot{\mathbf{F}}^e(\mathbf{F}^e)^{-1}$
for the M-evolution, treating growth as transparent to cell-shape dynamics.

This would be appropriate if cell division were instantaneous and produced
exactly isotropic daughter cells.  In reality, Chaste shows that proliferating
conditions (cond 4–6) develop genuine spatial heterogeneity in $\mathbf{M}$
(the q-anisotropy visible in the continuum_on_vm figures) — an effect that is
physically driven by the growth kinematics, not by external loads.

Using total $\mathbf{F}$ for M retains this biological signal in the state
variable and allows the PINN parameters (fitted from total-$\mathbf{F}$ data) to
remain well-posed.

---

## 7. Fortran Implementation (`usermat_growth.F`)

### 7.1 File location and relation to v2

| File | Purpose |
|---|---|
| `extensions/usermat_extended.F` | v2: Phase 1 base model, **preserved intact** |
| `extensions/usermat_growth.F` | v3: Phase 2, adds Rodriguez split on top of v2 |

The v3 file is a complete, standalone subroutine — not a diff of v2.
This avoids the risk of accidentally modifying the production v2 binary.

### 7.2 Section-by-section walkthrough

```
Section 1  — Read base props 1–4 (K_mod, A0, gamma0, Lambda0)
Section 2  — Read extended props 5–7 (kappa0, D_r, lambda_decay) with defaults
Section 2b — Read growth props 8–9 (G_inf, tau_G) with G_inf=1 default
Section 3  — Zero control flags (keycut, cutFactor)
Section 4  — Extract total F components from defGrad(3,3)
Section 4b — RODRIGUEZ SPLIT: compute g(t), inv_g, Fe_ij
Section 5  — Kinematics from Fe: J_det = Je, B11/B22/B12/TrB = Be components
Section 6  — M-tensor evolution using total F (sections 6a–6e)
Section 6f — Store g_t in ustatev(4), 0 in ustatev(5), g_t in ustatev(6)
Section 7  — Wound-healing spatial decay of Lambda0
Section 8  — kappa0 pre-factor gJ2
Section 9  — Cauchy stress (unchanged formula, elastic inputs)
Sections 10-11 — Consistent tangent (unchanged)
```

### 7.3 The Rodriguez section (4b) in full

```fortran
! Guard against degenerate tau_G
if (tau_G .le. 1.0d-10) tau_G = 1.0d-10

! Exponential growth law
g_t   = 1.0d0 + (G_inf - 1.0d0)*(1.0d0 - exp(-Time / tau_G))
if (g_t  .le. 1.0d-10) g_t = 1.0d-10
inv_g = 1.0d0 / g_t

! Elastic deformation gradient: Fe = F / g(t)
Fe11 = F11 * inv_g
Fe12 = F12 * inv_g
Fe21 = F21 * inv_g
Fe22 = F22 * inv_g
```

**Why check `g_t ≤ 1e-10`?**  
If $G_\infty < 1$ (tissue shrinkage), the formula can produce $g \approx 0$ for
large $t$, causing a division-by-zero in section 5.  The guard ensures the model
degrades gracefully even with physically incorrect inputs.

### 7.4 New local variables introduced

```fortran
! Rodriguez growth (v3)
DOUBLE PRECISION G_inf, tau_G    ! growth parameters from props 8-9
DOUBLE PRECISION g_t, inv_g      ! scalar stretch and its reciprocal
DOUBLE PRECISION Fe11, Fe12, Fe21, Fe22  ! elastic F components
```

All existing v2 local variables are preserved unchanged.

### 7.5 State variable layout

```
ustatev(1) = M_11   ── cell shape tensor (v2, all configs with nStatev ≥ 3)
ustatev(2) = M_12   ──
ustatev(3) = M_22   ──
ustatev(4) = g_t    ── current growth stretch (v3, written when nStatev ≥ 6)
ustatev(5) = 0      ── G_12 (always zero, isotropic)
ustatev(6) = g_t    ── G_22 = G_11 (isotropic)
```

The v3 growth statevars are self-documenting: post-processing can retrieve
$g(t)$ at each integration point from the ANSYS ESOL/ETABLE commands on
SVAR4 and SVAR6.

---

## 8. Backward Compatibility Design

This was a hard requirement: all 7 stages of existing tests must pass
without modification.

### 8.1 The compatibility rule

```fortran
G_inf = 1.0d0      ! default: no growth
tau_G = 1.0d0
if (nProp .ge. 8) G_inf = prop(8)
if (nProp .ge. 9) tau_G = prop(9)
```

When `nProp = 7` (the Phase 1 / v2 props layout):
- $G_\infty = 1$, so $g(t) = 1 + (1-1)(1 - e^{-t/\tau}) = 1$
- $\mathbf{F}^e = \mathbf{F}$
- $J^e = J$, $\mathbf{B}^e = \mathbf{B}$
- The model is **exactly identical** to v2

### 8.2 State variable guard

```fortran
if (nStatev .ge. 6) then
    ustatev(4) = g_t
    ustatev(5) = 0.0d0
    ustatev(6) = g_t
end if
```

When running with `nStatev = 3` (v2 settings), the growth statevars are
never written — no array-bounds violation.

### 8.3 Test evidence

| Stage | Config | Expected behaviour |
|---|---|---|
| 1–7 | `defaults_extended.yaml`, nparams=7, nstatev=3 | Identical outputs to v2 |
| 8a | `growth_shear.yaml`, nparams=7 | Soft skip (MAPDL required) |
| 8b | `growth_shear.yaml`, nparams=9, G_inf=2 | Soft skip (MAPDL required) |
| 8c | Pure Python math | $J^e = 0.25$, $g(100) \approx 2.0$ ✓ |

---

## 9. Extracting g(t) from the Chaste Corpus

### 9.1 Script: `extract_g_tensor.py`

```
Input:  extensions/pinn/cache/corpus_all.csv
Output: extensions/growth/g_tensor_timeseries.csv
```

**Key columns:**

| Column | Formula | Meaning |
|---|---|---|
| `N_ratio` | $N(t)/N_0$ | Cell count normalised to initial |
| `g_N` | $\sqrt{N_\text{ratio}}$ | Tissue-level growth stretch (correct) |
| `g_t` | $\sqrt{\langle A \rangle / A_0}$ | Per-cell stretch (nearly constant, not useful for growth) |
| `J_G` | $\langle A \rangle / A_0$ | Per-cell area Jacobian |

> **Important distinction:**  
> `g_t` (mean area based) was the original implementation but is **physically
> incorrect** for calibrating $G_\infty$ and $\tau_G$.  The corpus stores both;
> always use `g_N` or equivalently `sqrt(N_ratio)` for growth tensor calibration.

### 9.2 Script: `fit_g_model.py`

Per-condition regression of the exponential growth law against the `g_N`
timeseries.  Also fits a logistic model for conditions with S-shaped growth
curves; selects the lower-AIC form.

```
Input:  g_tensor_timeseries.csv
Output: g_fitted_params.csv, g_lookup_table.csv
```

**Model selection note:**  
Condition 6 (2× prolif) selects the exponential with $\tau_G = 802{,}060$
(effectively linear growth within the simulation window).  This is the
correct mathematical consequence of sparse data: with only $T = 135$ time
units of data and $g(135) \approx 2$, the exponential model cannot identify
saturation and assigns $\tau_G \gg T$.  Use the meta-surrogate (§10) for
production conditions or run longer Chaste simulations.

---

## 10. The G Meta-Surrogate: Generalising Across Condition Space

### 10.1 Motivation

The per-condition regression in §9 requires a new Chaste simulation for every
new $(\lambda_\text{cc}, \dot{n})$ point.  With 9 training conditions already
available, we can instead interpolate.

### 10.2 Problem formulation

**Input space:** $\mathbf{x} = (\lambda_\text{cc}, \dot{n})$  
**Targets:** $G_\infty(\mathbf{x})$, $\tau_G(\mathbf{x})$

The two targets have very different scales and shapes:
- $G_\infty \in [1, 9]$ — bounded, varies smoothly
- $\tau_G \in [66, 10^6]$ — spans four orders of magnitude

We therefore fit $\tau_G$ in **log-space**:

$$
\hat{\tau}_G = \exp\bigl[\text{RBF}(\mathbf{x};\, \log \tau_G^{(i)})\bigr]
$$

### 10.3 RBF interpolation

**Method:** Radial Basis Function interpolation with **thin-plate-spline** kernel.

For $n$ training points $\{\mathbf{x}^{(i)}, y^{(i)}\}$, the interpolant is:

$$
\hat{y}(\mathbf{x}) = \sum_{i=1}^{n} w_i\, \phi\!\left(\|\mathbf{x} - \mathbf{x}^{(i)}\|\right)
+ p(\mathbf{x})
$$

where $\phi(r) = r^2 \log r$ for the thin-plate-spline kernel and $p(\mathbf{x})$
is a polynomial of degree $\leq 1$ (required for the TPS kernel to be
well-conditioned).

**Why thin-plate-spline?**  
- $C^2$ smooth everywhere except at training points
- Globally defined (no bandwidth parameter to tune)
- Minimises the "bending energy" $\int |\nabla^2 \hat{y}|^2\, d\mathbf{x}$
- Exact interpolation at training points when smoothing $= 0$

### 10.4 Feature normalisation

The two input features have different physical ranges:
$\lambda_\text{cc} \in [0, 1.15]$ vs $\dot{n} \in [0, 2]$.

Without normalisation, the RBF kernel is dominated by the larger-range feature.
We normalise each feature to $[0, 1]$ before fitting:

$$
\tilde{\lambda} = \frac{\lambda_\text{cc} - \lambda_\text{min}}{\lambda_\text{max} - \lambda_\text{min}}, \qquad
\tilde{n} = \frac{\dot{n} - \dot{n}_\text{min}}{\dot{n}_\text{max} - \dot{n}_\text{min}}
$$

### 10.5 Deduplication

Conditions 1 and 8 have identical $(\lambda_\text{cc}, \dot{n}) = (0.7, 1.0)$.
Duplicate points create a singular system matrix.  The implementation averages
all duplicates before fitting, retaining unique feature locations only.

### 10.6 LOO cross-validation results

Summaries from `GMetaSurrogate.loo_errors()`:

| Key observation | Interpretation |
|---|---|
| Conditions 1, 8 LOO error ≈ 0 | Interior condition with neighbour points — well-constrained |
| Conditions 0, 2 large LOO error | Edge of $\lambda_\text{cc}$ range — extrapolation, not interpolation |
| Condition 7 (no prolif) large LOO error | Boundary of $\dot{n}$ space; $\tau_G = \infty$ is a mathematical edge case |
| Condition 5 LOO error small | Interior of prolif space — well-interpolated |

The high LOO errors for boundary conditions are an artifact of the LOO
procedure, not a failure of the surrogate.  Removing a boundary condition
moves the test point **outside** the convex hull of the remaining training
data.  Interpolation within the hull (the intended use case) is well-behaved.

### 10.7 Usage

```python
from extensions.growth.g_meta_surrogate import get_growth_params

# Any condition within the training range:
G_inf, tau_G = get_growth_params(lambda_cc=0.5, prolif_rate=1.2)
# → e.g. G_inf=4.54, tau_G=94.4

# ANSYS-ready output:
# TB,UMAT,1,9
# TBDATA,8,4.538288,94.3885   ! G_inf, tau_G
```

---

## 11. Config-Driven Workflow

### 11.1 Manual mode (default)

Edit `extensions/configs/growth_shear.yaml`:

```yaml
material:
  params:
    G_inf: 5.66    # from g_meta_params.csv for your condition
    tau_G: 101.76

growth_surrogate:
  enabled: false   # explicitly off
```

### 11.2 Surrogate mode

```yaml
growth_surrogate:
  enabled:     true
  lambda_cc:   0.7
  prolif_rate: 1.2
```

At runtime, `resolve_growth_params(config)` queries the RBF surrogate and
silently overwrites `G_inf` and `tau_G` in the config dict before MAPDL sets
up the material.  The YAML-specified values are ignored.

### 11.3 Complete workflow from scratch

```powershell
# 1. Build the Chaste corpus (if not already cached)
python -m extensions.pinn.dataset

# 2. Extract growth timeseries from cell-count data
python -m extensions.growth.extract_g_tensor

# 3. Fit per-condition growth law (produces g_fitted_params.csv)
python -m extensions.growth.fit_g_model

# 4. Build the meta-surrogate (produces g_meta_params.csv + diagnostic figure)
python -m extensions.growth.g_meta_surrogate --mode all

# 5. Query the surrogate for a new condition
python -m extensions.growth.g_meta_surrogate --mode query `
    --lambda-cc 0.7 --prolif-rate 1.5 --t-eval 100

# 6. Run the growth MAPDL simulation (requires compiled DLL)
python run_patch_test.py extensions/configs/growth_shear.yaml

# 7. Run the morphogenesis metrics validation
python docs/figures/morphogenesis_metrics.py `
    --data-root "D:/New Downloads/a bunch of data (for chris)/a bunch of data (for chris)" `
    --mode all --condition 6 --condition-b 7 --nx 4 --ny 4
```

### 11.4 Project layout (Phase 2 additions)

```
extensions/
├── usermat_growth.F              ← v3 Fortran USERMAT (Rodriguez split)
├── solver_extended.py            ← growth mode added to dispatch_solution()
├── configs/
│   └── growth_shear.yaml         ← Phase 2 config (nparams=9, nstatev=6)
└── growth/
    ├── __init__.py
    ├── extract_g_tensor.py       ← corpus → g_N(t) timeseries
    ├── fit_g_model.py            ← per-condition exponential/logistic fit
    ├── export_g_table.py         ← non-parametric ANSYS *TREAD escape hatch
    ├── g_meta_surrogate.py       ← RBF surrogate (λ_cc, prolif) → (G_inf, τ_G)
    └── tables/
        └── g_table_cond6.dat     ← example ANSYS *TREAD import table

tests/
└── stage8_growth.py              ← backward compat + growth physics tests

docs/
└── figures/
    ├── g_meta_surrogate.png      ← LOO validation figure
    ├── metrics_radial_demo.png   ← boundary-bias check
    ├── metrics_cv_time_demo.png  ← CV(q) over time
    └── metrics_compare_demo.png  ← condition comparison
```

---

## 12. Verification: Stage 8 Tests

### 12.1 Stage 8c (pure Python — no MAPDL required)

```python
G_INF  = 2.0
TAU_G  = 1.0
T_FINAL = 100.0   # t >> tau_G, so g ≈ G_inf = 2.0
DELTA  = 0.1      # shear displacement
```

**Expected values:**

$$
g(100) = 1 + (2-1)(1 - e^{-100}) \approx 2.0 \quad \checkmark
$$

$$
J^e = \frac{1}{g^2} = \frac{1}{4} = 0.25 \quad \checkmark
$$

$$
\mathbf{F}^e = \frac{1}{2}\begin{pmatrix} 1 & \delta \\ 0 & 1 \end{pmatrix} = \begin{pmatrix} 0.5 & 0.05 \\ 0 & 0.5 \end{pmatrix}
$$

$$
\mathbf{B}^e = \begin{pmatrix} 0.2525 & 0.025 \\ 0.025 & 0.25 \end{pmatrix}, \quad J^e = 0.25
$$

Stress components computed by `_theory_sigma()`, confirmed:
- $\sigma_{xx} \approx -0.749$ (compressive growth stress)
- $\sigma_{yy} \approx -0.750$
- $\sigma_{xy} \approx +0.015$ (shear contribution)

### 12.2 Stage 8a / 8b (require compiled DLL)

| Stage | Purpose | Status |
|---|---|---|
| 8a | Backward compat: nparams=7 → g=1 everywhere | Awaiting compiled DLL |
| 8b | Growth check: G_inf=2, je=0.25 in ANSYS result | Awaiting compiled DLL |
| 8c | Pure-Python math | ✓ Pass |

---

## 13. Limitations and Future Extensions

### 13.1 Current limitations

**Isotropic growth only.** The current $\mathbf{G} = g\,\mathbf{I}$ assumption
is valid for homogeneous proliferation.  Oriented cell division (e.g.,
preferential division along a stress axis) would require an anisotropic
$\mathbf{G}$ with off-diagonal components.

**Exponential law only.** The growth law is fitted with a 2-parameter
exponential.  The `fit_g_model.py` script also fits logistic (3-parameter)
forms and stores both; however, the Fortran USERMAT only implements the
exponential form (props 8–9).  Extend to logistic by adding props 10–11
and a branch in section 4b.

**No growth remodelling.** Phase 2 specifies $\mathbf{G}$ as a prescribed
function of time only.  A fully coupled model would evolve $\mathbf{G}$ in
response to stress (mechano-sensitive growth) — one of the central problems
in morphogenesis modelling.

**Surrogate coverage.** The 8-condition training set (3 λ_cc levels × 3 prolif
levels minus the absent condition 3) leaves gaps at low adhesion + high prolif
and vice versa.  Extrapolation into these regions triggers a warning but
produces physically plausible values; verify with a new Chaste run if the
condition is critical.

### 13.2 Paths to a fully data-driven G

In order of increasing fidelity:

1. **More training conditions** — run Chaste for $(λ_\text{cc}, \dot{n})$ pairs
   that fill gaps in the 2-D parameter space (use `suggest_experiments.py`
   to prioritise them).

2. **Logistic/Neural ODE growth law** — add props 10–12 to the Fortran and
   branch on a model-type flag in prop(10), selecting exponential (current),
   logistic, or table look-up.

3. **Coupled growth–stress feedback** — implement $\dot{g} = f(\sigma, g)$
   as a state-variable ODE advanced each MAPDL substep; fit $f$ from Chaste
   data using the PINN framework.

4. **Spatially heterogeneous G** — assign per-element $(G_\infty, \tau_G)$
   from condition-specific VTU data rather than a single tissue-averaged value,
   leveraging the `_element_stats_flat()` function in `morphogenesis_metrics.py`.

---

## 14. Scientific References

| Reference | Relevance |
|---|---|
| Rodriguez, Hoger, McCulloch (1994). *Stress-dependent finite growth in soft elastic tissues.* J. Biomech. **27**, 455–467. | Original multiplicative growth decomposition |
| Goriely, Ben Amar (2007). *Differential growth and instability in elastic shells.* PRL **94**, 198103. | Growth-induced buckling and morphogenesis; biological motivation |
| Ambrosi, Mollica (2002). *On the mechanics of a growing tumor.* Int. J. Eng. Sci. **40**, 1297–1316. | Review of multiplicative decomposition in biomechanics |
| Bi et al. (2016). *Motility-driven glass and jamming transitions in biological tissues.* PRX **6**, 021011. | Shape index $q^*$ rigidity transition |
| Atia et al. (2018). *Geometric constraints during epithelial jamming.* Nat. Phys. **14**, 613–620. | Jamming in epithelial monolayers; $q^* = 3.813$ |
| Nagai, Honda (2001). *A dynamic cell model for the formation of epithelial tissues.* Philos. Mag. B **81**, 699–719. | Nagai–Honda vertex model energy |
| Moshe et al. (2018). *Geometric frustration and solid-solid transitions in model 2D tissue.* PRL **120**, 268105. | Virial stress derivation for vertex models |
| Duchon (1977). *Splines minimizing rotation-invariant semi-norms.* Constr. Theory Functions Several Variables. | Thin-plate-spline RBF theory |
| Powell (1992). *The theory of radial basis function approximation.* In: Light (ed.), *Advances in Numerical Analysis* II. | RBF approximation theory |
