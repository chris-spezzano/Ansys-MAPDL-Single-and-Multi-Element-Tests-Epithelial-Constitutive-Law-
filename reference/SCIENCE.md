# SCIENCE.md — Physics & Mathematics of the Epithelial USERMAT Test Suite

> Covers all seven test stages. For implementation details see `IMPLEMENTATION.md`.

---

## Table of Contents

1. [Background — Vertex Model in the Continuum Limit](#1-background)
2. [Stage 1 — Compilation & USERMAT Interface](#2-stage-1)
3. [Stage 2 — Backward Compatibility (κ₀ = 0)](#3-stage-2)
4. [Stage 3 — Perimeter Stiffness κ₀](#4-stage-3)
5. [Stage 4 — Stress Relaxation (Viscoelastic Extension)](#5-stage-4)
6. [Stage 5 — Cyclic Shear Rheology](#6-stage-5)
7. [Stage 6 — Wound-Healing Contractility Gradient](#7-stage-6)
8. [Stage 7 — Phase-Boundary Sweep (K × κ₀)](#8-stage-7)
9. [Bibliography](#9-bibliography)

---

## 1  Background

### 1.1  Vertex Model

The Farhadifar vertex model (2007) assigns an energy to each cell *α*:

$$
E^\alpha = \frac{K^\alpha}{2}(A^\alpha - A_0^\alpha)^2
         + \sum_{\langle ij \rangle \in \alpha} \Lambda_{ij} \ell_{ij}
         + \frac{\Gamma^\alpha}{2}(P^\alpha)^2
$$

| Symbol | Meaning |
|--------|---------|
| $K^\alpha$ | Area (bulk) stiffness |
| $A_0^\alpha$ | Preferred cell area |
| $\Lambda_{ij}$ | Line tension on edge $\langle ij \rangle$ |
| $\Gamma^\alpha$ | Perimeter stiffness |
| $P^\alpha$ | Cell perimeter |

The last term penalises deviations in total perimeter — it is the origin of the
`kappa0` parameter in the extended model.

### 1.2  Continuum Limit

In the limit of many small cells the vertex model maps to a compressible,
anisotropic hyperelastic solid.  The stored-energy density (per unit reference
volume) is:

$$
W = \frac{K}{2}(J-1)^2 + \gamma_0\,\text{tr}(\mathbf{B}) + \kappa_0\,\|\text{dev}(\mathbf{B})\|^2
$$

where:

- $J = \det \mathbf{F}$ — Jacobian (volume ratio)
- $\mathbf{B} = \mathbf{F}\mathbf{F}^T$ — left Cauchy–Green tensor
- $\text{dev}(\mathbf{B}) = \mathbf{B} - \tfrac{1}{3}\text{tr}(\mathbf{B})\,\mathbf{I}$
- $K$ ↔ `K_mod` — bulk-like area stiffness (units: Pa or model-consistent)
- $\gamma_0$ ↔ `gamma0` — junction-tension coefficient
- $\kappa_0$ ↔ `kappa0` — perimeter-stiffness coefficient

### 1.3  Cauchy Stress

Applying $\boldsymbol{\sigma} = J^{-1}\mathbf{F}(\partial W/\partial \mathbf{E})\mathbf{F}^T$:

$$
\boldsymbol{\sigma} = K(J-1)\mathbf{I}
                    + \frac{2\gamma_0}{J}\mathbf{B}
                    + \frac{2\kappa_0}{J}\,\text{dev}(\mathbf{B})
$$

The first term is an isotropic pressure; the second is an isotropic Neo–Hookean
contribution from junction tension; the third is the deviatoric perimeter-
stiffness contribution.

### 1.4  Linearised Moduli and the Shear Ratio R

At the reference state $\mathbf{F} = \mathbf{I}$ the tangent stiffness tensor
has components:

$$
C_{1111} = K + 2\gamma_0 + \tfrac{4\kappa_0}{3},\qquad
C_{1122} = K - 2\gamma_0 - \tfrac{4\kappa_0}{3},\qquad
C_{1212} = \gamma_0 + \kappa_0
$$

The **shear ratio** used as the primary classifier in Stage 7 is:

$$
R = \frac{C_{1212}}{C_{1111}} = \frac{\gamma_0 + \kappa_0}{K + 2\gamma_0 + \tfrac{4\kappa_0}{3}}
$$

When $\kappa_0 = 0$ this reduces to $R = \gamma_0/(K+2\gamma_0)$.

---

## 2  Stage 1 — Compilation & USERMAT Interface

### 2.1  What the USERMAT Routine Provides

ANSYS USERMAT is a Fortran callback invoked at each integration point each
Newton–Raphson iteration.  Its mandatory interface is:

```fortran
subroutine usermat(
    matId, elemId, kDomIntPt, kLayer, kSectPt,
    ldstep, isubst, keycut,
    nDirect, nShear, ncomp, nStatev, nProp,
    Time, dTime, Temp, dTemp,
    stress, statev, dsdePl, sedEl, sedPl, epseq,
    Strain, dStrain, epsPl, prop, coords,
    var1, var2, var3, var4, var5, var6, var7
)
```

Inputs that matter most:

| Variable | Description |
|----------|-------------|
| `prop(1..nProp)` | Material constants from TBDATA |
| `Strain(1..ncomp)` | Total strain at start of increment |
| `dStrain(1..ncomp)` | Strain increment |
| `statev(1..nStatev)` | State variables, persistent across increments |
| `coords(1..3)` | Integration-point coordinates |

Outputs:

| Variable | Description |
|----------|-------------|
| `stress(1..ncomp)` | Updated Cauchy stress |
| `dsdePl(ncomp×ncomp)` | Algorithmic (consistent) tangent |
| `statev` | Updated state variables |
| `keycut` | Set to 1 to request a bisection of the load step |

### 2.2  Splice-and-Compile Strategy

The extended model is written as a self-contained block in
`extensions/usermat_extended.F`.  At compile time:

1. The original `usermat.F` in the ANSYS custom directory is read.
2. The original `usermat` subroutine body is replaced with the extended deck.
3. The patched source is written back to `usermat.F` (original backed up).
4. `ANSUSERSHARED.BAT` compiles and links → `usermat.dll`.

This avoids maintaining a fork of the full vendor-supplied source file.

### 2.3  Pass Criterion

Stage 1 checks `dll.exists()` and `dll.stat().st_size > 0`.  A DLL of zero
bytes indicates a silent linker failure (check for LNK2005 duplicate-symbol
errors in the build log).

---

## 3  Stage 2 — Backward Compatibility

### 3.1  Physics

When `kappa0 = D_r = lambda_decay = 0` the new props are inert and the
constitutive routine reduces to:

$$
\boldsymbol{\sigma} = K(J-1)\mathbf{I} + \frac{2\gamma_0}{J}\mathbf{B}
$$

This is identical to the base model (Neo–Hookean with area potential).  Any
floating-point difference larger than $10^{-8}$ indicates a code path that
is active even when the new parameters are zero.

### 3.2  Quantities Compared

| Key | Physical meaning |
|-----|-----------------|
| `max_displacement_x` | Peak horizontal displacement under shear BC |
| `min_displacement_y` | Maximum inward lateral squeeze (Poynting effect) |
| `max_displacement_y` | Maximum outward lateral expansion |

### 3.3  Pass Criterion

All three quantities must agree to within $10^{-8}$ between the base and
extended models.

---

## 4  Stage 3 — Perimeter Stiffness κ₀

### 4.1  Effect of κ₀ on Stress

In a simple shear $F_{12} = \gamma$, the deviatoric part of $\mathbf{B}$ is
non-zero, so the κ₀ term contributes a lateral (Poynting-like) normal stress:

$$
\sigma_{22} - \sigma_{11} \propto \kappa_0 \gamma^2 + O(\gamma^4)
$$

Under prescribed-displacement BCs the lateral faces are *free*, so the
interior rebalances: the displacement field in the $y$-direction shifts even
though $u_x$ is controlled.

### 4.2  R-shift Due to κ₀

Adding $\kappa_0 > 0$ increases both $C_{1212}$ (numerator) and $C_{1111}$
(denominator), but the increase in the numerator is larger in relative terms
when $K \gg \gamma_0$, so:

$$
\frac{\partial R}{\partial \kappa_0}\Bigg|_{\kappa_0=0}
= \frac{K + \frac{2\gamma_0}{3}}{(K + 2\gamma_0)^2} > 0
$$

κ₀ always moves the operating point **toward higher R** (softer apparent
shear-to-bulk ratio), i.e. toward the physical zone.

### 4.3  Pass Criterion

At least one displacement quantity differs by $> 10^{-6}$ between `kappa0=0`
and `kappa0=0.1`.

---

## 5  Stage 4 — Stress Relaxation ( $D_r > 0$ )

### 5.1  Cell-Shape Tensor $M_{ij}$

The extended model tracks a symmetric 2×2 cell-shape tensor with components
$(M_{11}, M_{12}, M_{22})$ stored as `statev(1..3)`.  In the continuum limit
$M_{ij}$ is the coarse-grained average of $\hat n_i \hat n_j$ over cell
boundaries, where $\hat{\mathbf{n}}$ is the edge normal.

At the reference state $M_{ij} = \delta_{ij}/2$.

### 5.2  Viscoelastic ODE

The tensor evolves by an upper-convected Maxwell (UCM) equation:

$$
\dot{M}_{ij} + \frac{1}{\tau_r} M_{ij}
= \frac{1}{2}(v_{i,k}M_{kj} + M_{ik}v_{k,j})
+ \frac{1}{2}\delta_{ij}
$$

where $\tau_r = 1/D_r$ is the relaxation time.  In the Fortran increment:

$$
M_{ij}^{n+1} = \frac{M_{ij}^n + \tfrac{\Delta t}{2}(\text{advective terms})^n}
               {1 + D_r\Delta t/2}
$$

This is a semi-implicit (midpoint) Euler scheme that is second-order in $\Delta t$
and unconditionally stable for $D_r > 0$.

### 5.3  Coupling to Stress

The junction-tension contribution is modulated by $M_{ij}$:

$$
\sigma_{ij}^\gamma = 2\gamma_0 \left(\frac{B_{ij}}{J} - M_{kl}\frac{B_{kl}}{J}\delta_{ij}\right)
$$

This replaces the isotropic $2\gamma_0 B_{ij}/J$ term when $D_r > 0$; when
$M_{ij} = \delta_{ij}/2$ (reference) the two expressions are identical.

### 5.4  Two-SOLVE Protocol

Stress relaxation requires time history: `SOLVE` is called once to apply the
load, then a second `SOLVE` runs additional substeps at fixed boundary condition
to let $M_{ij}$ relax toward its steady state.  The solver mode `relaxation`
in the YAML config activates this pattern in `solver_extended.py`.

### 5.5  Pass Criteria

- 4a: Both elastic and viscoelastic runs converge and reach the prescribed
  displacement within 5 %.
- 4b: A GIF animation is produced (`animation_displacement_norm.gif`, > 1 KB).

---

## 6  Stage 5 — Cyclic Shear Rheology

### 6.1  TABLE Boundary Conditions

ANSYS *Array Parameters* (TABLE type) allow displacement to be a function of
time: `UX = mag × sin(2π f t)`.  The table is defined via `*DIM`, populated
by `*SET`, then applied as `D,node,%UXTAB%`.  The amplitude, frequency, and
number of cycles are all configurable in the YAML under `boundary_conditions`.

### 6.2  End-of-Cycle Return

For a purely elastic material ($D_r = 0$) under a full integer number of cycles
the displacement at $t = N/f$ is exactly zero (sine returns to zero).  The
stage exploits this: `max|u_x|` at the final substep must be within 5 % of
the amplitude.

Note: for `D_r > 0` there is a creep offset; Stage 5 sets `D_r = 0` so the
pass criterion is crisp.

### 6.3  Hysteresis and Storage/Loss Moduli

The ratio of loss to storage modulus is:

$$
\tan\delta = \frac{D_r/\omega}{1 + (D_r/\omega)^2}
$$

where $\omega = 2\pi f$.  For $D_r \gg \omega$ (slow relaxation, fast oscillation)
the material is effectively elastic.  For $D_r \ll \omega$ the material dissipates
strongly.

### 6.4  Pass Criteria

- Final `max_displacement_x` within 5 % of zero (amplitude-relative).
- GIF animation exists and is > 1 KB.

---

## 7  Stage 6 — Wound-Healing Contractility Gradient

### 7.1  Wound-Healing Biology

After a wound is made, the cells at the wound edge upregulate actomyosin
contractility, driving a purse-string closure.  This is modelled by an
effective increase in `Lambda0` (line tension / active stress) near the wound.

### 7.2  Spatial Modulation

The `lambda_decay` parameter controls a Gaussian falloff:

$$
\Lambda(r) = \Lambda_0 \exp\!\left(-\lambda_\text{decay} \cdot (x^2 + y^2)\right)
$$

where $(x,y)$ are the integration-point coordinates delivered to the Fortran
routine via `coords(1)`, `coords(2)`.

When `lambda_decay = 0` the field is spatially uniform and the system is
left–right symmetric, giving zero net $y$-displacement.  With `lambda_decay > 0`
the symmetry is broken: there is a net contractile pull toward the high-Λ region.

### 7.3  Pass Criterion

`max_displacement_y` (or any other quantity) must differ between the
`lambda_decay = 0` and `lambda_decay = 0.4` runs by $> 10^{-6}$.

---

## 8  Stage 7 — Phase-Boundary Sweep (K × κ₀)

### 8.1  Classification Zones

Each parameter combination is classified into one of four zones based on the
shear ratio $R$ at the reference state:

| Class | Condition | Physical meaning |
|-------|-----------|-----------------|
| `PHYSICAL` | $0.25 \le R \le 0.60$ | Balanced shear/bulk stiffness |
| `SOFT_SHEAR` | $R < 0.25$ | Bulk dominates; shear modes very soft |
| `STIFF_SHEAR` | $R > 0.60$ | Shear stiffness dominates |
| `DIVERGED` | No convergence | Numerically ill-conditioned |

### 8.2  Analytical Phase Boundary

The boundary between PHYSICAL and SOFT_SHEAR is $R = 0.25$:

$$
R = 0.25 \iff \gamma_0 + \kappa_0 = \frac{1}{4}\left(K + 2\gamma_0 + \tfrac{4\kappa_0}{3}\right)
$$

Solving for $K$:

$$
K_\text{crit}(\gamma_0, \kappa_0) = 2\gamma_0 + \kappa_0
$$

(neglecting the small $\frac{4\kappa_0}{3}$ correction for $\kappa_0 \ll K$).

This diagonal phase boundary in the $(K, \kappa_0)$ plane is plotted as a
dashed line on the heatmap generated by Stage 7.

### 8.3  κ₀ Shifts the Boundary

At fixed $\gamma_0 = 0.5$:

$$
K_\text{crit} = 2 \times 0.5 + \kappa_0 = 1.0 + \kappa_0
$$

So adding perimeter stiffness shifts the SOFT/PHYSICAL boundary upward in $K$:
larger $K$ is needed to push the material into the SOFT zone.  Equivalently,
for a cell with fixed $K$, increasing $\kappa_0$ moves it toward the PHYSICAL
zone.

### 8.4  Heatmap Columns K = 1.25 and K = 1.5

The 8×6 grid deliberately straddles the boundary:

- `K = 1.0`: sits at the boundary when `kappa0 = 0`
- `K = 1.25`: crosses from PHYSICAL → SOFT as `kappa0` increases past 0.25
- `K = 1.5`: remains PHYSICAL until `kappa0 ≈ 0.5`

### 8.5  Pass Criteria

- All 48 sweep points complete without Python exception.
- CSV written with 48 rows.
- Heatmap PNG exists.
- At least one PHYSICAL and one SOFT_SHEAR classification appear.

---

## 9  Bibliography

1. Farhadifar R, Röper J-C, Aigouy B, Eaton S, Jülicher F (2007). *The influence
   of cell mechanics, cell-cell interactions, and proliferation on epithelial
   packing.* Current Biology 17(24):2095–2104.

2. Bi D, Lopez JH, Schwarz JM, Manning ML (2016). *A density-independent
   rigidity transition in biological tissues.* Nature Physics 12:1078–1084.

3. Etournay R, et al. (2015). *Interplay of cell dynamics and epithelial tension
   during morphogenesis of the Drosophila pupal wing.* eLife 4:e07090.

4. Holzapfel GA (2000). *Nonlinear Solid Mechanics.* Wiley.

5. Ogden RW (1997). *Non-Linear Elastic Deformations.* Dover.

6. Truesdell C, Noll W (2004). *The Non-Linear Field Theories of Mechanics.*
   Springer.

7. ANSYS Mechanical APDL Programmer's Reference, Release 25.2 — Chapter 4:
   User-Programmable Features, §4.3 UserMat Subroutine.
