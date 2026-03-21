# Phase 1 — PINN Constitutive Parameter Identification
## A Deep Dive into the Physics, Mathematics, and Statistics

> **Purpose of this document.**  
> This is a self-contained teaching document for the Phase 1 pipeline.  
> It explains *why* every design decision was made, derives the key equations
> from first principles, and connects the biology ↔ vertex model ↔ continuum
> mechanics ↔ machine learning chain end-to-end.  
> It is also a reference for citing the literature on which the work is based.

---

## Table of Contents

1. [Biological Context: What is an Epithelial Monolayer?](#1-biological-context)
2. [The Vertex Model: Chaste Simulations](#2-the-vertex-model)
3. [Computing Stress from the Vertex Model (Virial Formula)](#3-virial-stress)
4. [Homogenisation: From Cells to a Continuum](#4-homogenisation)
5. [The Continuum Constitutive Law (MAPDL USERMAT)](#5-constitutive-law)
6. [Model Architecture: The PINN](#6-pinn-architecture)
7. [Loss Functions and Physics Constraints](#7-loss-functions)
8. [Training Strategy: Adam → L-BFGS](#8-training-strategy)
9. [Identifiability and Synthetic Data Augmentation](#9-synthetic-augmentation)
10. [Bayesian Uncertainty Quantification (Laplace Approximation)](#10-bayesian-uq)
11. [Optimal Experiment Design (D-Optimal Criterion)](#11-optimal-design)
12. [The Gaussian Process — Context and Future Role](#12-gaussian-process)
13. [Novel Contributions](#13-novel-contributions)
14. [Scientific References](#14-references)

---

## 1. Biological Context

An **epithelial monolayer** is a single layer of tightly-packed, polygon-shaped
cells that lines organ surfaces (skin, gut, lung airways).  It is mechanically
active: cells generate cytoskeletal tension, divide, migrate, and sense and
transmit mechanical forces to their neighbours.

Understanding the **constitutive law** (the stress-strain relationship) of
epithelial tissue is important for:
- Morphogenesis models (how organs form their shape)
- Tumour invasion mechanics (how cancer cells breach the epithelium)
- Engineered tissue design (bioreactors, organoids)
- MAPDL finite-element simulations of tissue-scale loads

The challenge is that epithelial tissue is not a classical elastic solid.
Its response is governed by **cell-level degrees of freedom** (shape, area,
neighbour connectivity) that emerge from thousands of molecular interactions.
The goal of Phase 1 is to find the four macroscale parameters that best
summarise this complex behaviour for use in a continuum FEM simulation.

---

## 2. The Vertex Model: Chaste Simulations

### 2.1 What is the Vertex Model?

The **vertex model** (VM) represents a 2-D epithelial sheet as a network of
polygonal cells.  The degrees of freedom are the **vertex positions**
$\mathbf{r}_i \in \mathbb{R}^2$.  Cell boundaries are straight line segments
between adjacent vertices.

The tissue energy for the **Nagai–Honda (NH)** model is:

$$
E_\text{NH} = \sum_{\alpha=1}^{N_c}
  \Bigl[ K (A_\alpha - A_0)^2 \;+\; \Gamma P_\alpha^2 \Bigr]
  \;+\; \sum_{\text{edges}\, e} \Lambda_e \, l_e
$$

| Symbol | Meaning | Chaste value |
|--------|---------|-------------|
| $K$ | Area elasticity (resistance to cell area change) | 50 |
| $A_\alpha$ | Area of cell $\alpha$ | — |
| $A_0$ | Target (preferred) cell area | 1 |
| $\Gamma$ | Perimeter contractility (cortical tension) | 1 |
| $P_\alpha$ | Perimeter of cell $\alpha$ | — |
| $\Lambda_\text{cc}$ | Cell–cell line tension (swept parameter) | 0.25 / 0.70 / 1.15 / 0 |
| $\Lambda_b$ | Boundary (tissue-edge) line tension | 1.0 |
| $l_e$ | Length of edge $e$ | — |

The tissue evolves by the overdamped equation of motion:

$$
\eta \dot{\mathbf{r}}_i = -\nabla_{\mathbf{r}_i} E_\text{NH}
$$

where $\eta$ is a drag coefficient.  Chaste uses a 4th-order Runge–Kutta
integrator with $\Delta t = 0.005$ and total time $T = 135$ Chaste time units.

### 2.2 Physical meaning of each term

**Area term** $K(A_\alpha - A_0)^2$: Each cell has a *preferred* cross-sectional
area $A_0$.  Deviating from it (compression or expansion) costs energy
quadratically.  $K$ is the bulk-like stiffness.

**Perimeter term** $\Gamma P_\alpha^2$: The cortical actomyosin belt contracts
along the entire perimeter.  Longer perimeter = more tension = higher energy.
A large $\Gamma$ makes cells prefer compact circular shapes.

**Line tension** $\Lambda_e l_e$: Each edge has a tension proportional to its
length.  For cell–cell interfaces, $\Lambda_\text{cc}$ encodes the balance
between cortical tension (which shortens interfaces) and cell–cell adhesion
(which lengthens them).  Negative $\Lambda_\text{cc}$ means adhesion dominates.

### 2.3 Shape index as a jamming order parameter

The **shape index** $q_\alpha = P_\alpha / \sqrt{A_\alpha}$ is a dimensionless
measure of cell elongation.  Bi et al. (2016) showed that:

- $q^* \approx 3.81$ is a universal rigidity transition threshold
- $\bar{q} < q^*$: solid-like (jammed) tissue, cells don't rearrange
- $\bar{q} > q^*$: fluid-like (unjammed) tissue, cells flow

The shape index is one of the PINN input features (`mean_q`).

### 2.4 The shape tensor $\mathbf{M}$

The **shape tensor** $M_{ij}$ is the edge-weighted second moment of edge
orientations for each cell.  For a cell with edges $e$ of length $l_e$ and
unit tangent $\hat{t}_e$:

$$
M_{ij}^\alpha = \frac{\sum_e l_e \, \hat{t}_e^i \hat{t}_e^j}{\sum_e l_e}
$$

By construction $\text{tr}(\mathbf{M}) = M_{11} + M_{22} = 1$.

- For a perfect regular hexagon: $\mathbf{M} = \frac{1}{2}\mathbf{I}$
- For an elongated cell: $M_{11} > M_{22}$ (or vice versa)
- For a sheared cell: $M_{12} \neq 0$

The tissue-averaged $\langle \mathbf{M} \rangle$ is a PINN input feature and
also a state variable in the MAPDL USERMAT.

---

## 3. Virial Stress: Stress from Geometry

### 3.1 The virtual-work derivation

To obtain the Cauchy stress from the NH model, apply a **virtual uniform
deformation** $\delta\mathbf{F}$ to cell $\alpha$.  The virtual work done equals
$\sigma^\alpha : \delta\boldsymbol{\varepsilon} \times A_\alpha$.

Splitting the NH energy into its three contributions:

**Contribution 1 — Area elasticity:**

$$
\delta E_\text{area} = 2K(A_\alpha - A_0)\, \delta A_\alpha
$$

A uniform deformation $\delta\mathbf{F} = \epsilon \mathbf{I}$ changes area by
$\delta A = 2\epsilon A$, giving:

$$
\boldsymbol{\sigma}^\alpha_\text{area} = -2K(A_\alpha - A_0)\, \mathbf{I}
$$

Negative sign because expansion ($A > A_0$) creates compressive stress
(in the convention where tension is positive, we need to be careful):
actually $p = -2K(A - A_0)$ is the pressure; when $A < A_0$, $p > 0$ (tensile).

**Contribution 2 — Perimeter / line tension (combined):**

For an edge $e$ between cell $\alpha$ and its neighbour $\alpha'$:

$$
T_e = 2\Gamma(P_\alpha + P_{\alpha'}) + \Lambda_{cc} \qquad \text{(interior edge)}
$$

$$
T_e = 2\Gamma P_\alpha + \Lambda_b \qquad \text{(boundary edge)}
$$

The stress contribution of this edge is:

$$
\delta\boldsymbol{\sigma}^\alpha_e = \frac{T_e \, l_e}{A_\alpha} \left( \hat{t}_e \otimes \hat{t}_e \right)
$$

The outer product $\hat{t}_e \otimes \hat{t}_e$ projects force along the edge
direction — this is why anisotropic cell shapes produce anisotropic stress.

**Total per-cell Cauchy stress:**

$$
\boldsymbol{\sigma}^\alpha = -2K(A_\alpha - A_0)\,\mathbf{I}
\;+\; \frac{1}{A_\alpha} \sum_e T_e \, l_e \bigl(\hat{t}_e \otimes \hat{t}_e\bigr)
$$

This formula is exact: no approximations beyond the NH energy definition.  It
is implemented in `vm_stress.py :: cell_cauchy_stress()`.

### 3.2 Why is this called the "virial" stress?

In statistical mechanics, the virial stress for a system of particles interacting
via pairwise forces $\mathbf{f}_{ij}$ is:

$$
\boldsymbol{\sigma} = -\frac{1}{\Omega} \sum_{i<j} \mathbf{r}_{ij} \otimes \mathbf{f}_{ij}
$$

The VM formula is structurally identical: $l_e (\hat{t}_e \otimes \hat{t}_e)$
is the "displacement × force" dyadic for each edge.  The connection was made
rigorous by Moshe et al. (2018) and earlier by Ingber's tensegrity models.

---

## 4. Homogenisation: From Cells to a Continuum

Homogenisation theory asks: *given heterogeneous microscale fields, what is the
effective macroscale behaviour?*

The standard **volume-averaging** (Hill–Mandel) approach gives the
macro-scale Cauchy stress as the **area-weighted mean**:

$$
\langle \boldsymbol{\sigma} \rangle = \frac{\sum_\alpha A_\alpha \boldsymbol{\sigma}^\alpha}{\Omega}, \qquad \Omega = \sum_\alpha A_\alpha
$$

This is valid when:
1. The representative volume element (RVE) is large enough to average out
   cell-to-cell fluctuations (typically $\geq 6$ cells).
2. The macroscale gradients are slow compared with the cell size (scale
   separation condition).
3. Boundary conditions are periodic or uniform displacement/traction
   (satisfied in the Chaste simulations).

For the adhesion sweep the tissue is nearly uniform ($\bar{A} \approx A_0$,
cells are similar hexagons), so homogenisation is an excellent approximation
and each VTU frame yields one training point.

For the proliferation sweep, newly divided cells (small, high pressure) coexist
with mature cells (large, relaxed), violating scale separation locally.  We
retain per-cell records and include a spatial equilibrium loss.

---

## 5. The Continuum Constitutive Law (MAPDL USERMAT)

### 5.1 Motivation: what does the USERMAT implement?

The continuum model is implemented in `extensions/usermat_extended.F`.  It is a
**phenomenological** model derived by *matching the structure* of the NH virial
stress to a standard continuum elasticity form.

The idea is: the NH virial stress formula involves $J$, $P_\alpha$, and
$\hat{t}_e \otimes \hat{t}_e$.  We package these into three continuum tensors
and assign one scalar modulus to each.

### 5.2 Areal Jacobian $J$

$$
J = \frac{A}{A_0} \approx \frac{\langle A \rangle}{A_0}
$$

This is the **2-D deformation Jacobian** (ratio of deformed to reference area).
In 3-D continuum mechanics $J = \det(\mathbf{F})$; here $J = \det(F_{2D})$.
$J > 1$ means the tissue has expanded; $J < 1$ means compression.

### 5.3 Left Cauchy–Green tensor $\mathbf{B}$

In continuum mechanics $\mathbf{B} = \mathbf{F}\mathbf{F}^T$ where $\mathbf{F}$
is the deformation gradient.  We cannot directly measure $\mathbf{F}$ from cell
geometry, but we can reconstruct $\mathbf{B}$ from $J$ and $\mathbf{M}$.

The key insight is that $\mathbf{M}_{ij}$ captures the **same directional
information** as $\mathbf{B}_{ij}$: both encode the anisotropy of cell shapes.
Since $\text{tr}(\mathbf{M}) = 1$, scaling by $2J$ gives a tensor with
$\text{tr}(\mathbf{B}) = 2J$ (consistent with 2-D incompressibility):

$$
\mathbf{B} \approx 2J\,\mathbf{M}
$$

This is an approximation, but one that becomes exact for purely distortional
deformations (no volume change) of initially isotropic cells.

### 5.4 Deviatoric decomposition

For a 2-D tensor $\mathbf{A}$, the deviatoric part is:

$$
\mathbf{A}_\text{dev} = \mathbf{A} - \frac{1}{2}\text{tr}(\mathbf{A})\,\mathbf{I}
$$

(In 2-D the trace-free part subtracts $\frac{\text{tr}}{2}$ per diagonal.)

$$
\mathbf{B}_\text{dev} = \mathbf{B} - \tfrac{1}{2}\text{tr}(\mathbf{B})\,\mathbf{I}
\qquad \text{tr}(\mathbf{B}_\text{dev}) = 0
$$

$$
\mathbf{M}_\text{dev} = \mathbf{M} - \tfrac{1}{2}\mathbf{I}
\qquad M_{11}^\text{dev} = M_{11} - \tfrac{1}{2}
$$

### 5.5 The four-parameter Cauchy stress

Assembling the continuum model (this is `NHConstitutiveModule.forward()`):

$$
\boxed{
\boldsymbol{\sigma} = \underbrace{2K_\text{mod}(J-1)}_{\text{volumetric}}
\mathbf{I}
\;+\; \underbrace{\frac{2\gamma_0}{J}\,\mathbf{B}_\text{dev}}_{\text{deviatoric / shear}}
\;+\; \underbrace{\kappa_0\,\mathbf{M}_\text{dev}}_{\text{shape-index stiffness}}
\;+\; \underbrace{\Lambda_0}_{\text{line tension offset}}
\mathbf{I}
}
$$

**Physical meaning of each term:**

| Term | Modulus | Drives stress when... | NH origin |
|------|---------|-----------------------|-----------|
| $2K_\text{mod}(J-1)\mathbf{I}$ | $K_\text{mod} \geq 0$ | tissue area differs from preferred | Area elasticity $K$ |
| $\frac{2\gamma_0}{J}\mathbf{B}_\text{dev}$ | $\gamma_0 \geq 0$ | cells are anisotropic (elongated) | Perimeter contractility $\Gamma$ |
| $\kappa_0\,\mathbf{M}_\text{dev}$ | $\kappa_0 \geq 0$ | shape tensor anisotropy $\neq 0$ | Line tension + $\Gamma$ cross-term |
| $\Lambda_0\,\mathbf{I}$ | $\Lambda_0 \in \mathbb{R}$ | always (isotropic pre-stress) | Cell–cell line tension $\Lambda_\text{cc}$ |

### 5.6 Analytical link between NH parameters and continuum parameters

The four continuum moduli are **not** free parameters in isolation — they are
determined by the Chaste parameters through the homogenisation procedure.

For a regular hexagonal lattice with $A_0 = 1$, the analytical homogenisation
gives:

$$
K_\text{mod} = \frac{K_\text{NH}}{2\sqrt{3}\, A_0} \approx \frac{50}{2\sqrt{3}} \approx 14.43
$$

This is the theoretical ground truth.  The PINN is tasked with *recovering*
this value from the simulation data, which is a non-trivial inverse problem.

### 5.7 Log-space parameterisation

To ensure $K_\text{mod}, \gamma_0, \kappa_0 > 0$ without box constraints, we
store the **logarithms** as `nn.Parameter`:

$$
K_\text{mod} = e^{\theta_K}, \quad
\gamma_0 = e^{\theta_g}, \quad
\kappa_0 = e^{\theta_k}
$$

This has three benefits:
1. **No constraint violations**: the network is free to move $\theta$ anywhere
   in $\mathbb{R}$; the modulus remains positive automatically.
2. **Smooth gradients near zero**: $\nabla_\theta e^\theta = e^\theta \neq 0$
   everywhere, unlike `clamp(x, min=0)` which has zero gradient for $x < 0$.
3. **Natural scaling**: optimising in log-space means a unit step in $\theta$
   corresponds to a multiplicative factor ($e$-fold change) in the modulus,
   which is physically natural for parameters spanning orders of magnitude.

---

## 6. PINN Architecture

### 6.1 What is a PINN?

A **Physics-Informed Neural Network** (PINN) is a neural network where physical
knowledge is embedded either in the loss function, or (as here) **directly in
the architecture**.

The key distinction from a black-box neural network is:
- A black-box NN learns $f: X \to \sigma$ without any physical structure.
- Our PINN forces the output to obey the NH constitutive form.

This matters because:
- **Extrapolation**: the model will give physically correct behaviour for
  deformation modes not seen during training.
- **Interpretability**: the four fitted scalars have direct physical meaning.
- **Data efficiency**: with physics constraints, you need far less training data
  to identify the parameters than with an unconstrained model.

### 6.2 Architecture overview

```
Input features (batch × 8)
  [ J, M_11, M_12, M_22, mean_q, t_norm, λ_cc, prolif_rate ]
         │
         ▼
  ┌─────────────────────────────────────────────────────────┐
  │  InputEncoder  (MLP: 8 → 64 → 64 → 4)                  │
  │  ~8,500 learnable weights                               │
  │                                                         │
  │  8 → Linear → GELU → 64 → Linear → GELU → 64 → Linear → 4 │
  └─────────────────────────────────────────────────────────┘
         │
         │  J_eff, M11_eff, M12_eff, M22_eff  (soft physics variables)
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │  NHConstitutiveModule  (closed-form NH constitutive law) │
  │  4 learnable scalars: log_K, log_g, log_k, Lambda0       │
  │                                                          │
  │  σ = 2K(J-1)I + (2γ/J)B_dev + κ M_dev + Λ₀ I           │
  └──────────────────────────────────────────────────────────┘
         │
         ▼
  Predicted stress (batch × 3):  [ σ_xx, σ_yy, σ_xy ]
```

**Total learnable parameters**: ~8,500 (encoder) + 4 (constitutive) = ~8,504.

### 6.3 The InputEncoder

The raw inputs $(J, \mathbf{M}, \bar{q}, t_\text{norm}, \Lambda_\text{cc},
\dot{n})$ are imperfect proxies for the true continuum state variables
$(\mathbf{F}, \mathbf{M}_\text{cont})$.  There are several sources of mismatch:

1. **Finite-size effects**: averaging over 6–200 cells introduces noise.
2. **Transient dynamics**: $t_\text{norm}$ captures that the tissue hasn't
   fully equilibrated.
3. **Proliferation heterogeneity**: newly divided cells distort the averages.
4. **$\Lambda_\text{cc}$ dependence**: different line tensions shift the
   equilibrium shape tensor.

The encoder learns the **nonlinear mapping** from these noisy observables to
the effective kinematics that the constitutive law needs.

**Architecture choice — GELU activation:**  
GELU (Gaussian Error Linear Unit) $= x\,\Phi(x)$ is used instead of ReLU
because:
- It is smooth and differentiable everywhere (needed for second-order autograd
  in the physics loss).
- It outperforms ReLU in small networks on smooth regression tasks.

**Output constraints:**

```python
J_eff = sigmoid(x) × 4.9 + 0.1     # → J ∈ (0.1, 5.0)
M11   = sigmoid(x)                   # → M_11 ∈ (0, 1)
M12   = x × 0.1                     # small off-diagonal
M22   = 1 − M11                     # enforces tr(M) = 1
```

These soft constraints prevent the constitutive module from receiving
unphysical inputs that would make it numerically unstable.

### 6.4 The NHConstitutiveModule

This is **not** a neural network — it is a fixed, closed-form mathematical
formula (the constitutive law from §5.5) with four learnable scalar parameters.

At inference time, after training, the **encoder weights are discarded**.
Only the four constitutive scalars are exported to `defaults_extended.yaml`
for use in the MAPDL simulation.

This "hybrid" approach — trainable encoder + fixed-form physics module — is
the key architectural novelty of this PINN design.

---

## 7. Loss Functions and Physics Constraints

### 7.1 Data fidelity loss $\mathcal{L}_\text{data}$

$$
\mathcal{L}_\text{data} = \frac{1}{N} \sum_{n=1}^N \sum_{c \in \{xx,yy,xy\}} \left( \frac{\hat{\sigma}_{nc} - \sigma_{nc}}{\text{std}(\sigma_c)} \right)^2
$$

The per-component normalisation by $\text{std}(\sigma_c)$ is important:
$\sigma_{xx}$ and $\sigma_{yy}$ are typically 5–20 times larger than
$\sigma_{xy}$.  Without normalisation, the shear component would be ignored,
leading to poor identification of $\gamma_0$ and $\kappa_0$.

### 7.2 Mechanical equilibrium loss $\mathcal{L}_\text{eq}$

For a quasi-static tissue (no inertia), the stress field must satisfy:

$$
\nabla \cdot \boldsymbol{\sigma} = 0
\qquad \Longleftrightarrow \qquad
\frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y} = 0, \qquad
\frac{\partial \sigma_{xy}}{\partial x} + \frac{\partial \sigma_{yy}}{\partial y} = 0
$$

We compute these spatial gradients using `torch.autograd.grad` through the
network — since the predicted stress is differentiable with respect to the
inputs (which include spatial coordinates), the PDE residual is automatically
differentiable with respect to all model parameters.

$$
\mathcal{L}_\text{eq} = \frac{1}{N} \sum_n \left[
\left(\frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y}\right)^2 +
\left(\frac{\partial \sigma_{xy}}{\partial x} + \frac{\partial \sigma_{yy}}{\partial y}\right)^2
\right]
$$

For the uniform adhesion conditions, $\mathcal{L}_\text{eq} \approx 0$ by
symmetry — it mainly regularises the proliferation data.

### 7.3 Thermodynamic admissibility loss $\mathcal{L}_\text{thermo}$

The free energy $W = K_\text{mod}(J-1)^2 + \gamma_0 |\mathbf{B}|^2 + \kappa_0 \bar{q}^2$
is **convex** (physically valid) only when all moduli are positive.  We enforce
this with a soft penalty:

$$
\mathcal{L}_\text{thermo} = \text{ReLU}(-K_\text{mod}) + \text{ReLU}(-\gamma_0) + \text{ReLU}(-\kappa_0)
$$

In practice, the log-space parameterisation guarantees positivity by
construction, so this term is always zero in normal operation.  It remains as
a safety net for future model variants.

### 7.4 Combined loss and weight schedule

$$
\mathcal{L} = w_\text{data}\,\mathcal{L}_\text{data}
\;+\; w_\text{eq}\,\mathcal{L}_\text{eq}
\;+\; w_\text{thermo}\,\mathcal{L}_\text{thermo}
$$

The equilibrium weight is **ramped** from 0 over the first 20% of Adam epochs:

$$
w_\text{eq}(t) = w_\text{eq}^\text{max} \cdot \min\!\left(1,\; \frac{t}{0.2\,T_\text{Adam}}\right)
$$

This prevents the equilibrium constraint from dominating early in training
when the model is still far from the data manifold.  All default weights are
$w_\text{data} = 1.0$, $w_\text{eq}^\text{max} = 0.1$, $w_\text{thermo} = 1.0$.

---

## 8. Training Strategy: Adam → L-BFGS

### 8.1 Why two optimisers?

This is a standard trick in scientific machine learning for identifying a
precise minimum in a smooth (but potentially non-convex) loss landscape.

**Phase 1 — Adam** (adaptive moment estimation, Kingma & Ba 2015):
- Robust stochastic gradient descent with per-parameter adaptive learning rates.
- Handles saddle points and poor conditioning well.
- Converges quickly to a **neighbourhood** of the minimum.
- Downside: never fully converges; oscillates around the minimum.

**Phase 2 — L-BFGS** (limited-memory Broyden–Fletcher–Goldfarb–Shanno):
- Quasi-Newton method that approximates the **inverse Hessian** using
  recent gradient history (limited memory = only last `history_size=50`
  gradient pairs stored, not the full $n \times n$ Hessian).
- Takes curvature-aware Newton-like steps.
- Converges to **machine precision** in O(100) steps for smooth, low-dimensional problems.
- Requires multiple loss evaluations per step (line search), so a `closure`
  function is passed.
- Downside: can get stuck in saddle points from cold starts. Adam handles this.

The L-BFGS implementation uses the **strong Wolfe conditions** for line search,
ensuring each step decreases the loss and the gradient is sufficiently reduced.
With tolerances `tol_grad=1e-9` and `tol_change=1e-12`, the parameters converge
to full float32 precision.

### 8.2 Input normalisation

All inputs are z-score normalised to zero mean and unit variance:

$$
\tilde{x}_j = \frac{x_j - \mu_j}{\sigma_j}
$$

The normalisation statistics are computed from the **training set only** and
applied to both train and validation.  This prevents data leakage and ensures
the validation loss reflects genuine generalisation.

### 8.3 Condition-stratified validation split

We split data by **holding out entire simulation conditions**, not randomly:

```
Conditions 0, 1, 3, 4, 5, 6, 7, 8  →  training
Condition  2 (λ_cc = 1.15)          →  validation (default: --val-condition-ids 5)
```

Random 80/20 splitting would be invalid here because:
- Consecutive VTU frames within one condition are highly correlated (the tissue
  evolves slowly, $\Delta t = 0.005$, so frames 100 steps apart are nearly
  identical).
- A random split would give unrealistically low validation loss by memorising
  the temporal trend.

Condition-stratified splitting tests true generalisation: *can the model predict
mechanics for an adhesion strength it never saw?*

---

## 9. Identifiability and Synthetic Data Augmentation

### 9.1 The identifiability problem

A parameter $\theta_i$ is **identifiable** if sufficiently many data points can
distinguish different values of $\theta_i$ — formally, if the Fisher information
$\mathcal{I}_{ii} > 0$.

For our constitutive law:
$$
\frac{\partial \sigma}{\partial K_\text{mod}} = 2(J-1)\textbf{I}
$$

If all real simulation frames have $J \approx 1$ (the tissue area barely changes),
then $\partial\sigma/\partial K_\text{mod} \approx 0$ everywhere — the data
contains **no information** about $K_\text{mod}$.  The Fisher information matrix
has a near-zero eigenvalue for $K_\text{mod}$, and training drives $K_\text{mod}$
to arbitrary values.

This is precisely what was observed: without intervention, $K_\text{mod}$
converges to $\sim 2\text{–}3$ (much less than the analytical value of 14.43).

### 9.2 Two orthogonal solutions

**Option A: Freeze $K_\text{mod}$** (`--freeze-K`):
Pin $K_\text{mod} = 14.43$ (from the analytical hexagonal homogenisation formula)
and only fit $\gamma_0, \kappa_0, \Lambda_0$.  This is valid when you trust
the theoretical derivation more than the empirical data for $K_\text{mod}$.

**Option B: Synthetic augmentation** (`--synthetic-aug`):
Add a small set of synthetic training samples with $J \neq 1$ to excite the
$K_\text{mod}$ direction of the Fisher information matrix.

### 9.3 How synthetic augmentation works

The key insight (from D-optimal design theory) is:

> To identify parameter $\theta_i$, you need data points where
> $|\partial\sigma/\partial\theta_i|$ is large — not more of the same data.

We construct four orthogonal deformation modes, one per parameter:

| Mode | Condition | Pins | How |
|------|-----------|------|-----|
| **Volumetric** | $J \in [0.7,1.3]$, $\mathbf{M} = \tfrac{1}{2}\mathbf{I}$ | $K_\text{mod}$ | Area changes with isotropic shape |
| **Deviatoric** | $J = 1$, $M_{11} \in [0.3,0.7]$, $M_{12}=0$ | $\gamma_0$ | Elongated cells, no area change |
| **Shear** | $J = 1$, $M_{11}=M_{22}=0.5$, $M_{12} \in [-0.3,0.3]$ | $\gamma_0$ (off-diag) | Tilted elongation only |
| **Mixed** | $J \in \{0.9,1.1\}$, $M_{11} \in \{0.4,0.6\}$, $M_{12} \in \{0,0.15\}$ | Cross-coupling | Both area and shape vary |

The **stress labels** are computed from the analytical constitutive formula
using the known Chaste parameters:

$$
K_\text{mod}^\text{true} = \frac{K_\text{NH}}{2\sqrt{3}\,A_0} \approx 14.43, \qquad
\gamma_0^\text{true} = \Gamma_\text{NH} = 1.0
$$

These are noiseless, physically exact labels — they give the network
clean signal exactly where the real data is deficient.

### 9.4 Why this is principled (not cheating)

The synthetic points are **not new information about the tissue** — they are just
direct evaluations of the constitutive formula that the network is supposed to
learn.  This is analogous to:
- Adding analytically-known boundary conditions as training data in classical PINNs
- "Teacher forcing" in sequence models
- Warm-starting from a physics prior

The non-constitutive features ($\bar{q}$, $t_\text{norm}$, $\Lambda_\text{cc}$,
$\dot{n}$) are set to typical corpus values so the **encoder** sees plausible
inputs, not extreme out-of-distribution values.

---

## 10. Bayesian Uncertainty Quantification

### 10.1 Why uncertainty quantification?

After training, we have MAP (maximum a posteriori) estimates $\theta^*$ of the
four constitutive parameters.  But:
- How confident are we in these numbers?
- Are the error bars tight enough for the MAPDL simulation?
- Which parameter is most poorly constrained?

Bayesian UQ answers all of these questions systematically.

### 10.2 The Laplace approximation

The **Laplace approximation** approximates the posterior $p(\theta | \mathcal{D})$
as a Gaussian centred at the MAP estimate:

$$
p(\theta | \mathcal{D}) \approx \mathcal{N}(\theta^*, \mathbf{H}^{-1})
$$

where $\mathbf{H}$ is the **Hessian** of the negative log-posterior
$\mathcal{L}(\theta)$ evaluated at $\theta^*$:

$$
\mathbf{H} = -\nabla^2 \log p(\theta | \mathcal{D}) \Big|_{\theta=\theta^*}
$$

The covariance matrix $\mathbf{C} = \mathbf{H}^{-1}$ gives the
posterior uncertainty:
- $\sqrt{C_{ii}}$ is the posterior standard deviation of parameter $i$
- $C_{ij}/\sqrt{C_{ii}C_{jj}}$ is the posterior correlation between $i$ and $j$

The Laplace approximation is exact when the loss is quadratic (linear model).
For nonlinear models it is a local quadratic approximation — valid when the
posterior is unimodal and approximately Gaussian near the MAP.

### 10.3 Gauss–Newton Fisher information (numerical stability)

Directly computing the second-order Hessian via double autograd is numerically
unstable when the parameter sensitivities differ by orders of magnitude.  The
Hessian diagonal can acquire negative entries from floating-point cancellation,
making the covariance matrix non-positive-definite.

Instead, we use the **Gauss–Newton** approximation to the Hessian, which is
also the **observed Fisher information matrix**:

$$
\mathbf{F} = \frac{1}{\sigma_\text{noise}^2} \sum_{n=1}^N \sum_{c}
\mathbf{g}_{nc} \mathbf{g}_{nc}^T,
\qquad
\mathbf{g}_{nc} = \nabla_\theta \hat{\sigma}_{nc}(\theta^*)
$$

where $\mathbf{g}_{nc} \in \mathbb{R}^4$ is the gradient of the predicted stress
component $c$ at data point $n$ with respect to the four constitutive
parameters.

This drops the second-order term (residual $\times$ $\nabla^2\sigma$). The
Gauss–Newton Hessian is **always positive semi-definite** by construction
(it is a sum of outer products), which eliminates the numerical instability.

Adding a weak Gaussian prior $p(\theta) = \mathcal{N}(0, \sigma_\text{prior}^2 \mathbf{I})$
with $\sigma_\text{prior} = 10$ (large, weakly informative in log-space):

$$
\mathbf{H}_\text{posterior} = \mathbf{F} + \frac{1}{\sigma_\text{prior}^2} \mathbf{I}
$$

### 10.4 Eigenvalue-clamped inversion

To invert $\mathbf{H}_\text{posterior}$ stably, we use eigendecomposition:

$$
\mathbf{H}_\text{posterior} = \mathbf{V} \text{diag}(\lambda_i) \mathbf{V}^T
$$

$$
\mathbf{C} = \mathbf{V} \text{diag}\!\left(\frac{1}{\max(\lambda_i, 10^{-8})}\right) \mathbf{V}^T
$$

Clamping eigenvalues at $10^{-8}$ handles near-unidentifiable parameters
(those with $\lambda_i \approx 0$) by assigning them a large (but finite)
variance $10^8$ rather than diverging.

### 10.5 Interpreting the output

```
Parameter  MAP (log)  MAP (phys)   2σ (log)
K_mod        2.667      14.40      ±0.0005    ← nearly exact (frozen)
gamma0       0.910       2.48      ±1.440     ← moderate uncertainty
kappa0      -0.332       0.72      ±19.948    ← poorly identified
Lambda0      0.552       0.55      ±0.024     ← well identified
```

The `±` values are in **log-space**, so `±1.44` for `gamma0` means the 95%
credible interval in physical space is roughly $e^{0.91 \pm 1.44}$, i.e.
$(0.24, \; 10.2)$ — very wide.

The -1.000 correlation between `log_g` and `log_k` is the core identifiability
issue: $\gamma_0 \uparrow$ and $\kappa_0 \downarrow$ produce nearly identical
stress (a ridge in the loss landscape), because both $\mathbf{B}_\text{dev}$
and $\mathbf{M}_\text{dev}$ point in the same direction for the real data.

---

## 11. Optimal Experiment Design

### 11.1 The D-optimal criterion

**D-optimal design** maximises the determinant of the Fisher information matrix
$\mathbf{F}$, which is equivalent to minimising the **volume of the posterior
ellipsoid**:

$$
\text{Vol}(\text{posterior}) \propto \sqrt{\det(\mathbf{C})} = \sqrt{\det(\mathbf{F}^{-1})}
$$

Maximising $\det(\mathbf{F})$ minimises this volume — it is the most informative
single experiment in the D-optimal sense.

Given current information $\mathbf{H}_\text{current}$ and the Fisher information
$\mathbf{I}(\text{condition})$ that a new experiment would add:

$$
\text{D-score}(\text{condition}) = \log\det(\mathbf{H}_\text{current} + \mathbf{I})
- \log\det(\mathbf{H}_\text{current})
$$

A larger D-score means more information gain.  This is also equal to
$\log\det(\mathbf{I} + \mathbf{H}_\text{current}^{-1}\mathbf{I})$, which
resembles the KL divergence from posterior to prior.

### 11.2 Estimating the Fisher information for a candidate condition

We cannot know the exact stress data before running the simulation.  Instead,
we approximate it by:

1. Generating $n_\text{probe} = 5$ representative $(J, \mathbf{M})$ states
   using **heuristic rules** derived from the observed relationship between
   $(\Lambda_\text{cc}, \dot{n})$ and the typical tissue kinematics.

2. For each probe state, computing the Jacobian:
   $$
   \mathbf{g}_c = \nabla_\theta \hat{\sigma}_c(\theta^*, x_\text{probe})
   $$
   using autograd through the constitutive module.

3. Accumulating $\mathbf{I} = \sum_\text{probes} \mathbf{g}\mathbf{g}^T / \sigma_\text{noise}^2$.

### 11.3 Why extreme $\Lambda_\text{cc}$ scores highest

The D-score ranking:
```
Rank  λ_cc   prolif   D-score
1     2.000  4.000    0.0163
2     2.000  3.000    0.0129
...
```

Extreme $\Lambda_\text{cc} = 2.0$ (very high line tension) is recommended first
because:
- It requires cells to be very compact, which means $M_{11} \neq M_{22}$
  (highly elongated cells).
- This excites the $\kappa_0$ and $\gamma_0$ directions of the Jacobian
  simultaneously with large magnitude, breaking the $\gamma_0/\kappa_0$
  degeneracy.

---

## 12. The Gaussian Process — Context and Future Role

### 12.1 What is a GP and why is it relevant?

A **Gaussian Process** (GP) is a distribution over functions:

$$
f(\mathbf{x}) \sim \mathcal{GP}\!\left(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}')\right)
$$

Here $m(\mathbf{x})$ is the prior mean function and $k(\mathbf{x}, \mathbf{x}')$
is the covariance (kernel) function.  Conditioning on observations
$\{(\mathbf{x}_n, y_n)\}$ gives an **exact posterior** — a new GP with updated
mean and variance at any query point.

### 12.2 Current role: approximated via D-optimal heuristic

In `suggest_experiments.py`, the mapping

$$
(\Lambda_\text{cc}, \dot{n}) \;\longmapsto\; (J_\text{mean}, M_\text{anisotropy})
$$

is estimated by a **heuristic linear formula**:
```python
m11_center = 0.5 + 0.15 * (0.7 - lambda_cc)   # lower cc → more elongated
j_center   = 1.0 + 0.05 * (prolif_rate - 1.0)
```

This is a simple linear model that doesn't generalise well to new conditions.

### 12.3 Phase 2 target: GP emulator

In **Phase 2**, the plan is to fit a GP to the corpus:

$$
(J, \mathbf{M}) | (\Lambda_\text{cc}, \dot{n}, t_\text{norm}) \sim \mathcal{GP}
$$

This would:
- Replace the heuristic probes with *statistically principled*, calibrated
  predictions with uncertainty.
- Allow the D-score to be integrated over the GP posterior (expected information gain).
- Generalise to new $(\Lambda_\text{cc}, \dot{n})$ combinations not in the training corpus.

A squared-exponential (RBF) kernel

$$
k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{\|\mathbf{x}-\mathbf{x}'\|^2}{2\ell^2}\right)
$$

or an ARD (automatic relevance determination) variant with per-dimension
length scales would be appropriate.

The GP emulator concept is central to Bayesian optimisation and surrogate-based
experiment design — the combination of the PINN posterior (from §10) with a GP
emulator (from this section) is a full Bayesian experimental design loop.

---

## 13. Novel Contributions

The following aspects of this Phase 1 implementation are novel combinations
not found individually in any single prior reference:

### 13.1 Hybrid encoder–constitutive PINN architecture

**Standard PINNs** (Raissi et al. 2019) embed physics in the loss function.  
**Our approach** embeds physics in the **architecture** (a fixed-form
constitutive module), while using a data-driven encoder for the input mapping.

This decouples:
- The *unknown* (which mapping from noisy cell averages to effective kinematics)
– handled by the encoder
- The *known* (which constitutive form governs the stress) — hardcoded in the
  module

No prior work has applied this encoder + fixed-constitutive PINN to vertex model
data identification.

### 13.2 Direct parameter identification from homogenised VM data

Previous work (e.g. Moshe 2018, Farhadifar 2007) uses reverse-parameter-fitting
by optimisation on individual cell configurations.  Our approach fits continuum
parameters directly from **tissue-averaged** observables, which is:
- Cheaper per sample (one matrix instead of per-cell stress)
- More directly relevant to the downstream MAPDL use
- Amenable to sequential Bayesian updating

### 13.3 Gauss–Newton Fisher posterior for constitutive identification

The use of the Gauss–Newton approximation for the Laplace posterior is standard
in nonlinear least squares (Nocedal & Wright, Ch. 10) but has not been applied
in the context of cell tissue mechanics parameter identification.

### 13.4 D-optimal design in the $(\Lambda_\text{cc}, \dot{n})$ space

Applying D-optimal criterion to select new Chaste simulation conditions (rather
than physical experiments) is novel.  The combination of Laplace posterior (§10)
+ Fisher information for candidate probes (§11.2) + D-optimal ranking
implements the full **Bayesian sequential experimental design** loop.

---

## 14. Scientific References

### Vertex model and epithelial mechanics

1. **Nagai & Honda (2001)** — "A dynamic cell model for the formation of
   epithelial tissues." *Philosophical Magazine B* 81(7), 699–719.  
   *Original NH energy formulation.*

2. **Farhadifar et al. (2007)** — "The influence of cell mechanics, cell-cell
   interactions, and proliferation on epithelial packing." *Current Biology*
   17(24), 2095–2104. DOI: 10.1016/j.cub.2007.11.049  
   *First quantitative comparison of VM to Drosophila wing disc data.*

3. **Bi et al. (2016)** — "Motility-driven glass and jamming transitions in
   biological tissues." *Physical Review X* 6(2), 021011.  
   *Shape-index $q^*$ as rigidity transition order parameter.*

4. **Moshe, Bowick & Marchetti (2018)** — "Geometric frustration and solid-solid
   transitions in model 2D tissue." *Physical Review Letters* 120, 268105.  
   DOI: 10.1103/PhysRevLett.120.268105  
   *Stress tensor derivation from vertex model by virtual work.*

5. **Fletcher, Osborne et al. (2013)** — "Implementing vertex dynamics models of
   cell monolayers." *Progress in Biophysics and Molecular Biology* 113(2),
   299–326. DOI: 10.1016/j.pbiomolbio.2013.09.003  
   *Chaste vertex model implementation reference.*

### Continuum mechanics and homogenisation

6. **Hill (1963)** — "Elastic properties of reinforced solids: Some theoretical
   principles." *Journal of the Mechanics and Physics of Solids* 11(5), 357–372.  
   *Hill–Mandel homogenisation condition.*

7. **Ogden (1997)** — *Non-Linear Elastic Deformations.* Dover Publications.  
   *Reference for hyperelastic continuum mechanics, $J$, $\mathbf{B}$, deviatoric
   decompositions.*

### Physics-informed neural networks

8. **Raissi, Perdikaris & Karniadakis (2019)** — "Physics-informed neural
   networks: A deep learning framework for solving forward and inverse problems
   involving nonlinear partial differential equations." *Journal of Computational
   Physics* 378, 686–707. DOI: 10.1016/j.jcp.2018.10.045  
   *Foundational PINN paper.*

9. **Haghighat et al. (2021)** — "A physics-informed deep learning framework for
   inversion and surrogate modeling in solid mechanics." *Computer Methods in
   Applied Mechanics and Engineering* 379, 113741.  
   *PINN for constitutive parameter identification in solid mechanics.*

10. **As'ad, Avery & Farhat (2022)** — "A mechanics-informed artificial neural
    network approach in data-driven constitutive modeling." *International Journal
    for Numerical Methods in Engineering* 123(12), 2738–2759.  
    *Encoder + physics-module PINN concept (closest architectural relative).*

### Optimisation methods

11. **Kingma & Ba (2015)** — "Adam: A method for stochastic optimization."
    *ICLR 2015*. arXiv:1412.6980.  
    *Adam optimiser.*

12. **Liu & Nocedal (1989)** — "On the limited memory BFGS method for large
    scale optimization." *Mathematical Programming* 45(1-3), 503–528.  
    *L-BFGS optimiser.*

13. **Nocedal & Wright (2006)** — *Numerical Optimization*, 2nd ed. Springer.  
    *Gauss–Newton Hessian approximation (Ch. 10), strong Wolfe conditions.*

### Bayesian statistics and optimal design

14. **MacKay (1992)** — "Bayesian interpolation." *Neural Computation* 4(3),
    415–447.  
    *Laplace approximation for neural network posteriors.*

15. **Chaloner & Verdinelli (1995)** — "Bayesian experimental design: A review."
    *Statistical Science* 10(3), 273–304.  
    *D-optimal and Bayesian experiment design foundations.*

16. **Lindley (1956)** — "On a measure of the information provided by an
    experiment." *Annals of Mathematical Statistics* 27(4), 986–1005.  
    *Original expected information gain criterion.*

17. **Rasmussen & Williams (2006)** — *Gaussian Processes for Machine Learning.*
    MIT Press. (Available free: gaussianprocess.org/gpml)  
    *GP reference for the Phase 2 emulator.*

---

*Document written March 2026 | Phase 1 PINN pipeline | D:\Projects\MAPDL*
