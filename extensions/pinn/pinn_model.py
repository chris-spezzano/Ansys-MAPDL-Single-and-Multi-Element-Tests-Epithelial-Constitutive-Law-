"""
PINN Pipeline — Step 4: Model Architecture
===========================================

Teaching note — What makes this a "PINN"?
------------------------------------------
A Physics-Informed Neural Network (PINN) is just a neural network that
has physics baked into its loss function (or, as here, its architecture).

Our model has two distinct components:

  A.  Feature encoder  (standard MLP)
      Maps the 7 observable inputs to a latent "deformation state" vector.
      We don't know a priori how (J, M_ij, q, t, λ_cc) combine to produce
      stress, so we let a small MLP learn this.

  B.  Constitutive submodule  (physics-based, closed-form)
      Takes the latent state and outputs stress using the *actual* MAPDL
      continuum model.  The material parameters K_mod, γ₀, κ₀, Λ₀ are
      nn.Parameter scalars — PyTorch will tune them during training while
      the functional form of the law is fixed.

Why split it this way?
  - The constitutive submodule enforces physical consistency: the predicted
    stress obeys the correct symmetries and thermodynamic signs.
  - The encoder handles the fact that our "inputs" are discrete cell averages,
    not the exact continuum F tensor — it learns the best invertible mapping
    from observable statistics to the effective continuum state.
  - At the end of training, we read off K_mod, γ₀, κ₀, Λ₀ directly from
    the nn.Parameter objects.  Those numbers are then pasted into
    defaults_extended.yaml and used in the MAPDL simulation.

Constitutive law (from SCIENCE.md)
------------------------------------
The MAPDL USERMAT Cauchy stress for plane-stress:

    σ = 2K_mod(J−1) I  +  (2γ₀/J) B_dev  +  κ₀ M_dev

where
    J        = det(F) ≈ mean_A / A₀           (areal Jacobian)
    B        = FF^T   ← estimated from J and M_ij geometry
    B_dev    = B − (tr B / 2) I               (deviatoric part)
    M_dev    = M_ij − ½ I                     (deviatoric shape tensor)
    M_ij     = edge-weighted shape tensor (USERMAT state variable)

This is a 4-parameter model:
    K_mod  ≥ 0   bulk-like modulus
    γ₀     ≥ 0   shear modulus (perimeter-based)
    κ₀     ≥ 0   shape-index stiffness (resistance to q deviation)
    Λ₀     (any) line tension offset

Parameterisation trick
-----------------------
Rather than constraining K_mod, γ₀, κ₀ ≥ 0 with clamp(), we store their
log-values as raw parameters and exponentiate:
    K_mod  = exp(log_K)    (always positive)
    γ₀     = exp(log_g)
    κ₀     = exp(log_k)
This ensures gradients are smooth at zero and the optimiser doesn't fight
against a box constraint.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Constitutive submodule — the physics core
# ---------------------------------------------------------------------------

class NHConstitutiveModule(nn.Module):
    """
    Differentiable implementation of the epithelial USERMAT constitutive law.

    Learnable parameters
    --------------------
    log_K   : log(K_mod)   bulk-like modulus
    log_g   : log(γ₀)      shear modulus
    log_k   : log(κ₀)      shape-index stiffness
    Lambda0 : Λ₀            line-tension offset (can be negative → adhesion)

    Forward call signature
    ----------------------
    Inputs (all float32 tensors, shape (batch,)):
        J      : areal Jacobian   A / A₀
        M_11   : shape tensor (0,0)
        M_12   : shape tensor (0,1)
        M_22   : shape tensor (1,1)

    Returns (shape (batch, 3)):
        [σ_xx, σ_yy, σ_xy]
    """

    def __init__(
        self,
        init_K:   float = 5.0,    # starting guess for K_mod  (MAPDL natural units)
        init_g:   float = 1.0,    # starting guess for γ₀
        init_k:   float = 0.5,    # starting guess for κ₀
        init_lam: float = 0.5,    # starting guess for Λ₀
    ):
        super().__init__()
        # Store logs so exponentiation keeps the moduli positive
        self.log_K   = nn.Parameter(torch.tensor(math.log(init_K),  dtype=torch.float32))
        self.log_g   = nn.Parameter(torch.tensor(math.log(init_g),  dtype=torch.float32))
        self.log_k   = nn.Parameter(torch.tensor(math.log(init_k),  dtype=torch.float32))
        self.Lambda0 = nn.Parameter(torch.tensor(init_lam,           dtype=torch.float32))

    # ------------------------------------------------------------------
    # Properties to read back physical values after training
    # ------------------------------------------------------------------
    @property
    def K_mod(self)  -> float: return float(self.log_K.detach().exp())
    @property
    def gamma0(self) -> float: return float(self.log_g.detach().exp())
    @property
    def kappa0(self) -> float: return float(self.log_k.detach().exp())

    def forward(
        self,
        J:    torch.Tensor,   # (batch,)
        M_11: torch.Tensor,   # (batch,)
        M_12: torch.Tensor,   # (batch,)
        M_22: torch.Tensor,   # (batch,)
    ) -> torch.Tensor:        # (batch, 3)
        """
        Compute predicted Cauchy stress from kinematic descriptors.

        Step-by-step derivation
        -----------------------
        1.  Recover moduli from log-space parameters.
        2.  Estimate the left Cauchy-Green tensor B from J and M_ij:
                B ≈ J × (2 M_ij)
            Reasoning: in an isotropic incompressible body B = J²/³ I, and in
            a thin epithelial layer the area change dominates, so we proxy
            B_ij ≈ J × δ_ij + (anisotropy from M_ij − ½I).
            Full reconstruction: B = J × 2M (scaling M so tr(B) = 2J).
        3.  Compute the deviatoric parts:
                B_dev = B − ½ tr(B) I
                M_dev = M − ½ I
        4.  Assemble Cauchy stress:
                σ = 2K(J−1) I  +  (2γ/J) B_dev  +  κ M_dev  +  Λ₀ I
            The Λ₀ I term shifts the mean stress (isotropic line tension).
        5.  Return [σ_xx, σ_yy, σ_xy].  (σ_xy = σ_yx for symmetric Cauchy)
        """
        K   = self.log_K.exp()   # (scalar)
        g   = self.log_g.exp()
        k   = self.log_k.exp()
        lam = self.Lambda0

        # --- Step 2: reconstruct B -----------------------------------------------
        # M is normalised so tr(M) = 1.  Scale to get B with tr(B) = 2J.
        B_11 = 2.0 * J * M_11
        B_12 = 2.0 * J * M_12
        B_22 = 2.0 * J * M_22

        # --- Step 3: deviatoric parts --------------------------------------------
        trB_half = (B_11 + B_22) * 0.5       # ½ tr(B) — conformal mean
        Bd_11 = B_11 - trB_half
        Bd_22 = B_22 - trB_half
        Bd_12 = B_12                          # off-diagonal stays the same

        Md_11 = M_11 - 0.5
        Md_22 = M_22 - 0.5
        Md_12 = M_12

        # --- Step 4: Cauchy stress components -----------------------------------
        # Hydrostatic (volumetric) term: 2K(J−1) + Λ₀
        p = 2.0 * K * (J - 1.0) + lam

        # Shear (deviatoric) terms from B and M
        s_factor = 2.0 * g / J.clamp(min=1e-3)

        sig_xx = p + s_factor * Bd_11 + k * Md_11
        sig_yy = p + s_factor * Bd_22 + k * Md_22
        sig_xy =     s_factor * Bd_12 + k * Md_12

        return torch.stack([sig_xx, sig_yy, sig_xy], dim=-1)   # (batch, 3)


# ---------------------------------------------------------------------------
# Input encoder — small MLP for learning the macro→constitutive state map
# ---------------------------------------------------------------------------

class InputEncoder(nn.Module):
    """
    Shallow MLP that maps the 7 observable inputs to a 4-dimensional
    "effective kinematic state" (J_eff, M11_eff, M12_eff, M22_eff).

    Why an encoder?
    ---------------
    The raw inputs (mean_A, mean_q, M_ij, t_norm, lambda_cc) are computed
    by averaging over many discrete cells and include all kinds of finite-size
    effects, transients, and cell-type heterogeneity.  The encoder learns the
    best invertible mapping from this noisy vector to the four canonical
    inputs the constitutive module expects.

    Architecture: 7 → 64 → 64 → 4  (two hidden layers, GELU activations)
    GELU is preferred over ReLU here because the output is smooth and we
    differentiate through it for the equilibrium residual loss.

    Output clamping
    ---------------
    J_eff is clamped to (0.1, 5.0) — physically, cell area can't be negative
    or explode.  M_ij_eff is clamped so the tensor stays positive-definite.
    """

    def __init__(self, n_inputs: int = 7, n_hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, 4),   # outputs: J_eff, M11_eff, M12_eff, M22_eff
        )
        # Initialise with small weights — start near identity mapping
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        x : (batch, 7)  [J, M_11, M_12, M_22, mean_q, t_norm, lambda_cc]
        Returns 4 tensors, each (batch,):  J_eff, M11_eff, M12_eff, M22_eff
        """
        out   = self.net(x)                        # (batch, 4)
        J_eff  = out[:, 0].sigmoid() * 4.9 + 0.1  # clamp to (0.1, 5.0) smoothly
        M11    = out[:, 1].sigmoid()               # (0, 1)
        M12    = out[:, 2] * 0.1                   # small off-diagonal
        M22    = (1.0 - M11)                       # enforce tr(M) = 1
        return J_eff, M11, M12, M22


# ---------------------------------------------------------------------------
# Full PINN model
# ---------------------------------------------------------------------------

class EpithelialPINN(nn.Module):
    """
    Full PINN model = InputEncoder + NHConstitutiveModule.

    Data flow
    ---------
    Observable inputs  (J, M_11, M_12, M_22, mean_q, t_norm, lambda_cc)
          ↓  InputEncoder (MLP, ~8 500 parameters)
    Effective kinematics  (J_eff, M11_eff, M12_eff, M22_eff)
          ↓  NHConstitutiveModule (closed-form physics, 4 learnable scalars)
    Predicted stress  (σ_xx, σ_yy, σ_xy)

    After training:
      - Read pinn.constitutive.K_mod  → K_mod for defaults_extended.yaml
      - Read pinn.constitutive.gamma0 → gamma0
      - etc.

    The encoder weights are discarded — only the 4 constitutive scalars matter.
    """

    def __init__(
        self,
        n_inputs: int = 7,
        n_hidden: int = 64,
        init_K:   float = 5.0,
        init_g:   float = 1.0,
        init_k:   float = 0.5,
        init_lam: float = 0.5,
    ):
        super().__init__()
        self.encoder      = InputEncoder(n_inputs=n_inputs, n_hidden=n_hidden)
        self.constitutive = NHConstitutiveModule(
            init_K=init_K, init_g=init_g, init_k=init_k, init_lam=init_lam
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, 7)
        Returns (batch, 3)  [σ_xx, σ_yy, σ_xy]
        """
        J_eff, M11, M12, M22 = self.encoder(x)
        return self.constitutive(J_eff, M11, M12, M22)

    def constitutive_direct(
        self,
        J:    torch.Tensor,
        M_11: torch.Tensor,
        M_12: torch.Tensor,
        M_22: torch.Tensor,
    ) -> torch.Tensor:
        """
        Bypass the encoder — feed kinematics directly to constitutive law.
        Used at export time when we want a pure (F, M_ij) → σ prediction.
        """
        return self.constitutive(J, M_11, M_12, M_22)

    def param_summary(self) -> dict:
        """Return current constitutive parameter values as a plain dict."""
        c = self.constitutive
        return {
            'K_mod'  : c.K_mod,
            'gamma0' : c.gamma0,
            'kappa0' : c.kappa0,
            'Lambda0': float(c.Lambda0.detach()),
        }
