"""
PINN Pipeline — Step 5: Physics-Informed Loss
==============================================

Teaching note — Why not just use MSE?
--------------------------------------
A pure data-fitting loss (MSE between predicted and VM stress) would work,
but we'd have no guarantee that the learned constitutive parameters are
physically meaningful.  Adding physics residuals serves two purposes:

  1. Regularisation — avoids overfitting to noise in the VM stress estimates.
  2. Extrapolation — a model trained with physical constraints generalises
     better to deformation modes not seen in the training data.

The three loss terms
---------------------
  L_data    : data fidelity — matches predicted stress to NH virial stress
              L_data = MSE(σ_pred, σ_VM)

  L_eq      : mechanical equilibrium residual (quasi-static, no inertia)
              ∇·σ = 0   ⟺   ∂σ_xx/∂x + ∂σ_xy/∂y = 0
                              ∂σ_xy/∂x + ∂σ_yy/∂y = 0
              We approximate spatial gradients using finite differences on
              the per-cell centroid positions and per-cell stress values.
              For the homogeneous adhesion dataset this is ≈ 0 by symmetry,
              so L_eq mostly activates on the proliferation data.

  L_thermo  : thermodynamic admissibility — positive-definiteness of the
              tangent modulus tensor.  We enforce this softly via:
              L_thermo = ReLU(-K_mod) + ReLU(-γ₀) + ReLU(-κ₀)
              In practice, since we use log-space params, this is zero by
              construction and serves only as a safety net.

Total loss
----------
  L = w_data × L_data  +  w_eq × L_eq  +  w_thermo × L_thermo

  Default weights:  w_data = 1.0,  w_eq = 0.1,  w_thermo = 1.0
  These can be scheduled during training (see train_pinn.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Individual loss terms
# ---------------------------------------------------------------------------

def data_loss(
    sigma_pred: torch.Tensor,   # (batch, 3)  [σ_xx, σ_yy, σ_xy]
    sigma_vm:   torch.Tensor,   # (batch, 3)  ground-truth virial stress
) -> torch.Tensor:
    """
    Mean-squared error between predicted and vertex-model Cauchy stress.

    We normalise each component by its range across the batch so that
    σ_xx, σ_yy, σ_xy contribute equally regardless of magnitude.

    Teaching note
    -------------
    In epithelial tissue, the normal stresses (σ_xx, σ_yy) are typically
    5–20× larger than the shear stress σ_xy.  Without normalisation the
    network would focus entirely on fitting σ_xx and ignore σ_xy, leading
    to poorly identified shear parameters (γ₀, κ₀).
    """
    # Per-component range (avoid division by zero)
    ranges = sigma_vm.std(dim=0).clamp(min=1e-6)        # (3,)
    diff   = (sigma_pred - sigma_vm) / ranges            # normalised residual
    return diff.pow(2).mean()


def equilibrium_loss(
    centroids:  torch.Tensor,   # (batch, 2)  cell centroid (x, y)
    sigma_pred: torch.Tensor,   # (batch, 3)  [σ_xx, σ_yy, σ_xy]
) -> torch.Tensor:
    """
    Approximate mechanical equilibrium residual using per-cell stress.

    Quasi-static momentum balance:
        ∂σ_xx/∂x + ∂σ_xy/∂y = 0     (x-component)
        ∂σ_xy/∂x + ∂σ_yy/∂y = 0     (y-component)

    We compute spatial gradients via automatic differentiation.  Because
    sigma_pred is computed as a function of the input features (which depend
    on x, y via the centroid), torch.autograd.grad gives the spatial gradients
    as long as centroids.requires_grad is True.

    Teaching note
    -------------
    For the adhesion dataset, cells are nearly uniform and the tissue is
    periodic, so ∇·σ ≈ 0 trivially.  This loss term mainly contributes
    for the proliferation data where newly divided cells (small, high
    pressure) sit next to mature cells (larger, lower pressure), creating
    genuine stress gradients.

    If centroids don't have requires_grad=True (e.g. during eval), we
    return 0 rather than crash.
    """
    if not centroids.requires_grad:
        return torch.tensor(0.0, device=sigma_pred.device)

    sig_xx = sigma_pred[:, 0]
    sig_yy = sigma_pred[:, 1]
    sig_xy = sigma_pred[:, 2]

    # Gradient of each stress component w.r.t. spatial coordinates
    def _grad(s: torch.Tensor) -> torch.Tensor:
        """Returns (batch, 2)  [∂s/∂x, ∂s/∂y]."""
        return torch.autograd.grad(
            outputs     = s.sum(),
            inputs      = centroids,
            create_graph= True,
        )[0]                                  # (batch, 2)

    grad_sxx = _grad(sig_xx)   # (batch, 2)
    grad_syy = _grad(sig_yy)
    grad_sxy = _grad(sig_xy)

    # ∂σ_xx/∂x + ∂σ_xy/∂y = 0
    res_x = grad_sxx[:, 0] + grad_sxy[:, 1]
    # ∂σ_xy/∂x + ∂σ_yy/∂y = 0
    res_y = grad_sxy[:, 0] + grad_syy[:, 1]

    return (res_x.pow(2) + res_y.pow(2)).mean()


def thermodynamic_loss(model) -> torch.Tensor:
    """
    Soft constraint: constitutive moduli must be non-negative.

    Because we use log-space parameterisation (K_mod = exp(log_K)), this
    is always ≥ 0 and the gradient is always zero in normal operation.
    This function remains as a safety net for custom model variants that
    don't use log-space parameterisation.

    Teaching note
    -------------
    The free energy W = K(J−1)² + γ|B|² + κ q̄² is convex only when
    K, γ, κ > 0.  Violating this means the tissue would spontaneously
    contract or expand under zero stress, which is non-physical.
    """
    c = model.constitutive
    K_val = c.log_K.exp()
    g_val = c.log_g.exp()
    k_val = c.log_k.exp()

    # ReLU(−x) = max(0, −x): penalises negative values
    penalty = (
        F.relu(-K_val) +
        F.relu(-g_val) +
        F.relu(-k_val)
    )
    return penalty


# ---------------------------------------------------------------------------
# Combined PINN loss
# ---------------------------------------------------------------------------

def total_loss(
    model,
    sigma_pred:  torch.Tensor,
    sigma_vm:    torch.Tensor,
    centroids:   torch.Tensor | None = None,
    w_data:      float = 1.0,
    w_eq:        float = 0.1,
    w_thermo:    float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """
    Compute the full PINN loss and return a breakdown for logging.

    Parameters
    ----------
    model       : EpithelialPINN instance (needed for thermodynamic term)
    sigma_pred  : (batch, 3) model predictions
    sigma_vm    : (batch, 3) targets from NH virial stress
    centroids   : (batch, 2) cell centroids with requires_grad=True,
                  or None to skip the equilibrium term
    w_data, w_eq, w_thermo : loss weights

    Returns
    -------
    loss   : scalar tensor (the value to call .backward() on)
    info   : dict with per-term loss values for logging/tensorboard
    """
    L_data   = data_loss(sigma_pred, sigma_vm)
    L_thermo = thermodynamic_loss(model)

    L_eq = (
        equilibrium_loss(centroids, sigma_pred)
        if centroids is not None
        else torch.tensor(0.0, device=sigma_pred.device)
    )

    loss = w_data * L_data + w_eq * L_eq + w_thermo * L_thermo

    info = {
        'loss_total' : loss.item(),
        'loss_data'  : L_data.item(),
        'loss_eq'    : L_eq.item(),
        'loss_thermo': L_thermo.item(),
    }
    return loss, info
