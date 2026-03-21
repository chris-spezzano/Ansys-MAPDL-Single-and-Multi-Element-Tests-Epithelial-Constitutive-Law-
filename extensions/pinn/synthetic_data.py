"""
PINN Pipeline — Synthetic Augmentation Data
============================================

Teaching note — Why orthogonal deformation modes?
--------------------------------------------------
The four constitutive parameters K_mod, γ₀, κ₀, Λ₀ each govern a different
*type* of deformation:

    K_mod  ← volumetric: tissue area changes  (J ≠ 1, M = ½I)
    γ₀     ← deviatoric: cell shape anisotropy via B_dev  (J·M off-diagonal)
    κ₀     ← shape-index: M_dev (elongation of M itself, independent of area)
    Λ₀     ← isotropic offset: rigid stress shift (J=1, M=½I, non-zero mean σ)

If all your real data happens to live near J≈1 (tissue area barely changes)
then the K_mod column of the Jacobian ∂σ/∂K ≈ 0 everywhere — the Fisher
information matrix has a near-zero eigenvalue for K, and no amount of more
real data fixes this.  You need data that *excites* that direction.

Approach: generate a small grid of synthetic samples by evaluating the
constitutive law directly at carefully chosen (J, M) combinations.  These
samples are *noiseless* and use the known-good Chaste parameters, so they
provide ideal signal for the degenerate direction.

How to choose the grid
----------------------
We build a minimal D-optimal-style grid using the principle of "one mode at
a time":

  Mode A — pure volumetric (pins K_mod, all others irrelevant):
      J ∈ {0.7, 0.8, 0.9, 1.1, 1.2, 1.3},   M = ½I   (isotropic cells)

  Mode B — pure deviatoric stretch (pins γ₀):
      J = 1.0,   M_11 ∈ {0.3, 0.4, 0.6, 0.7},   M_12 = 0,   M_22 = 1 − M_11

  Mode C — pure shear (pins γ₀ off-diagonal, also κ₀ via M_dev):
      J = 1.0,   M_11 = M_22 = 0.5,   M_12 ∈ {±0.1, ±0.2, ±0.3}

  Mode D — mixed elongation+shear (tests cross-coupling):
      J ∈ {0.9, 1.1},   M_11 ∈ {0.4, 0.6},   M_12 ∈ {0.0, 0.15}

Generalisation to any constitutive model
-----------------------------------------
The pattern is always the same:
  1.  Write the model as σ = f(θ, x).
  2.  Compute the Jacobian J_ij = ∂σᵢ/∂θⱼ at a nominal operating point.
  3.  Find eigenvectors of Jᵀ J with small eigenvalues — these are the
      under-determined directions.
  4.  For each under-determined parameter θⱼ, choose inputs x that maximise
      |∂σ/∂θⱼ| while minimising |∂σ/∂θₖ| for k ≠ j — i.e. excite that
      parameter in isolation.

The stress labels are computed from the SAME constitutive formula used in
training with the Chaste ground-truth parameters, so the augmented samples
are exactly consistent with what the NH model predicts.

The non-constitutive features (mean_q, t_norm, lambda_cc, prolif_rate) are
set to typical values from the real corpus so the encoder sees plausible
inputs and doesn't have to extrapolate wildly.

Usage
-----
    from extensions.pinn.synthetic_data import make_augmentation_df
    df_aug = make_augmentation_df(n_volumetric=6, n_deviatoric=8, n_shear=6)

The returned DataFrame has the same schema as build_dataset() output and can
be concatenated directly before to_tensors().
"""

from __future__ import annotations

import math
import itertools

import numpy as np
import pandas as pd

from .dataset import K_NH, GAMMA_NH, A0_NH


# ---------------------------------------------------------------------------
# Known-good Chaste parameters used to generate labels
# ---------------------------------------------------------------------------
# These come from the Chaste simulation configuration.  K_mod is derived from
# K_NH via the hexagonal homogenisation: K_mod ≈ K_NH / (2√3 A₀).
K_MOD_TRUE   = K_NH / (2.0 * math.sqrt(3.0) * A0_NH)   # ≈ 14.43
GAMMA0_TRUE  = GAMMA_NH                                  # 1.0
KAPPA0_TRUE  = 0.5                                       # best estimate from freeze-K run
LAMBDA0_TRUE = 0.55                                      # best estimate from freeze-K run

# Typical feature values for the non-constitutive inputs
# (encoder needs plausible values; these are corpus medians)
_MEAN_Q_REF    = 3.8
_T_NORM_REF    = 0.5
_LAMBDA_CC_REF = 0.7
_PROLIF_REF    = 1.0

# Synthetic condition id — well outside real range so it can be held out
SYNTHETIC_CONDITION_ID = 99


def _nh_stress(
    J: float, M_11: float, M_12: float, M_22: float,
    K: float       = K_MOD_TRUE,
    gamma: float   = GAMMA0_TRUE,
    kappa: float   = KAPPA0_TRUE,
    lam: float     = LAMBDA0_TRUE,
) -> tuple[float, float, float]:
    """
    Evaluate the NH constitutive law analytically (no torch, no encoder).

    This is the same formula as NHConstitutiveModule.forward(), written in
    plain Python so we can generate labels without loading the model.

    Returns (σ_xx, σ_yy, σ_xy).
    """
    J = max(J, 1e-3)

    B_11 = 2.0 * J * M_11
    B_12 = 2.0 * J * M_12
    B_22 = 2.0 * J * M_22

    trB_half = (B_11 + B_22) * 0.5
    Bd_11 = B_11 - trB_half
    Bd_22 = B_22 - trB_half
    Bd_12 = B_12

    Md_11 = M_11 - 0.5
    Md_22 = M_22 - 0.5
    Md_12 = M_12

    p = 2.0 * K * (J - 1.0) + lam
    s = 2.0 * gamma / J

    sxx = p + s * Bd_11 + kappa * Md_11
    syy = p + s * Bd_22 + kappa * Md_22
    sxy =     s * Bd_12 + kappa * Md_12

    return float(sxx), float(syy), float(sxy)


def _make_row(
    J: float, M_11: float, M_12: float, M_22: float,
    mode_label: str,
    K: float       = K_MOD_TRUE,
    gamma: float   = GAMMA0_TRUE,
    kappa: float   = KAPPA0_TRUE,
    lam: float     = LAMBDA0_TRUE,
) -> dict:
    sxx, syy, sxy = _nh_stress(J, M_11, M_12, M_22, K, gamma, kappa, lam)
    return {
        'condition_id' : SYNTHETIC_CONDITION_ID,
        'lambda_cc'    : _LAMBDA_CC_REF,
        'prolif_rate'  : _PROLIF_REF,
        'timestep'     : 0,
        't_phys'       : _T_NORM_REF * 135.0,
        't_norm'       : _T_NORM_REF,
        'n_cells'      : 100,
        'mean_A'       : J * A0_NH,
        'mean_q'       : _MEAN_Q_REF,
        'M_11'         : M_11,
        'M_12'         : M_12,
        'M_22'         : M_22,
        'anisotropy'   : abs(M_11 - M_22),
        'J'            : J,
        'sigma_xx'     : sxx,
        'sigma_yy'     : syy,
        'sigma_xy'     : sxy,
        '_aug_mode'    : mode_label,   # extra column for diagnostics
    }


def make_augmentation_df(
    n_volumetric:  int   = 8,
    n_deviatoric:  int   = 8,
    n_shear:       int   = 6,
    n_mixed:       int   = 8,
    K:             float = K_MOD_TRUE,
    gamma:         float = GAMMA0_TRUE,
    kappa:         float = KAPPA0_TRUE,
    lam:           float = LAMBDA0_TRUE,
) -> pd.DataFrame:
    """
    Generate a synthetic augmentation DataFrame covering four orthogonal
    deformation modes.

    Parameters
    ----------
    n_volumetric : number of pure-isotropic samples  (pins K_mod)
    n_deviatoric : number of uniaxial-stretch samples  (pins γ₀, κ₀)
    n_shear      : number of pure-shear samples  (pins γ₀ off-diagonal)
    n_mixed      : number of mixed J × elongation samples  (cross-coupling)
    K / gamma / kappa / lam : constitutive parameters for label generation.
                              Defaults to derived Chaste ground-truth values.

    Returns
    -------
    pd.DataFrame with the same column schema as build_dataset().
    An extra '_aug_mode' column identifies which mode each row came from.
    """
    rows = []

    # ------------------------------------------------------------------
    # Mode A: pure volumetric  (M = ½I, J varies)
    # Isolates K_mod because σ = 2K(J-1)I + Λ₀I with no deviatoric terms.
    # The PINN must learn that the J-only signal implies a specific K.
    # ------------------------------------------------------------------
    J_vol = np.linspace(0.70, 1.35, n_volumetric)
    for J in J_vol:
        rows.append(_make_row(float(J), 0.5, 0.0, 0.5, 'volumetric',
                              K=K, gamma=gamma, kappa=kappa, lam=lam))

    # ------------------------------------------------------------------
    # Mode B: uniaxial deviatoric  (J=1, M_11 varies, M_12=0, M_22=1-M_11)
    # Isolates the γ₀ B_dev term and κ₀ M_dev term along the diagonal.
    # K term vanishes because J=1 → 2K(J-1)=0.
    # ------------------------------------------------------------------
    M11_dev = np.linspace(0.25, 0.75, n_deviatoric)
    for m11 in M11_dev:
        rows.append(_make_row(1.0, float(m11), 0.0, float(1.0 - m11), 'deviatoric',
                              K=K, gamma=gamma, kappa=kappa, lam=lam))

    # ------------------------------------------------------------------
    # Mode C: pure shear  (J=1, M_11=M_22=0.5, M_12 varies ≠ 0)
    # σ_xy = (2γ/J)·B_dev_12 + κ·M_12 = (2γ·J·M_12) + κ·M_12
    # With J=1 this becomes σ_xy = (2γ + κ)·M_12.
    # σ_xx = σ_yy = Λ₀  (all symmetric terms cancel).
    # Pure γ+κ signal in the xy component.
    # ------------------------------------------------------------------
    M12_shear = np.linspace(-0.30, 0.30, n_shear)
    for m12 in M12_shear:
        rows.append(_make_row(1.0, 0.5, float(m12), 0.5, 'shear',
                              K=K, gamma=gamma, kappa=kappa, lam=lam))

    # ------------------------------------------------------------------
    # Mode D: mixed J × elongation  (cross-coupling between K and γ)
    # Covers the interior of the (J, M_11) space that real data may miss.
    # Uses a small grid: J ∈ {0.85, 1.0, 1.15} × M_11 ∈ {0.35, 0.5, 0.65}
    # with M_12 ∈ {0.0, 0.12} for mild shear.
    # ------------------------------------------------------------------
    J_mix  = np.linspace(0.85, 1.15, max(int(round(n_mixed ** (1/3) + 0.5)), 2))
    M11_mx = np.linspace(0.35, 0.65, max(int(round(n_mixed ** (1/3) + 0.5)), 2))
    M12_mx = [0.0, 0.12]
    for J, m11, m12 in itertools.product(J_mix, M11_mx, M12_mx):
        rows.append(_make_row(float(J), float(m11), float(m12),
                              float(1.0 - m11), 'mixed',
                              K=K, gamma=gamma, kappa=kappa, lam=lam))

    df = pd.DataFrame(rows)
    return df


def augmentation_summary(df_aug: pd.DataFrame) -> None:
    """Print a brief summary of the augmentation DataFrame."""
    counts = df_aug['_aug_mode'].value_counts()
    print(f'[synthetic] Augmentation dataset: {len(df_aug)} rows')
    for mode, n in counts.items():
        print(f'  {mode:>12s}: {n} samples')
    print(f'  J range:   [{df_aug["J"].min():.3f}, {df_aug["J"].max():.3f}]')
    print(f'  M_11 range: [{df_aug["M_11"].min():.3f}, {df_aug["M_11"].max():.3f}]')
    print(f'  M_12 range: [{df_aug["M_12"].min():.3f}, {df_aug["M_12"].max():.3f}]')
    print(f'  σ_xx range: [{df_aug["sigma_xx"].min():.3f}, {df_aug["sigma_xx"].max():.3f}]')
    print(f'  σ_xy range: [{df_aug["sigma_xy"].min():.3f}, {df_aug["sigma_xy"].max():.3f}]')
