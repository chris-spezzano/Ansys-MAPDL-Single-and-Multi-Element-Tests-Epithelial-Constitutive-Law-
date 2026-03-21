"""
Sequential Bayesian Experiment Design for Vertex Model Parameter Identification
================================================================================

Teaching note — what problem are we solving here?
--------------------------------------------------
After PINN training we have point estimates for (K_mod, γ₀, κ₀, Λ₀), but we
don't know how *uncertain* those estimates are, or — more valuably — which new
Chaste simulation conditions would most efficiently reduce that uncertainty.

This script answers:
  1.  "How uncertain are my current parameter estimates?"  (posterior width)
  2.  "Which new simulation condition (λ_cc, prolif_rate) should I run next
       to maximally reduce parameter uncertainty?"  (Bayesian optimal design)

The approach: Laplace approximation + D-optimal criterion
---------------------------------------------------------
Step 1 — Laplace posterior  (fast, no MCMC needed)
    At the MAP estimate θ* (the PINN output), approximate the posterior as
    a Gaussian:
        p(θ|data) ≈ N(θ*, H⁻¹)
    where H = −∂²log p(θ|data)/∂θ² is the Hessian of the negative log-
    posterior, computed via torch autograd.  This is the standard Laplace
    approximation used in neural network uncertainty (NNs are big Laplace
    problems at their core).

    We apply it only to the 4 constitutive parameters (log_K, log_g, log_k,
    Lambda0), not the encoder weights (too many, too noisy).

Step 2 — Fisher information for candidate conditions
    For each candidate (λ_cc, prolif_rate), we generate a small synthetic
    stress observation using the constitutive law and compute the *expected*
    Fisher information that observation would add:
        I(condition) = E[ (∂log p(σ|θ) / ∂θ)² ]
                     = (∂σ/∂θ)ᵀ Σ_noise⁻¹ (∂σ/∂θ)
    where ∂σ/∂θ is the Jacobian of the constitutive law w.r.t. parameters.

Step 3 — D-optimal criterion
    Score each candidate by how much it would reduce the posterior covariance:
        score(cond) = log det( H + I(cond) ) − log det( H )
    Higher score → more information → higher priority condition to run.
    This is the D-optimal design criterion, which maximises the determinant
    of the Fisher information matrix (equivalently minimises the volume of
    the posterior ellipsoid).

Why this generalises
--------------------
The same framework applies to any parametric model with differentiable
outputs.  The only model-specific parts are:
  - The Jacobian ∂σ/∂θ  (here from NHConstitutiveModule)
  - The candidate space (here λ_cc × prolif_rate)
  - The noise model (here isotropic Gaussian on σ)

For more complex problems (spatial heterogeneity, multiple observables,
model-form uncertainty) you would:
  - Use MCMC or variational inference instead of Laplace for the posterior
  - Use a GP or neural network to model σ_noise(x)
  - Extend the candidate space to include timestep, cell count, etc.

Comparison to synthetic data augmentation
------------------------------------------
This script and synthetic_data.py attack the same identifiability problem
from different directions:

  synthetic_data.py       : adds analytically-derived points in the encoder
                            input space.  Cheap, offline, doesn't require
                            running new simulations.  Best for breaking
                            degeneracy within the current model structure.

  suggest_experiments.py  : tells you which *new Chaste simulations* to run
                            to maximally tighten the posterior.  This is the
                            right tool when you have the ability to generate
                            new data and want to use simulation budget wisely.

Usage
-----
    python -m extensions.pinn.suggest_experiments \\
        extensions/pinn/checkpoints/adam3000_lbfgs1000_h64_wt5.0_val5_freezeK/pinn_checkpoint.pt

    # Or import and call from Python:
    from extensions.pinn.suggest_experiments import run_experiment_design
    results = run_experiment_design('path/to/checkpoint.pt')
"""

from __future__ import annotations

import math
import argparse
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Posterior uncertainty via Laplace approximation
# ---------------------------------------------------------------------------

def _constitutive_params(model) -> list[torch.nn.Parameter]:
    """Return only the 4 constitutive parameters (not encoder weights)."""
    c = model.constitutive
    return [c.log_K, c.log_g, c.log_k, c.Lambda0]


def compute_laplace_posterior(
    model,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    noise_std: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the Laplace approximation to the posterior over the 4 constitutive
    parameters given the training data.

    Parameters
    ----------
    model     : trained EpithelialPINN
    X_tr      : (N, 8) normalised input features
    y_tr      : (N, 3) stress labels
    noise_std : assumed measurement noise (same for all stress components)

    Returns
    -------
    theta_map : (4,) MAP parameter vector  [log_K, log_g, log_k, Lambda0]
    cov       : (4, 4) posterior covariance matrix  H⁻¹
    """
    model.eval()
    params = _constitutive_params(model)

    X_t = torch.tensor(X_tr, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32)

    # Forward pass with grad tracking on constitutive params only
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    sigma_pred = model(X_t)   # (N, 3)
    N          = sigma_pred.shape[0]
    n_params   = len(params)

    # ------------------------------------------------------------------
    # Gauss-Newton Fisher information  F = J^T J / sigma^2
    # ------------------------------------------------------------------
    # Computing the full Jacobian row-by-row (one backward per output scalar).
    # This is always positive semi-definite — unlike the full Hessian which
    # can acquire negative eigenvalues from floating-point cancellation when
    # parameter sensitivities differ by orders of magnitude.
    #
    # The second-order term (residual × d²sigma/dtheta²) is dropped; this is
    # the standard Gauss-Newton / observed-Fisher approximation used in
    # nonlinear least-squares identification.
    F = np.zeros((n_params, n_params))
    for n in range(N):
        for c in range(3):
            last = (n == N - 1 and c == 2)
            grads = torch.autograd.grad(
                sigma_pred[n, c], params,
                retain_graph=not last,
                allow_unused=True,
            )
            g = np.array([
                float(gr.detach()) if gr is not None else 0.0
                for gr in grads
            ])
            F += np.outer(g, g) / (noise_std ** 2)

    # Weak Gaussian prior (σ_prior = 10 in log-space)
    prior_prec  = 1.0 / (10.0 ** 2)
    H_posterior = F + prior_prec * np.eye(n_params)

    # Stable inversion: eigendecomposition with small-eigenvalue clipping.
    # np.linalg.inv can produce negative diagonal entries for ill-conditioned
    # matrices; eigendecomposition guarantees a valid (PD) covariance.
    eigenvals, eigenvecs = np.linalg.eigh(H_posterior)
    eigenvals = np.maximum(eigenvals, 1e-8)          # clamp near-zero modes
    cov = eigenvecs @ np.diag(1.0 / eigenvals) @ eigenvecs.T

    theta_map = np.array([float(p.detach()) for p in params])

    # Restore grad state
    for p in model.parameters():
        p.requires_grad_(True)

    return theta_map, cov


def print_uncertainty_report(theta_map: np.ndarray, cov: np.ndarray) -> None:
    """Print the posterior mean ± 2σ for each constitutive parameter."""
    names      = ['log_K', 'log_g', 'log_k', 'Lambda0']
    phys_names = ['K_mod', 'gamma0', 'kappa0', 'Lambda0']

    print('\n' + '=' * 60)
    print('Posterior Uncertainty  (Laplace approximation)')
    print('=' * 60)
    print(f'{"Parameter":<12}  {"MAP (log)":<12}  {"MAP (phys)":<12}  {"2σ (log)":<12}')
    print('-' * 56)
    for i, (lname, pname) in enumerate(zip(names, phys_names)):
        log_val  = theta_map[i]
        phys_val = math.exp(log_val) if i < 3 else log_val
        two_sig  = 2.0 * math.sqrt(max(cov[i, i], 0.0))
        print(f'{pname:<12}  {log_val:>12.4f}  {phys_val:>12.4f}  ±{two_sig:.4f}')

    # Correlation matrix
    std  = np.sqrt(np.diag(cov))
    corr = cov / (std[:, None] * std[None, :] + 1e-12)
    print('\nParameter correlation matrix:')
    print(f'{"":>10}', '  '.join(f'{n:>8}' for n in names))
    for i, n in enumerate(names):
        vals = '  '.join(f'{corr[i,j]:>8.3f}' for j in range(len(names)))
        print(f'{n:>10}  {vals}')


# ---------------------------------------------------------------------------
# Fisher information for candidate conditions
# ---------------------------------------------------------------------------

def _candidate_J_M_from_condition(
    lambda_cc: float,
    prolif_rate: float,
    n_probes: int = 5,
) -> list[tuple[float, float, float, float]]:
    """
    Generate a small set of representative (J, M_11, M_12, M_22) probes for
    a candidate simulation condition.

    We can't run the simulation yet, so we approximate the likely deformation
    states using the empirical relationship seen in the training data:
      - Lower λ_cc (less adhesion) → cells more elongated → higher M anisotropy
      - Higher prolif_rate → more area fluctuation → wider J range
    These are heuristic but directionally correct.

    A more rigorous approach would fit a GP to (λ_cc, prolif_rate) → J_mean,
    M_anisotropy using existing training data.  This is left as future work.
    """
    # Heuristic M_11 range based on adhesion strength
    m11_center = 0.5 + 0.15 * (0.7 - lambda_cc)  # lower cc → more elongation
    m11_range  = 0.10 + 0.05 * abs(prolif_rate - 1.0)

    # Heuristic J range based on proliferation
    j_center = 1.0 + 0.05 * (prolif_rate - 1.0)
    j_range  = 0.10 + 0.05 * abs(prolif_rate - 1.0)

    probes = []
    for i in range(n_probes):
        frac  = i / max(n_probes - 1, 1)
        J     = j_center  + j_range  * (frac - 0.5)
        M_11  = m11_center + m11_range * (frac - 0.5)
        M_11  = float(np.clip(M_11, 0.25, 0.75))
        M_12  = 0.0
        M_22  = 1.0 - M_11
        probes.append((float(J), M_11, M_12, M_22))
    return probes


def compute_fisher_for_condition(
    model,
    lambda_cc:    float,
    prolif_rate:  float,
    noise_std:    float = 0.1,
    n_probes:     int   = 5,
    t_norm:       float = 0.5,
    mean_q:       float = 3.8,
) -> np.ndarray:
    """
    Estimate the Fisher information matrix I(λ_cc, prolif_rate) that a new
    simulation at this condition would contribute, averaged over likely
    deformation states.

    I = (1/noise²) * (∂σ/∂θ)ᵀ (∂σ/∂θ)   summed over probe deformation states.

    Returns (4, 4) Fisher information matrix.
    """
    # (no imports from dataset needed here — probes are built from heuristics)

    params = _constitutive_params(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    probes = _candidate_J_M_from_condition(lambda_cc, prolif_rate, n_probes)
    I_accum = np.zeros((4, 4))

    for (J, M_11, M_12, M_22) in probes:
        # Build a single-row input in the same 8-feature space
        x_raw = torch.tensor([[
            J, M_11, M_12, M_22,
            mean_q, t_norm, lambda_cc, prolif_rate,
        ]], dtype=torch.float32)

        sigma_pred = model(x_raw)   # (1, 3)

        for c in range(3):   # each stress component independently
            grads = torch.autograd.grad(
                sigma_pred[0, c], params,
                retain_graph=True, allow_unused=True,
            )
            g_vec = np.array([
                float(g.detach()) if g is not None else 0.0
                for g in grads
            ])
            I_accum += np.outer(g_vec, g_vec) / (noise_std ** 2)

    # Restore grad state
    for p in model.parameters():
        p.requires_grad_(True)

    return I_accum / n_probes


def d_optimal_score(
    H_current: np.ndarray,
    I_candidate: np.ndarray,
    ridge: float = 1e-6,
) -> float:
    """
    D-optimal information gain: log det(H + I) − log det(H).

    A larger score means the candidate condition would produce more
    information about the parameters relative to what we already have.

    ridge : small diagonal added before slogdet to avoid -inf from
            near-singular matrices (does not affect the ranking).
    """
    n  = H_current.shape[0]
    R  = ridge * np.eye(n)
    H_new = H_current + I_candidate + R
    H_old = H_current + R
    sign1, ld1 = np.linalg.slogdet(H_new)
    sign0, ld0 = np.linalg.slogdet(H_old)
    if sign1 <= 0 or sign0 <= 0:
        return -np.inf
    return float(ld1 - ld0)


# ---------------------------------------------------------------------------
# Main design loop
# ---------------------------------------------------------------------------

def run_experiment_design(
    checkpoint_path: str | Path,
    noise_std:       float = 0.1,
    n_top:           int   = 5,
) -> list[dict]:
    """
    Load a checkpoint, compute posterior uncertainty, score all candidate
    conditions, and print a ranked list of recommended next experiments.

    Parameters
    ----------
    checkpoint_path : path to pinn_checkpoint.pt
    noise_std       : assumed per-component stress noise (in normalised units)
    n_top           : how many top conditions to report

    Returns
    -------
    List of dicts (sorted by score descending):
        {'lambda_cc', 'prolif_rate', 'score', 'label'}
    """
    import torch

    print('\n=== Sequential Bayesian Experiment Design ===')
    print(f'Checkpoint: {checkpoint_path}')

    ckpt = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)

    from extensions.pinn.pinn_model import EpithelialPINN
    enc_w    = ckpt['model_state_dict']['encoder.net.0.weight']
    n_inputs = enc_w.shape[1]
    n_hidden = enc_w.shape[0]
    model = EpithelialPINN(n_inputs=n_inputs, n_hidden=n_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    X_tr = ckpt.get('X_tr')
    y_tr = ckpt.get('y_tr')
    if X_tr is None:
        print('[ERROR] Checkpoint does not contain X_tr — re-train first.')
        return []

    # ------------------------------------------------------------------
    # 1. Laplace posterior
    # ------------------------------------------------------------------
    print('\n[1/3] Computing Laplace posterior over constitutive params...')
    theta_map, cov = compute_laplace_posterior(model, X_tr, y_tr, noise_std)
    print_uncertainty_report(theta_map, cov)

    # Reconstruct H from cov via eigendecomposition (avoids ill-conditioning
    # that arises from direct inversion of a nearly-singular covariance).
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    eigenvals  = np.maximum(eigenvals, 1e-8)
    H_current  = eigenvecs @ np.diag(1.0 / eigenvals) @ eigenvecs.T

    # ------------------------------------------------------------------
    # 2. Candidate conditions to evaluate
    # ------------------------------------------------------------------
    # Grid over (λ_cc, prolif_rate) space — excludes conditions already run.
    # Extend this grid based on what new Chaste simulations are feasible.
    lambda_cc_candidates   = [0.0, 0.1, 0.4, 0.55, 0.85, 1.0, 1.3, 1.5, 1.7, 2.0]
    prolif_rate_candidates = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    # Mark already-simulated conditions (approx)
    existing = {
        (0.25, 1.0), (0.70, 1.0), (1.15, 1.0), (0.0, 1.0),  # adhesion sweep
        (0.70, 0.50), (0.70, 0.75), (0.70, 2.00), (0.70, 0.0),  # prolif sweep
        (0.70, 1.0),   # base
    }

    candidates = []
    for lcc in lambda_cc_candidates:
        for pr in prolif_rate_candidates:
            key = (round(lcc, 3), round(pr, 3))
            if key not in existing:
                candidates.append((lcc, pr))

    print(f'\n[2/3] Scoring {len(candidates)} candidate conditions...')

    results = []
    for lcc, pr in candidates:
        I_cand = compute_fisher_for_condition(model, lcc, pr, noise_std)
        score  = d_optimal_score(H_current, I_cand)
        results.append({
            'lambda_cc'  : lcc,
            'prolif_rate': pr,
            'score'      : score,
            'label'      : f'λ_cc={lcc:.2f}  prolif={pr:.2f}',
        })

    results.sort(key=lambda r: r['score'], reverse=True)

    # ------------------------------------------------------------------
    # 3. Report
    # ------------------------------------------------------------------
    print(f'\n[3/3] Top {n_top} recommended next simulations')
    print('=' * 60)
    print(f'{"Rank":<5}  {"λ_cc":>8}  {"prolif":>8}  {"D-score":>12}')
    print('-' * 44)
    for rank, r in enumerate(results[:n_top], 1):
        print(f'{rank:<5}  {r["lambda_cc"]:>8.3f}  {r["prolif_rate"]:>8.3f}  {r["score"]:>12.4f}')

    print('\n  Interpretation:')
    print('  Higher D-score = more information gain = run this condition first.')
    print('  Conditions with extreme λ_cc or prolif_rate score highest')
    print('  because they excite parts of the deformation space not yet seen.')

    # Save ranked list
    ckpt_dir = Path(checkpoint_path).parent
    out_path = ckpt_dir / 'suggested_experiments.txt'
    with open(out_path, 'w') as f:
        f.write('Sequential Bayesian Experiment Design — Recommended Conditions\n')
        f.write('=' * 60 + '\n\n')
        f.write('Posterior uncertainty (MAP ± 2σ):\n')
        names = ['K_mod', 'gamma0', 'kappa0', 'Lambda0']
        for i, name in enumerate(names):
            val = math.exp(theta_map[i]) if i < 3 else float(theta_map[i])
            sig = 2.0 * math.sqrt(max(cov[i, i], 0.0))
            f.write(f'  {name:<10} = {val:.5f}  ±2σ(log) = {sig:.4f}\n')
        f.write('\nRanked candidate conditions:\n')
        f.write(f'{"Rank":<5}  {"lambda_cc":>10}  {"prolif_rate":>12}  {"D-score":>12}\n')
        for rank, r in enumerate(results, 1):
            f.write(f'{rank:<5}  {r["lambda_cc"]:>10.3f}  {r["prolif_rate"]:>12.3f}'
                    f'  {r["score"]:>12.4f}\n')
    print(f'\n  Full ranking saved: {out_path}')

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Bayesian optimal experiment design for PINN parameter ID'
    )
    parser.add_argument('checkpoint', help='Path to pinn_checkpoint.pt')
    parser.add_argument('--noise-std', type=float, default=0.1,
                        help='Assumed per-component stress noise (default: 0.1)')
    parser.add_argument('--n-top',    type=int,   default=5,
                        help='Number of top conditions to print (default: 5)')
    args = parser.parse_args()

    run_experiment_design(args.checkpoint, args.noise_std, args.n_top)
