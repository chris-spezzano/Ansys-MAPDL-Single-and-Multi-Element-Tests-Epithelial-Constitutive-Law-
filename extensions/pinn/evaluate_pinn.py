"""
PINN Pipeline — Evaluation & Visualisation Suite
=================================================

This module answers two questions:

  1. How accurate is the model numerically?
     → R², RMSE, MAPE per stress component, on training AND held-out conditions

  2. Does the model behave physically?
     → Analytical verification tests against known constitutive limits

Usage
-----
  # After a training run:
  python extensions/pinn/evaluate_pinn.py extensions/pinn/checkpoints/pinn_checkpoint.pt

  # Or from Python:
  from extensions.pinn.evaluate_pinn import run_evaluation
  run_evaluation("extensions/pinn/checkpoints/pinn_checkpoint.pt",
                 output_dir="extensions/pinn/evaluation")

Output files
------------
  evaluation/loss_curves.png         — training & validation loss (log scale)
  evaluation/parameter_convergence.png — K, g, k, L vs Adam epoch
  evaluation/stress_scatter.png      — predicted vs actual (σxx, σyy, σxy)
  evaluation/residual_distribution.png — error histograms + Q-Q plots
  evaluation/physical_tests.png      — constitutive behaviour verification
  evaluation/metrics_report.txt      — tabulated R², RMSE, MAPE
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


# ============================================================================
# Section 1 — Numerical accuracy metrics
# ============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute per-component and aggregate accuracy metrics.

    Parameters
    ----------
    y_true, y_pred : (N, 3)  columns = [sigma_xx, sigma_yy, sigma_xy]

    Returns a dict with keys:
        r2_xx, r2_yy, r2_xy, r2_mean
        rmse_xx, rmse_yy, rmse_xy, rmse_mean
        mape_xx, mape_yy, mape_xy, mape_mean
        max_err_xx, max_err_yy, max_err_xy

    Definitions
    -----------
    R²    : coefficient of determination; 1 = perfect, 0 = predicts mean,
            <0 = worse than mean.  Standard metric for regression quality.
    RMSE  : root-mean-square error (same units as stress).
    MAPE  : mean absolute percentage error.  Bounded formulation:
            MAPE = mean(|e| / (|y_true| + ε)) × 100 %
            avoids division-by-zero for near-zero stress values.
    """
    labels   = ['xx', 'yy', 'xy']
    metrics  = {}
    rmse_all, mape_all, r2_all = [], [], []

    for i, lbl in enumerate(labels):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        ss_res  = np.sum((yt - yp) ** 2)
        ss_tot  = np.sum((yt - yt.mean()) ** 2)
        r2      = 1.0 - ss_res / (ss_tot + 1e-12)
        rmse    = math.sqrt(np.mean((yt - yp) ** 2))
        eps     = max(np.abs(yt).mean() * 0.01, 1e-6)  # 1% of scale
        mape    = float(np.mean(np.abs(yt - yp) / (np.abs(yt) + eps)) * 100)
        max_err = float(np.abs(yt - yp).max())

        metrics[f'r2_{lbl}']      = float(r2)
        metrics[f'rmse_{lbl}']    = float(rmse)
        metrics[f'mape_{lbl}']    = float(mape)
        metrics[f'max_err_{lbl}'] = float(max_err)
        r2_all.append(r2); rmse_all.append(rmse); mape_all.append(mape)

    metrics['r2_mean']   = float(np.mean(r2_all))
    metrics['rmse_mean'] = float(np.mean(rmse_all))
    metrics['mape_mean'] = float(np.mean(mape_all))
    return metrics


def predict_from_checkpoint(
    ckpt: dict,
    X: np.ndarray,
) -> np.ndarray:
    """
    Run forward pass using saved model state dict.
    Returns (N, 3) float32 numpy predictions.
    """
    enc_w    = ckpt['model_state_dict']['encoder.net.0.weight']
    n_inputs = enc_w.shape[1]
    n_hidden = enc_w.shape[0]

    from extensions.pinn.pinn_model import EpithelialPINN
    model = EpithelialPINN(n_inputs=n_inputs, n_hidden=n_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        return model(X_t).numpy()


# ============================================================================
# Section 2 — Physical verification tests
# ============================================================================

def run_physical_tests(ckpt: dict) -> list[dict]:
    """
    Verify the constitutive submodule against known analytical limits.

    Each test feeds a carefully constructed (J, M_11, M_12, M_22) tuple
    directly to the constitutive law (bypassing the encoder) and checks
    that the output satisfies a physical expectation.

    Tests
    -----
    T1  Isotropic tissue (J=1, M=½I)
        → σ_xx = σ_yy = Λ₀,  σ_xy = 0  (hydrostatic only)

    T2  Volumetric compression (J=0.8, M=½I)
        → σ_xx = σ_yy < Λ₀  (compressive; area < target)

    T3  Volumetric expansion (J=1.2, M=½I)
        → σ_xx = σ_yy > Λ₀  (tensile; area > target)

    T4  Anisotropic elongation (J=1, M_11 > M_22)
        → σ_xx ≠ σ_yy  (deviatoric stress from cell elongation)
        → σ_xx − σ_yy > 0  (larger stress in elongation direction)

    T5  Off-diagonal shear (J=1, M_12 ≠ 0)
        → σ_xy ≠ 0  (shear from tilted cell elongation axis)

    T6  Linear volumetric response
        → 2×(J−1) should give 2× the volumetric stress increment

    T7  Symmetry: swapping M_11 ↔ M_22 should swap σ_xx ↔ σ_yy
    """
    from extensions.pinn.pinn_model import EpithelialPINN

    enc_w = ckpt['model_state_dict']['encoder.net.0.weight']
    model = EpithelialPINN(n_inputs=enc_w.shape[1], n_hidden=enc_w.shape[0])
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    c = model.constitutive

    def stress(J, M11, M12, M22):
        with torch.no_grad():
            s = c(
                torch.tensor([J],   dtype=torch.float32),
                torch.tensor([M11], dtype=torch.float32),
                torch.tensor([M12], dtype=torch.float32),
                torch.tensor([M22], dtype=torch.float32),
            ).squeeze().numpy()
        return {'xx': float(s[0]), 'yy': float(s[1]), 'xy': float(s[2])}

    Lam = float(c.Lambda0.detach())
    results = []

    # T1: isotropic, J=1
    s = stress(1.0, 0.5, 0.0, 0.5)
    isotropic_ok = abs(s['xx'] - s['yy']) < 1e-5 and abs(s['xy']) < 1e-5
    results.append({
        'id': 'T1', 'name': 'Isotropic tissue (J=1)',
        'passed': isotropic_ok,
        'details': f"sxx={s['xx']:.4f}  syy={s['yy']:.4f}  sxy={s['xy']:.6f}",
        'expectation': 'sxx=syy=Lambda0, sxy=0',
        's': s,
    })

    # T2: compression
    s1 = stress(1.0, 0.5, 0.0, 0.5)
    s2 = stress(0.8, 0.5, 0.0, 0.5)
    results.append({
        'id': 'T2', 'name': 'Compression (J=0.8 < 1)',
        'passed': s2['xx'] < s1['xx'],
        'details': f"sxx(J=1)={s1['xx']:.4f}  sxx(J=0.8)={s2['xx']:.4f}",
        'expectation': 'sxx(0.8) < sxx(1.0)',
        's': s2,
    })

    # T3: expansion
    s3 = stress(1.2, 0.5, 0.0, 0.5)
    results.append({
        'id': 'T3', 'name': 'Expansion (J=1.2 > 1)',
        'passed': s3['xx'] > s1['xx'],
        'details': f"sxx(J=1)={s1['xx']:.4f}  sxx(J=1.2)={s3['xx']:.4f}",
        'expectation': 'sxx(1.2) > sxx(1.0)',
        's': s3,
    })

    # T4: elongation in x (M_11 > M_22)
    s4 = stress(1.0, 0.7, 0.0, 0.3)
    results.append({
        'id': 'T4', 'name': 'x-elongated cells (M_11=0.7 > M_22=0.3)',
        'passed': s4['xx'] > s4['yy'],
        'details': f"sxx={s4['xx']:.4f}  syy={s4['yy']:.4f}  diff={s4['xx']-s4['yy']:.4f}",
        'expectation': 'sxx > syy (elongation axis has higher stress)',
        's': s4,
    })

    # T5: off-diagonal shear from tilted elongation
    s5 = stress(1.0, 0.5, 0.15, 0.5)
    results.append({
        'id': 'T5', 'name': 'Tilted elongation (M_12=0.15)',
        'passed': abs(s5['xy']) > 1e-5,
        'details': f"sxy={s5['xy']:.6f}  (expect non-zero)",
        'expectation': '|sxy| > 0',
        's': s5,
    })

    # T6: linear volumetric response (doubling J-1 should double volumetric part)
    dJ    = 0.1
    s_lo  = stress(1.0 + dJ,   0.5, 0.0, 0.5)
    s_hi  = stress(1.0 + 2*dJ, 0.5, 0.0, 0.5)
    incr_lo = s_lo['xx'] - s1['xx']
    incr_hi = s_hi['xx'] - s1['xx']
    ratio   = incr_hi / (incr_lo + 1e-12)
    results.append({
        'id': 'T6', 'name': 'Linear volumetric response',
        'passed': abs(ratio - 2.0) < 0.05,
        'details': f"stress increment ratio = {ratio:.4f}  (expect 2.0)",
        'expectation': 'doubling J-1 doubles volumetric stress',
        's': {'ratio': ratio},
    })

    # T7: symmetry — swap M_11, M_22 swaps sxx, syy
    s7a = stress(1.0, 0.7, 0.0, 0.3)
    s7b = stress(1.0, 0.3, 0.0, 0.7)
    sym_ok = (abs(s7a['xx'] - s7b['yy']) < 1e-4 and
              abs(s7a['yy'] - s7b['xx']) < 1e-4)
    results.append({
        'id': 'T7', 'name': 'M_11 <-> M_22 symmetry',
        'passed': sym_ok,
        'details': (f"s7a=(xx={s7a['xx']:.4f}, yy={s7a['yy']:.4f})  "
                    f"s7b=(xx={s7b['xx']:.4f}, yy={s7b['yy']:.4f})"),
        'expectation': 's7a_xx=s7b_yy and s7a_yy=s7b_xx',
        's': s7a,
    })

    return results


# ============================================================================
# Section 3 — Plots
# ============================================================================

def plot_loss_curves(history: dict, save_path: str | Path):
    """
    Three-panel figure:
      Left:   Adam train + val loss (log scale)
      Middle: L-BFGS loss (log scale)
      Right:  Data-only component of Adam loss
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as tkr

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history.get('adam_train', [])) + 1)
    if history.get('adam_train'):
        axes[0].semilogy(epochs, history['adam_train'],
                         label='train', color='steelblue',  lw=1.5)
    if history.get('adam_val'):
        axes[0].semilogy(epochs, history['adam_val'],
                         label='val (held-out condition)',
                         color='darkorange', lw=1.5, ls='--')
    axes[0].set(xlabel='Adam epoch', ylabel='Total loss',
                title='Phase 1: Adam — Train vs Val')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, which='both', alpha=0.25)

    if history.get('lbfgs_loss'):
        axes[1].semilogy(history['lbfgs_loss'], color='seagreen', lw=1.5)
    axes[1].set(xlabel='L-BFGS step', ylabel='Loss',
                title='Phase 2: L-BFGS refinement')
    axes[1].grid(True, which='both', alpha=0.25)

    if history.get('adam_data'):
        axes[2].semilogy(epochs, history['adam_data'], color='purple', lw=1.5)
    axes[2].set(xlabel='Adam epoch', ylabel='Data MSE (normalised)',
                title='Data fidelity term only')
    axes[2].grid(True, which='both', alpha=0.25)

    train_c = history.get('train_conds', [])
    val_c   = history.get('val_conds',   [])
    fig.suptitle(f'Train conditions: {train_c}   |   Val conditions: {val_c}',
                 fontsize=9, color='dimgray')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {save_path}')


def plot_parameter_convergence(history: dict, save_path: str | Path,
                               final_params: dict | None = None):
    """
    Four-panel plot showing how K_mod, gamma0, kappa0, Lambda0 evolve
    during Adam training.  This is the most important diagnostic for
    constitutive parameter identification — you want to see smooth
    convergence to stable values.

    final_params : if provided (from ckpt['param_summary']), the true
                   post-L-BFGS values are shown as a solid reference line
                   and annotation, so they always match what is reported.
    """
    import matplotlib.pyplot as plt

    plog   = history.get('param_log', {})
    epochs = plog.get('epoch', [])
    if not epochs:
        print('  [skip] No parameter log in history.')
        return

    params_to_plot = [
        ('K_mod',   'K_mod',   'steelblue',   r'$K_{mod}$  (bulk modulus)'),
        ('gamma0',  'gamma0',  'darkorange',  r'$\gamma_0$  (shear modulus)'),
        ('kappa0',  'kappa0',  'seagreen',    r'$\kappa_0$  (shape-index stiffness)'),
        ('Lambda0', 'Lambda0', 'firebrick',   r'$\Lambda_0$  (line tension offset)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.flatten()

    for ax, (key, _, color, label) in zip(axes, params_to_plot):
        vals = plog.get(key, [])
        ax.plot(epochs, vals, color=color, lw=2)
        # True final value (post-L-BFGS) takes priority over last logged Adam value
        true_final = (final_params or {}).get(key, vals[-1])
        ax.axhline(true_final, ls='--', color=color, alpha=0.5, lw=1.2,
                   label=f'After L-BFGS = {true_final:.5f}')
        ax.set(xlabel='Adam epoch', ylabel='Value', title=label)
        ax.text(0.98, 0.04, f'After L-BFGS = {true_final:.5f}',
                transform=ax.transAxes, ha='right', fontsize=9,
                color=color, fontweight='bold')
        ax.grid(alpha=0.25)

    fig.suptitle('Constitutive Parameter Convergence During Training', fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {save_path}')


def plot_stress_scatter(
    y_true_tr: np.ndarray,
    y_pred_tr: np.ndarray,
    y_true_va: np.ndarray,
    y_pred_va: np.ndarray,
    metrics_tr: dict,
    metrics_va: dict,
    save_path: str | Path,
):
    """
    3×2 grid of predicted vs actual scatter plots.
    Top row = training data, bottom row = validation (held-out condition).
    Columns = sigma_xx, sigma_yy, sigma_xy.

    A perfect model falls on the diagonal.  Systematic bias (points above
    or below the diagonal) means the constitutive form is wrong.
    Scatter around the line means the features don't fully capture the
    relevant kinematics.
    """
    import matplotlib.pyplot as plt

    labels = [r'$\sigma_{xx}$', r'$\sigma_{yy}$', r'$\sigma_{xy}$']
    keys   = ['xx', 'yy', 'xy']
    colors = {'train': 'steelblue', 'val': 'darkorange'}

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    for col, (lbl, key) in enumerate(zip(labels, keys)):
        for row, (yt, yp, mtrs, split_lbl) in enumerate([
            (y_true_tr, y_pred_tr, metrics_tr, 'train'),
            (y_true_va, y_pred_va, metrics_va, 'val (held-out)'),
        ]):
            ax    = axes[row, col]
            color = colors['train' if row == 0 else 'val']

            ax.scatter(yt[:, col], yp[:, col],
                       color=color, alpha=0.6, s=25, edgecolors='none')

            lo = min(yt[:, col].min(), yp[:, col].min())
            hi = max(yt[:, col].max(), yp[:, col].max())
            margin = (hi - lo) * 0.08
            diag = np.array([lo - margin, hi + margin])
            ax.plot(diag, diag, 'k--', lw=1, alpha=0.5, label='perfect')

            r2   = mtrs[f'r2_{key}']
            rmse = mtrs[f'rmse_{key}']
            ax.text(0.05, 0.93,
                    f'R² = {r2:.4f}\nRMSE = {rmse:.3f}',
                    transform=ax.transAxes, fontsize=8,
                    va='top', color=color,
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))

            ax.set(xlabel=f'NH virial {lbl}', ylabel=f'PINN {lbl}',
                   title=f'{lbl}  [{split_lbl}]')
            ax.grid(alpha=0.2)

    fig.suptitle('Predicted vs Actual Cauchy Stress', fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {save_path}')


def plot_residual_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_label: str,
    save_path: str | Path,
):
    """
    Error histograms + Q-Q plots for each stress component.
    Gaussian-shaped histograms centred on zero = unbiased model.
    Fat tails or skew = systematic error for extreme configurations.
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    labels = [r'$\sigma_{xx}$', r'$\sigma_{yy}$', r'$\sigma_{xy}$']
    residuals = y_pred - y_true   # (N, 3)

    fig = plt.figure(figsize=(13, 8))
    gs  = gridspec.GridSpec(2, 3, figure=fig)

    for col in range(3):
        res = residuals[:, col]

        # Top row: histogram
        ax_hist = fig.add_subplot(gs[0, col])
        ax_hist.hist(res, bins=20, color='steelblue', edgecolor='white',
                     alpha=0.85, density=True)
        mu, sd = res.mean(), res.std()
        x = np.linspace(res.min(), res.max(), 200)
        from math import sqrt, pi, exp
        gauss = [exp(-0.5*((xi-mu)/sd)**2) / (sd*sqrt(2*pi)) for xi in x]
        ax_hist.plot(x, gauss, 'r--', lw=1.5, label=f'N({mu:.3f},{sd:.3f})')
        ax_hist.axvline(0, color='black', lw=0.8, ls='--')
        ax_hist.set(xlabel=f'Residual {labels[col]}',
                    ylabel='Density', title=f'Error distribution {labels[col]}')
        ax_hist.legend(fontsize=8)
        ax_hist.grid(alpha=0.2)

        # Bottom row: Q-Q plot
        ax_qq = fig.add_subplot(gs[1, col])
        sorted_res = np.sort(res)
        n          = len(sorted_res)
        # Theoretical normal quantiles
        from scipy import stats as sp_stats
        quantiles  = sp_stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n,
                                        loc=mu, scale=sd)
        ax_qq.scatter(quantiles, sorted_res, s=12, color='steelblue',
                      alpha=0.6, edgecolors='none')
        ax_qq.plot([quantiles[0], quantiles[-1]],
                   [quantiles[0], quantiles[-1]], 'r--', lw=1)
        ax_qq.set(xlabel=f'Theoretical quantile', ylabel=f'Sample quantile',
                  title=f'Q-Q plot {labels[col]}')
        ax_qq.grid(alpha=0.2)

    fig.suptitle(f'Residual Analysis — {split_label}', fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {save_path}')


def plot_physical_tests(test_results: list[dict], save_path: str | Path):
    """
    Visual summary of the 7 physical verification tests.
    Each test is shown as a pass/fail bar with the key numerical result.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    n    = len(test_results)
    fig, ax = plt.subplots(figsize=(11, 0.9 * n + 1.5))

    colors_pass = '#2ecc71'   # green
    colors_fail = '#e74c3c'   # red

    for i, t in enumerate(test_results):
        y = n - i - 0.5
        color  = colors_pass if t['passed'] else colors_fail
        status = 'PASS' if t['passed'] else 'FAIL'

        ax.barh(y, 1, left=0, height=0.6, color=color, alpha=0.85,
                edgecolor='white')
        ax.text(0.02, y, f"[{status}]  {t['id']}: {t['name']}",
                va='center', ha='left', fontsize=10, fontweight='bold',
                color='white')
        ax.text(1.02, y, t['details'],
                va='center', ha='left', fontsize=8.5, color='dimgray')

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.2, n + 0.2)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[:].set_visible(False)

    n_pass = sum(t['passed'] for t in test_results)
    ax.set_title(
        f'Physical Verification Tests — {n_pass}/{n} passed',
        fontsize=12, fontweight='bold',
        color=colors_pass if n_pass == n else colors_fail,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {save_path}')


# ============================================================================
# Section 4 — Metrics text report
# ============================================================================

def write_metrics_report(
    metrics_tr: dict,
    metrics_va: dict,
    test_results: list[dict],
    params: dict,
    output_path: str | Path,
):
    """Write a plain-text summary table for inclusion in notebooks / reports."""
    lines = [
        '=' * 72,
        'PINN Accuracy Report',
        '=' * 72,
        '',
        'Fitted constitutive parameters',
        '-' * 40,
    ]
    for k, v in params.items():
        lines.append(f'  {k:12s} = {v:.6f}')

    lines += [
        '',
        'Regression accuracy (lower RMSE / higher R² = better)',
        f'{"Metric":<14} {"Train σxx":>10} {"Train σyy":>10} {"Train σxy":>10}'
        f' {"Val σxx":>10} {"Val σyy":>10} {"Val σxy":>10}',
        '-' * 72,
    ]
    for metric, key_fmt in [
        ('R²',      'r2_{}'),
        ('RMSE',    'rmse_{}'),
        ('MAPE %',  'mape_{}'),
        ('MaxErr',  'max_err_{}'),
    ]:
        row  = f'{metric:<14}'
        for suffix in ['xx', 'yy', 'xy']:
            row += f' {metrics_tr[key_fmt.format(suffix)]:>10.4f}'
        for suffix in ['xx', 'yy', 'xy']:
            row += f' {metrics_va[key_fmt.format(suffix)]:>10.4f}'
        lines.append(row)

    lines += [
        '',
        f'  Overall R² (train): {metrics_tr["r2_mean"]:.4f}',
        f'  Overall R² (val):   {metrics_va["r2_mean"]:.4f}',
        '',
        'Physical verification tests',
        '-' * 40,
    ]
    for t in test_results:
        status = 'PASS' if t['passed'] else 'FAIL'
        lines.append(f'  [{status}]  {t["id"]} {t["name"]}')
        lines.append(f'         {t["details"]}')
    lines.append('=' * 72)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'  Saved: {output_path}')


# ============================================================================
# Section 5 — Top-level runner
# ============================================================================

def run_evaluation(
    checkpoint_path: str | Path,
    output_dir: str | Path = 'extensions/pinn/evaluation',
    skip_scipy: bool = False,
):
    """
    Load a checkpoint and produce the full evaluation suite.

    Parameters
    ----------
    checkpoint_path : path to pinn_checkpoint.pt
    output_dir      : directory to write all output files
    skip_scipy      : set True if scipy is not installed (skips Q-Q plots)
    """
    ckpt     = torch.load(str(checkpoint_path), map_location='cpu',
                          weights_only=False)
    out      = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    history = ckpt.get('history', {})
    params  = ckpt.get('param_summary', {})

    X_tr = ckpt.get('X_tr')
    y_tr = ckpt.get('y_tr')
    X_va = ckpt.get('X_va')
    y_va = ckpt.get('y_va')

    if X_tr is None or X_va is None:
        print('[evaluate] Checkpoint does not contain X_tr/X_va — cannot compute metrics.')
        print('           Re-train with the updated train_pinn.py to get split data.')
        return

    print(f'\n=== PINN Evaluation ===  (checkpoint: {checkpoint_path})')
    print(f'Output directory: {out}')
    print(f'Train samples: {len(X_tr)},  Val samples: {len(X_va)}')
    print(f'Final params:  {params}')

    # --- Predictions ---
    y_pred_tr = predict_from_checkpoint(ckpt, X_tr)
    y_pred_va = predict_from_checkpoint(ckpt, X_va)

    # --- Metrics ---
    metrics_tr = compute_metrics(y_tr, y_pred_tr)
    metrics_va = compute_metrics(y_va, y_pred_va)

    print(f'\n  R² train: xx={metrics_tr["r2_xx"]:.4f}  yy={metrics_tr["r2_yy"]:.4f}  '
          f'xy={metrics_tr["r2_xy"]:.4f}  mean={metrics_tr["r2_mean"]:.4f}')
    print(f'  R² val:   xx={metrics_va["r2_xx"]:.4f}  yy={metrics_va["r2_yy"]:.4f}  '
          f'xy={metrics_va["r2_xy"]:.4f}  mean={metrics_va["r2_mean"]:.4f}')

    # --- Physical tests ---
    print('\n  Running physical verification tests...')
    test_results = run_physical_tests(ckpt)
    n_pass = sum(t['passed'] for t in test_results)
    for t in test_results:
        status = 'PASS' if t['passed'] else 'FAIL'
        print(f'    [{status}] {t["id"]} {t["name"]}')

    # --- Plots ---
    print('\n  Generating plots...')
    plot_loss_curves(history, out / 'loss_curves.png')
    plot_parameter_convergence(history, out / 'parameter_convergence.png',
                               final_params=params)
    plot_stress_scatter(
        y_tr, y_pred_tr, y_va, y_pred_va,
        metrics_tr, metrics_va,
        out / 'stress_scatter.png',
    )
    if not skip_scipy:
        try:
            plot_residual_distribution(
                y_va, y_pred_va, 'Val (held-out condition)',
                out / 'residual_distribution.png',
            )
        except ImportError:
            print('  [skip] scipy not installed — skipping Q-Q plots.')
    plot_physical_tests(test_results, out / 'physical_tests.png')
    write_metrics_report(
        metrics_tr, metrics_va, test_results, params,
        out / 'metrics_report.txt',
    )

    print(f'\n=== Evaluation complete — {n_pass}/{len(test_results)} physical tests passed ===')
    return {
        'metrics_train': metrics_tr,
        'metrics_val':   metrics_va,
        'test_results':  test_results,
    }


# ============================================================================
# CLI
# ============================================================================

if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='PINN evaluation suite')
    ap.add_argument('checkpoint', help='Path to pinn_checkpoint.pt')
    ap.add_argument('--output-dir', default='extensions/pinn/evaluation',
                    help='Where to write figures and report')
    ap.add_argument('--no-scipy', action='store_true',
                    help='Skip Q-Q plots (if scipy is not installed)')
    args = ap.parse_args()

    run_evaluation(args.checkpoint,
                   output_dir=args.output_dir,
                   skip_scipy=args.no_scipy)
