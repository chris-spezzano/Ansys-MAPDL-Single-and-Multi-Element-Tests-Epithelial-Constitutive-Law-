"""G-tensor meta-surrogate: generalise Rodriguez growth parameters across
the (lambda_cc, prolif_rate) condition space.

Physics rationale
-----------------
In the Chaste vertex model each cell maintains its *target* area A₀.
Proliferation adds new cells; each daughter re-grows toward A₀.  Therefore
the tissue-level growth Jacobian is

    J_G(t) = N(t) / N₀                    (total area ∝ cell count)

and the isotropic Rodriguez stretch is

    g(t) = √ J_G(t) = √(N_ratio)

This is the physically correct definition — mean_A(t)/A₀ stays near 1 as
cells divide, and is therefore NOT a useful growth measure.

Surrogate design
----------------
Features: (lambda_cc, prolif_rate)  — 2D condition space
Targets: (g_max, tau_eff) — derived from the N_ratio timeseries

    g_max   = √(N_ratio.max())           observed maximum growth stretch
    tau_eff = time at which g reaches 1 + 0.632 * (g_max − 1)

Prediction model (unified exponential form):
    g(t; G_inf, tau_G) = 1 + (G_inf − 1) · (1 − exp(−t / tau_G))

These two parameters map directly to prop(8) = G_inf and prop(9) = tau_G
in usermat_growth.F.

Method: Radial Basis Function (RBF) interpolation with thin-plate-spline
kernel on each target independently.  LOO cross-validation is included to
quantify interpolation quality.

Usage
-----
    # Fit and save surrogate:
    python -m extensions.growth.g_meta_surrogate --mode fit

    # Diagnostic plots + LOO report:
    python -m extensions.growth.g_meta_surrogate --mode plot

    # Query for a new condition (λ_cc=0.5, prolif=1.5):
    python -m extensions.growth.g_meta_surrogate --mode query \\
        --lambda-cc 0.5 --prolif-rate 1.5

Outputs
-------
    extensions/growth/g_meta_params.csv    — per-condition g_max / tau_eff table
                                             (also the RBF training data; re-fits on load)
    docs/figures/g_meta_surrogate.png      — diagnostic figure
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT         = Path(__file__).resolve().parent.parent.parent
GROWTH_DIR   = ROOT / "extensions" / "growth"
FIGURES_DIR  = ROOT / "docs" / "figures"
TIMESERIES_CSV = GROWTH_DIR / "g_tensor_timeseries.csv"
META_PARAMS_CSV = GROWTH_DIR / "g_meta_params.csv"

# ── Physics constants ─────────────────────────────────────────────────────────

_LARGE_TAU  = 1e6   # tau_eff for no-growth conditions (g_max ≈ 1)
_MIN_GROWTH = 1.005  # g_max must exceed this to define tau_eff meaningfully


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — derive per-condition (g_max, tau_eff) from raw timeseries
# ══════════════════════════════════════════════════════════════════════════════

def compute_meta_targets(
    timeseries_path: Path = TIMESERIES_CSV,
) -> pd.DataFrame:
    """Compute (g_max, tau_eff) per condition from the N_ratio timeseries.

    Returns
    -------
    pd.DataFrame with columns:
        condition_id, lambda_cc, prolif_rate, g_max, tau_eff
    """
    if not timeseries_path.exists():
        raise FileNotFoundError(
            f"Timeseries not found: {timeseries_path}\n"
            "Run: python -m extensions.growth.extract_g_tensor"
        )

    df = pd.read_csv(timeseries_path)

    rows: list[dict] = []
    for cid, grp in df.groupby("condition_id"):
        grp = grp.sort_values("t_phys").reset_index(drop=True)

        lam    = float(grp["lambda_cc"].iloc[0])
        pr     = float(grp["prolif_rate"].iloc[0])
        t_arr  = grp["t_phys"].values.astype(float)
        n_arr  = grp["N_ratio"].values.astype(float)

        # g(t) = √(N(t)/N₀)  — tissue-level growth stretch
        g_arr  = np.sqrt(np.maximum(n_arr, 0.0))

        g_max = float(g_arr.max())

        if g_max > _MIN_GROWTH:
            # t at which g = 1 + 0.632*(g_max - 1)  (63.2% of total excursion)
            target = 1.0 + 0.632 * (g_max - 1.0)
            # Monotone interpolation: if g is noisy find the first crossing
            # Use the last time g_arr is below / at target via linear interp on
            # the overall increasing trend (rolling max for robustness).
            g_mono = np.maximum.accumulate(g_arr)   # monotone envelope
            tau_eff = float(np.interp(target, g_mono, t_arr))
        else:
            tau_eff = _LARGE_TAU   # no meaningful growth

        rows.append({
            "condition_id": int(cid),
            "lambda_cc":    lam,
            "prolif_rate":  pr,
            "g_max":        g_max,
            "tau_eff":      tau_eff,
        })

    meta = pd.DataFrame(rows).sort_values("condition_id").reset_index(drop=True)
    meta.to_csv(META_PARAMS_CSV, index=False)
    print(f"[g_meta_surrogate] Meta-params written → {META_PARAMS_CSV}")
    print(meta.to_string(index=False, float_format="{:.4f}".format))
    return meta


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 — fit RBF surrogate
# ══════════════════════════════════════════════════════════════════════════════

class GMetaSurrogate:
    """RBF interpolant for (lambda_cc, prolif_rate) → (G_inf, tau_G).

    Attributes
    ----------
    meta : pd.DataFrame
        Training data: condition_id, lambda_cc, prolif_rate, g_max, tau_eff
    _rbf_gmax  : RBFInterpolator  — g_max surface
    _rbf_tau   : RBFInterpolator  — tau_eff surface (log-space)
    _lam_range : (min, max)       — feature range for clipping warnings
    _pr_range  : (min, max)
    """

    def __init__(self, meta: pd.DataFrame | None = None) -> None:
        if meta is None:
            if META_PARAMS_CSV.exists():
                meta = pd.read_csv(META_PARAMS_CSV)
            else:
                meta = compute_meta_targets()
        self.meta = meta.copy()
        self._fit()

    def _fit(self) -> None:
        # Deduplicate by feature location (e.g. cond 1 and cond 8 are both
        # lambda_cc=0.7, prolif_rate=1.0; duplicate points make RBF singular).
        dedup = (
            self.meta
            .groupby(["lambda_cc", "prolif_rate"], as_index=False)
            .agg({"g_max": "mean", "tau_eff": "mean", "condition_id": "first"})
        )
        X = dedup[["lambda_cc", "prolif_rate"]].values.astype(float)
        y_gmax = dedup["g_max"].values.astype(float)
        # Fit tau in log-space (spans orders of magnitude across conditions)
        y_tau  = np.log(dedup["tau_eff"].values.astype(float))

        # Normalise features to [0, 1] so neither axis dominates the RBF kernel
        self._lam_min, self._lam_max = X[:, 0].min(), X[:, 0].max()
        self._pr_min,  self._pr_max  = X[:, 1].min(), X[:, 1].max()
        Xn = self._normalise(X)

        # thin_plate_spline with small smoothing for numerical stability.
        # smoothing=1e-9 is exact to machine precision for well-conditioned
        # systems, but prevents singular-matrix errors from near-duplicate rows.
        _sm = 1e-9 * len(Xn)
        self._rbf_gmax = RBFInterpolator(Xn, y_gmax, kernel='thin_plate_spline',
                                         smoothing=_sm)
        self._rbf_tau  = RBFInterpolator(Xn, y_tau,  kernel='thin_plate_spline',
                                         smoothing=_sm)

    def _normalise(self, X: np.ndarray) -> np.ndarray:
        """Scale (lambda_cc, prolif_rate) to [0, 1]."""
        Xn = X.copy().astype(float)
        lam_span = max(self._lam_max - self._lam_min, 1e-8)
        pr_span  = max(self._pr_max  - self._pr_min,  1e-8)
        Xn[:, 0] = (X[:, 0] - self._lam_min) / lam_span
        Xn[:, 1] = (X[:, 1] - self._pr_min)  / pr_span
        return Xn

    # ── Public query API ───────────────────────────────────────────────────────

    def query_params(
        self,
        lambda_cc:   float | np.ndarray,
        prolif_rate: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (G_inf, tau_G) for one or more conditions.

        Parameters
        ----------
        lambda_cc, prolif_rate : scalar or array-like

        Returns
        -------
        G_inf   : predicted asymptotic growth stretch  (G_inf ≥ 1)
        tau_G   : predicted growth timescale           (> 0)

        These map directly to prop(8) and prop(9) in usermat_growth.F.
        """
        lam = np.atleast_1d(np.asarray(lambda_cc,   dtype=float))
        pr  = np.atleast_1d(np.asarray(prolif_rate, dtype=float))

        # Warn if outside training range (extrapolation)
        if np.any(lam < self._lam_min) or np.any(lam > self._lam_max):
            print(f"[g_meta_surrogate] WARNING: lambda_cc={lam} outside training "
                  f"range [{self._lam_min:.3f}, {self._lam_max:.3f}]")
        if np.any(pr < self._pr_min) or np.any(pr > self._pr_max):
            print(f"[g_meta_surrogate] WARNING: prolif_rate={pr} outside training "
                  f"range [{self._pr_min:.3f}, {self._pr_max:.3f}]")

        X  = np.column_stack([lam, pr])
        Xn = self._normalise(X)

        G_inf = np.maximum(self._rbf_gmax(Xn).ravel(), 1.0)   # clamp ≥ 1
        tau_G = np.maximum(np.exp(self._rbf_tau(Xn).ravel()), 1.0)

        return G_inf, tau_G

    def query(
        self,
        lambda_cc:   float,
        prolif_rate: float,
        t:           float | np.ndarray,
    ) -> np.ndarray:
        """Evaluate g(t) for a new condition.

        g(t) = 1 + (G_inf − 1) · (1 − exp(−t / tau_G))
        """
        G_inf, tau_G = self.query_params(lambda_cc, prolif_rate)
        t_arr = np.asarray(t, dtype=float)
        return 1.0 + (G_inf[0] - 1.0) * (1.0 - np.exp(-t_arr / tau_G[0]))

    # ── Leave-one-out cross-validation ────────────────────────────────────────

    def loo_errors(self) -> pd.DataFrame:
        """Leave-one-out cross-validation.

        For each of the N training points, refit the RBF on the remaining N-1,
        predict at the held-out point, and report relative error.

        Returns
        -------
        pd.DataFrame with columns: condition_id, lambda_cc, prolif_rate,
            g_max_true, g_max_pred, g_max_relerr,
            tau_eff_true, tau_eff_pred, tau_eff_relerr
        """
        n   = len(self.meta)
        rows: list[dict] = []

        for i in range(n):
            mask  = np.ones(n, dtype=bool)
            mask[i] = False
            train = self.meta[mask].reset_index(drop=True)
            test  = self.meta.iloc[i]

            loo = GMetaSurrogate(meta=train)
            G_inf_pred, tau_pred = loo.query_params(
                test["lambda_cc"], test["prolif_rate"]
            )

            g_true   = test["g_max"]
            tau_true = test["tau_eff"]

            rows.append({
                "condition_id"   : int(test["condition_id"]),
                "lambda_cc"      : test["lambda_cc"],
                "prolif_rate"    : test["prolif_rate"],
                "g_max_true"     : g_true,
                "g_max_pred"     : float(G_inf_pred[0]),
                "g_max_relerr"   : abs(G_inf_pred[0] - g_true) / max(g_true, 1e-6),
                "tau_eff_true"   : tau_true,
                "tau_eff_pred"   : float(tau_pred[0]),
                "tau_eff_relerr" : abs(tau_pred[0] - tau_true) / max(tau_true, 1e-6),
            })

        df = pd.DataFrame(rows)
        print("\n[g_meta_surrogate] LOO cross-validation:")
        print(df[["condition_id", "lambda_cc", "prolif_rate",
                  "g_max_true", "g_max_pred", "g_max_relerr",
                  "tau_eff_true", "tau_eff_pred", "tau_eff_relerr"]
              ].to_string(index=False, float_format="{:.4f}".format))
        rmse_g   = float(np.sqrt(np.mean(df["g_max_relerr"]**2)))
        rmse_tau = float(np.sqrt(np.mean(df["tau_eff_relerr"]**2)))
        print(f"\n  LOO RMSE  g_max: {rmse_g:.4f}   tau_eff: {rmse_tau:.4f}")
        return df

    def save(self, path: Path = META_PARAMS_CSV) -> None:
        """Persist the surrogate training data as CSV (RBF is re-fitted on load).

        Using CSV instead of pickle avoids __module__ mismatch errors when the
        module is imported rather than run as __main__.
        """
        self.meta.to_csv(path, index=False)
        print(f"[g_meta_surrogate] Meta-params saved \u2192 {path}")

    @classmethod
    def load(cls, path: Path = META_PARAMS_CSV) -> "GMetaSurrogate":
        """Load from CSV and refit the RBF surrogate (fast: 8 rows)."""
        if not path.exists():
            raise FileNotFoundError(
                f"Surrogate data not found: {path}\n"
                "Run: python -m extensions.growth.g_meta_surrogate --mode fit"
            )
        meta = pd.read_csv(path)
        obj  = cls(meta=meta)
        print(f"[g_meta_surrogate] Surrogate loaded + refitted \u2190 {path}")
        return obj


# ══════════════════════════════════════════════════════════════════════════════
# Diagnostic figure
# ══════════════════════════════════════════════════════════════════════════════

_DARK_BG  = '#1a1a2e'
_PANEL_BG = '#16213e'
_GRID_C   = '#334455'
_TEXT_C   = '#ccddee'


def plot_diagnostics(
    surrogate: GMetaSurrogate,
    out_path: Path = FIGURES_DIR / "g_meta_surrogate.png",
) -> Path:
    """Four-panel diagnostic figure.

    Panel A — g_max surface over (lambda_cc, prolif_rate) with training dots
    Panel B — tau_eff surface (log10 scale) with training dots
    Panel C — LOO parity plot: g_max predicted vs true
    Panel D — LOO parity plot: tau_eff predicted vs true (log10 axes)
    """
    loo = surrogate.loo_errors()

    # Grid for surface plots
    lam_g  = np.linspace(surrogate._lam_min, surrogate._lam_max, 60)
    pr_g   = np.linspace(surrogate._pr_min,  surrogate._pr_max,  60)
    LAM, PR = np.meshgrid(lam_g, pr_g)
    pts    = np.column_stack([LAM.ravel(), PR.ravel()])

    G_inf_surf, tau_surf = surrogate.query_params(pts[:, 0], pts[:, 1])
    G_inf_surf = G_inf_surf.reshape(LAM.shape)
    tau_surf   = np.log10(tau_surf.reshape(LAM.shape))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.patch.set_facecolor(_DARK_BG)

    meta = surrogate.meta

    # ── Panel A: g_max surface ────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.set_facecolor(_PANEL_BG)
    cf = ax.contourf(LAM, PR, G_inf_surf, levels=20, cmap='plasma')
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('g_max = G_inf', color=_TEXT_C, fontsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)
    # Training points
    ax.scatter(meta["lambda_cc"], meta["prolif_rate"],
               s=80, c=meta["g_max"], cmap='plasma',
               edgecolors='white', linewidths=1.0, zorder=5)
    for _, r in meta.iterrows():
        ax.text(r["lambda_cc"] + 0.01, r["prolif_rate"] + 0.03,
                f"{r['g_max']:.2f}", color='white', fontsize=6.5, zorder=6)
    ax.set_xlabel('λ_cc  (adhesion)', color='#8899aa', fontsize=8)
    ax.set_ylabel('prolif_rate', color='#8899aa', fontsize=8)
    ax.set_title('Predicted  g_max  surface', color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ── Panel B: tau_eff surface (log10) ──────────────────────────────────────
    ax = axes[0, 1]
    ax.set_facecolor(_PANEL_BG)
    cf2 = ax.contourf(LAM, PR, tau_surf, levels=20, cmap='viridis')
    cbar2 = fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.04)
    cbar2.set_label('log₁₀(τ_eff)', color=_TEXT_C, fontsize=8)
    plt.setp(cbar2.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)
    ax.scatter(meta["lambda_cc"], meta["prolif_rate"],
               s=80, c=np.log10(meta["tau_eff"]), cmap='viridis',
               edgecolors='white', linewidths=1.0, zorder=5)
    for _, r in meta.iterrows():
        ax.text(r["lambda_cc"] + 0.01, r["prolif_rate"] + 0.03,
                f"{np.log10(r['tau_eff']):.1f}", color='white', fontsize=6.5, zorder=6)
    ax.set_xlabel('λ_cc  (adhesion)', color='#8899aa', fontsize=8)
    ax.set_ylabel('prolif_rate', color='#8899aa', fontsize=8)
    ax.set_title('Predicted  τ_eff  surface  (log₁₀)', color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ── Panel C: LOO g_max parity ─────────────────────────────────────────────
    ax = axes[1, 0]
    ax.set_facecolor(_PANEL_BG)
    g_true = loo["g_max_true"].values
    g_pred = loo["g_max_pred"].values
    ax.scatter(g_true, g_pred, s=70, c='#ff9944',
               edgecolors='white', linewidths=0.7, zorder=3)
    for _, r in loo.iterrows():
        ax.text(r["g_max_true"] + 0.03, r["g_max_pred"],
                f"c{int(r['condition_id'])}", color='white', fontsize=6.5, zorder=4)
    lo = min(g_true.min(), g_pred.min()) - 0.1
    hi = max(g_true.max(), g_pred.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], '--', color='#aaccee', lw=1.2, alpha=0.7, zorder=2)
    rmse = float(np.sqrt(np.mean((g_pred - g_true)**2)))
    ax.text(0.04, 0.96, f"RMSE = {rmse:.4f}", transform=ax.transAxes,
            color='white', fontsize=8, va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#0a0a1a', alpha=0.7))
    ax.set_xlabel('g_max  (true)', color='#8899aa', fontsize=8)
    ax.set_ylabel('g_max  (LOO predicted)', color='#8899aa', fontsize=8)
    ax.set_title('LOO parity — g_max', color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)
    ax.grid(color=_GRID_C, lw=0.5, alpha=0.5)

    # ── Panel D: LOO tau_eff parity (log10 axes) ──────────────────────────────
    ax = axes[1, 1]
    ax.set_facecolor(_PANEL_BG)
    t_true = loo["tau_eff_true"].values
    t_pred = loo["tau_eff_pred"].values
    ax.scatter(np.log10(t_true), np.log10(t_pred), s=70, c='#44ddaa',
               edgecolors='white', linewidths=0.7, zorder=3)
    for _, r in loo.iterrows():
        ax.text(np.log10(r["tau_eff_true"]) + 0.05, np.log10(r["tau_eff_pred"]),
                f"c{int(r['condition_id'])}", color='white', fontsize=6.5, zorder=4)
    lor = min(np.log10(t_true).min(), np.log10(t_pred).min()) - 0.2
    hir = max(np.log10(t_true).max(), np.log10(t_pred).max()) + 0.2
    ax.plot([lor, hir], [lor, hir], '--', color='#aaccee', lw=1.2, alpha=0.7, zorder=2)
    rmse_t = float(np.sqrt(np.mean((np.log10(t_pred) - np.log10(t_true))**2)))
    ax.text(0.04, 0.96, f"RMSE_log = {rmse_t:.4f}", transform=ax.transAxes,
            color='white', fontsize=8, va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#0a0a1a', alpha=0.7))
    ax.set_xlabel('log₁₀(τ_eff)  true', color='#8899aa', fontsize=8)
    ax.set_ylabel('log₁₀(τ_eff)  LOO predicted', color='#8899aa', fontsize=8)
    ax.set_title('LOO parity — τ_eff  (log₁₀ axes)', color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)
    ax.grid(color=_GRID_C, lw=0.5, alpha=0.5)

    fig.suptitle(
        "G-tensor meta-surrogate  |  RBF (thin-plate-spline) on (λ_cc, prolif_rate)  "
        "→  (G_inf, τ_G)\n"
        "Training: 8 Chaste conditions   |   LOO cross-validation shown",
        color='#eeeeff', fontsize=10, y=1.01,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.09,
                        hspace=0.38, wspace=0.38)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, bbox_inches='tight', facecolor=_DARK_BG)
    plt.close(fig)
    print(f"[g_meta_surrogate] Diagnostic figure → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: get (G_inf, tau_G) for a condition without a class instance
# ══════════════════════════════════════════════════════════════════════════════

def resolve_growth_params(config: dict, csv_path: Path = META_PARAMS_CSV) -> dict:
    """Apply the surrogate to a solver config dict **in-place** if enabled.

    Reads ``config['growth_surrogate']`` (optional section in growth_shear.yaml).
    If ``enabled: true``, queries the RBF surrogate for (G_inf, tau_G) and
    writes the values into ``config['material']['params']``, overriding whatever
    was typed in the YAML.

    Parameters
    ----------
    config   : dict loaded from growth_shear.yaml (or any compatible dict)
    pkl_path : Path to the pre-fitted surrogate pickle

    Returns
    -------
    The same config dict, with G_inf / tau_G updated when surrogate is enabled.

    Example
    -------
    >>> import yaml
    >>> from extensions.growth.g_meta_surrogate import resolve_growth_params
    >>> cfg = yaml.safe_load(open("extensions/configs/growth_shear.yaml"))
    >>> cfg = resolve_growth_params(cfg)
    >>> # cfg['material']['params']['G_inf'] and ['tau_G'] are now surrogate values
    """
    gs = config.get("growth_surrogate", {})
    if not gs.get("enabled", False):
        return config

    lam = float(gs["lambda_cc"])
    pr  = float(gs["prolif_rate"])

    G_inf, tau_G = get_growth_params(lam, pr, csv_path=csv_path)

    config.setdefault("material", {}).setdefault("params", {})
    config["material"]["params"]["G_inf"] = G_inf
    config["material"]["params"]["tau_G"] = tau_G

    print(
        f"[g_meta_surrogate] Surrogate override: "
        f"λ_cc={lam}, prolif={pr} → "
        f"G_inf={G_inf:.6f}, tau_G={tau_G:.4f}"
    )
    return config


def get_growth_params(
    lambda_cc:   float,
    prolif_rate: float,
    csv_path:    Path = META_PARAMS_CSV,
) -> tuple[float, float]:
    """One-call interface: load surrogate and return (G_inf, tau_G).

    Loads from the saved CSV (re-fits RBF, instant for 8 rows), or fits
    from scratch if the CSV doesn't exist yet.

    Example
    -------
    >>> from extensions.growth.g_meta_surrogate import get_growth_params
    >>> G_inf, tau_G = get_growth_params(lambda_cc=0.5, prolif_rate=1.2)
    """
    if csv_path.exists():
        surr = GMetaSurrogate.load(csv_path)
    else:
        surr = GMetaSurrogate()

    G_inf_arr, tau_arr = surr.query_params(lambda_cc, prolif_rate)
    return float(G_inf_arr[0]), float(tau_arr[0])


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="G-tensor meta-surrogate: fit, validate, and query.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["fit", "plot", "query", "all"],
        default="all",
        help=(
            "fit   — compute meta-targets and fit + save the RBF surrogate.\n"
            "plot  — generate diagnostic figure + LOO report.\n"
            "query — print (G_inf, tau_G) for a given condition.\n"
            "all   — fit + plot + save (default)."
        ),
    )
    parser.add_argument("--lambda-cc",   type=float, default=None,
                        help="Adhesion parameter (required for --mode query).")
    parser.add_argument("--prolif-rate", type=float, default=None,
                        help="Proliferation rate (required for --mode query).")
    parser.add_argument("--t-eval",      type=float, default=None,
                        help="Optional time at which to also evaluate g(t).")
    args = parser.parse_args()

    if args.mode in ("fit", "all"):
        meta = compute_meta_targets()
        surr = GMetaSurrogate(meta=meta)
        surr.save()
    else:
        if META_PARAMS_CSV.exists():
            surr = GMetaSurrogate.load()
        else:
            print("[g_meta_surrogate] No saved surrogate found — fitting from scratch.")
            meta = compute_meta_targets()
            surr = GMetaSurrogate(meta=meta)
            surr.save()

    if args.mode in ("plot", "all"):
        plot_diagnostics(surr)

    if args.mode == "query":
        if args.lambda_cc is None or args.prolif_rate is None:
            parser.error("--lambda-cc and --prolif-rate are required for --mode query.")

        G_inf, tau_G = get_growth_params(args.lambda_cc, args.prolif_rate)
        print(f"\n  Condition: λ_cc={args.lambda_cc}  prolif_rate={args.prolif_rate}")
        print(f"  G_inf  (prop 8 in USERMAT) = {G_inf:.6f}")
        print(f"  tau_G  (prop 9 in USERMAT) = {tau_G:.4f}")

        if args.t_eval is not None:
            g_val = 1.0 + (G_inf - 1.0) * (1.0 - np.exp(-args.t_eval / tau_G))
            print(f"  g(t={args.t_eval}) = {g_val:.6f}")

        # Print ANSYS-ready MPDATA line
        print(f"\n  ANSYS props snippet:")
        print(f"    MP,EX,...  (do not change existing props 1-7)")
        print(f"    TB,UMAT,1,9")
        print(f"    TBDATA,8,{G_inf:.6f},{tau_G:.4f}   ! G_inf, tau_G")


if __name__ == "__main__":
    _cli()
