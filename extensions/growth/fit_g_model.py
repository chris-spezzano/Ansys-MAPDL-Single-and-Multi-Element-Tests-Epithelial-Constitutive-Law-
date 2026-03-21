"""Fit a parametric growth law to the discrete G(t) time series.

Two candidate models are tried per condition; the lower-AIC form is selected.

Model A — Exponential (2 params: G_inf, tau_G)
    g(t) = 1 + (G_inf - 1) * (1 - exp(-t / tau_G))

    Biological meaning:
      G_inf  : long-time asymptotic growth stretch (>1 for growth)
      tau_G  : characteristic growth time constant

    This is the model implemented in usermat_growth.F section 4b.

Model B — Logistic (3 params: G_max, k, t_half)
    g(t) = G_max / (1 + exp(-k * (t - t_half)))

    Captures the S-shaped saturation visible in proliferating conditions
    but requires 3 props — not yet mapped to the Fortran routine.
    Stored in output for reference and future extension.

Usage
-----
    python -m extensions.growth.fit_g_model

Inputs
------
    extensions/growth/g_tensor_timeseries.csv   (from extract_g_tensor.py)

Outputs
-------
    extensions/growth/g_fitted_params.csv
        Columns: condition_id, lambda_cc, prolif_rate,
                 model_form, G_inf, tau_G, g_max, k_logistic, t_half,
                 rmse, aic, n_points

    extensions/growth/g_lookup_table.csv
        100-row evaluation of best-fit model per condition on a uniform
        t-grid spanning [t_min, t_max] per condition.
        Columns: condition_id, t_phys, g_fit, g_data_interp
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT        = Path(__file__).resolve().parent.parent.parent
GROWTH_DIR  = ROOT / "extensions" / "growth"
IN_CSV      = GROWTH_DIR / "g_tensor_timeseries.csv"
OUT_PARAMS  = GROWTH_DIR / "g_fitted_params.csv"
OUT_LOOKUP  = GROWTH_DIR / "g_lookup_table.csv"

N_LOOKUP_PTS = 100  # resolution of the output lookup table per condition


# ── Growth model functions ────────────────────────────────────────────────────

def _model_exponential(t: np.ndarray,
                       G_inf: float,
                       tau_G: float) -> np.ndarray:
    """g(t) = 1 + (G_inf - 1) * (1 - exp(-t / tau_G))."""
    tau_G = max(tau_G, 1e-10)
    return 1.0 + (G_inf - 1.0) * (1.0 - np.exp(-t / tau_G))


def _model_logistic(t: np.ndarray,
                    G_max: float,
                    k: float,
                    t_half: float) -> np.ndarray:
    """g(t) = G_max / (1 + exp(-k * (t - t_half)))."""
    return G_max / (1.0 + np.exp(-k * (t - t_half)))


def _aic(n: int, rmse: float, n_params: int) -> float:
    """Akaike Information Criterion (Gaussian noise assumption)."""
    sse = (rmse ** 2) * n
    if sse <= 0.0:
        return -np.inf
    return n * np.log(sse / n) + 2.0 * n_params


# ── Per-condition fitting ─────────────────────────────────────────────────────

def _fit_condition(t: np.ndarray,
                   g: np.ndarray) -> dict:
    """Fit both models and return the result dictionary."""
    n = len(t)
    g_max_obs = float(g.max())

    # ── Exponential ───────────────────────────────────────────────────────
    exp_ok = False
    G_inf_fit = tau_G_fit = np.nan
    rmse_exp = np.inf

    if n >= 2:
        try:
            p0_exp = [max(g_max_obs, 1.01), (t.max() - t.min()) / 3.0 + 1e-6]
            bounds_exp = ([1.0, 1e-6], [1e3, 1e6])
            popt_exp, _ = curve_fit(
                _model_exponential, t, g,
                p0=p0_exp, bounds=bounds_exp, maxfev=10_000
            )
            G_inf_fit, tau_G_fit = float(popt_exp[0]), float(popt_exp[1])
            g_pred_exp = _model_exponential(t, G_inf_fit, tau_G_fit)
            rmse_exp   = float(np.sqrt(np.mean((g - g_pred_exp) ** 2)))
            exp_ok     = True
        except Exception:
            pass

    aic_exp  = _aic(n, rmse_exp, 2) if exp_ok else np.inf

    # ── Logistic ──────────────────────────────────────────────────────────
    log_ok = False
    G_max_logistic = k_logistic = t_half = np.nan
    rmse_log = np.inf

    if n >= 4:
        try:
            t_range = float(t.max() - t.min()) + 1e-6
            p0_log  = [g_max_obs, 2.0 / t_range, float(t.mean())]
            bounds_log = ([1.0, 1e-6, t.min()], [1e3, 1e3, t.max()])
            popt_log, _ = curve_fit(
                _model_logistic, t, g,
                p0=p0_log, bounds=bounds_log, maxfev=10_000
            )
            G_max_logistic = float(popt_log[0])
            k_logistic      = float(popt_log[1])
            t_half          = float(popt_log[2])
            g_pred_log      = _model_logistic(t, G_max_logistic, k_logistic, t_half)
            rmse_log        = float(np.sqrt(np.mean((g - g_pred_log) ** 2)))
            log_ok          = True
        except Exception:
            pass

    aic_log = _aic(n, rmse_log, 3) if log_ok else np.inf

    # ── Model selection ────────────────────────────────────────────────────
    if exp_ok and (not log_ok or aic_exp <= aic_log):
        best_model = "exponential"
        best_rmse  = rmse_exp
        best_aic   = aic_exp
    elif log_ok:
        best_model = "logistic"
        best_rmse  = rmse_log
        best_aic   = aic_log
    else:
        best_model = "none"
        best_rmse  = np.nan
        best_aic   = np.nan

    return {
        "model_form":   best_model,
        "G_inf":        G_inf_fit,
        "tau_G":        tau_G_fit,
        "g_max":        G_max_logistic,
        "k_logistic":   k_logistic,
        "t_half":       t_half,
        "rmse":         best_rmse,
        "aic":          best_aic,
        "n_points":     n,
        # save both AICs for diagnostics
        "aic_exp":      aic_exp if exp_ok else np.nan,
        "aic_log":      aic_log if log_ok else np.nan,
    }


def _eval_best(t_grid: np.ndarray, row: dict) -> np.ndarray:
    """Evaluate the best-fit model on *t_grid* using *row* parameters."""
    if row["model_form"] == "exponential":
        return _model_exponential(t_grid, row["G_inf"], row["tau_G"])
    elif row["model_form"] == "logistic":
        return _model_logistic(t_grid, row["g_max"], row["k_logistic"], row["t_half"])
    else:
        return np.ones_like(t_grid) * np.nan


# ── Main ──────────────────────────────────────────────────────────────────────

def fit_g_model(in_path: Path  = IN_CSV,
                out_params: Path = OUT_PARAMS,
                out_lookup: Path = OUT_LOOKUP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit growth models per condition and write result files.

    Returns
    -------
    (params_df, lookup_df)
    """
    if not in_path.exists():
        raise FileNotFoundError(
            f"Input not found: {in_path}\n"
            "Run extensions.growth.extract_g_tensor first."
        )

    ts = pd.read_csv(in_path)

    param_rows:  list[dict] = []
    lookup_rows: list[dict] = []

    for cond_id, grp in ts.groupby("condition_id"):
        grp = grp.sort_values("t_phys").reset_index(drop=True)
        t   = grp["t_phys"].to_numpy(dtype=float)
        g   = grp["g_t"].to_numpy(dtype=float)
        lcc     = float(grp.loc[0, "lambda_cc"])
        prolif  = float(grp.loc[0, "prolif_rate"])

        fit = _fit_condition(t, g)
        fit.update({"condition_id": int(cond_id),
                    "lambda_cc": lcc,
                    "prolif_rate": prolif})
        param_rows.append(fit)

        # Build 100-point lookup table for this condition
        t_min, t_max = float(t.min()), float(t.max())
        t_grid = np.linspace(t_min, t_max, N_LOOKUP_PTS)
        g_fit  = _eval_best(t_grid, fit)

        # Interpolate the raw data onto the same grid for comparison
        if len(t) >= 2:
            g_interp_fn = interp1d(t, g, kind="linear",
                                   bounds_error=False, fill_value=(g[0], g[-1]))
            g_interp = g_interp_fn(t_grid)
        else:
            g_interp = np.full_like(t_grid, g[0] if len(g) else np.nan)

        for ti, gf, gi in zip(t_grid, g_fit, g_interp):
            lookup_rows.append({
                "condition_id":  int(cond_id),
                "lambda_cc":     lcc,
                "prolif_rate":   prolif,
                "t_phys":        float(ti),
                "g_fit":         float(gf),
                "g_data_interp": float(gi),
            })

    params_df = pd.DataFrame(param_rows)
    lookup_df = pd.DataFrame(lookup_rows)

    # Reorder param columns for readability
    front_cols = ["condition_id", "lambda_cc", "prolif_rate", "model_form",
                  "G_inf", "tau_G", "g_max", "k_logistic", "t_half",
                  "rmse", "aic", "aic_exp", "aic_log", "n_points"]
    params_df  = params_df[[c for c in front_cols if c in params_df.columns]]

    out_params.parent.mkdir(parents=True, exist_ok=True)
    out_lookup.parent.mkdir(parents=True, exist_ok=True)
    params_df.to_csv(out_params, index=False, float_format="%.6g")
    lookup_df.to_csv(out_lookup, index=False, float_format="%.6g")

    print(f"[fit_g_model] Wrote fitted params → {out_params}")
    print(f"[fit_g_model] Wrote lookup table  → {out_lookup}")

    # Print a quick summary
    print("\nFitted parameters per condition:")
    summary_cols = ["condition_id", "lambda_cc", "prolif_rate",
                    "model_form", "G_inf", "tau_G", "rmse"]
    print(params_df[[c for c in summary_cols if c in params_df.columns]].to_string(index=False))

    return params_df, lookup_df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fit_g_model()
    sys.exit(0)
