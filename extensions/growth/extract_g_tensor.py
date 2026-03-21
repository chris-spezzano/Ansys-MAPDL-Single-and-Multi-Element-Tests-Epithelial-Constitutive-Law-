"""Extract Rodriguez isotropic growth tensor G(t) from the Chaste corpus.

Rationale
---------
In the Chaste simulations the tissue is *free-floating* — there are no external
mechanical boundary conditions on the tissue boundary.  Therefore the areal
Jacobian J = mean_A(t) / A0 (column 'J' in corpus_all.csv) is entirely due to
biological growth: J ≡ J_G.

For isotropic planar growth the Rodriguez tensor is:

    G(t) = g(t) · I₂,    g(t) = sqrt(J_G(t))

Diagonal components:   G_11 = G_22 = g(t)
Off-diagonal:          G_12 = 0
Out-of-plane (plane-stress incompressibility):
    G_33 = 1 / J_G_2D = A0 / mean_A(t)   (stored for reference, not used by USERMAT)

Cell-count growth reporter (volumetric):
    N_ratio(t) = n_cells(t) / n_cells[0 per condition]

This script is read-only with respect to all existing pipeline files.

Usage
-----
    python -m extensions.growth.extract_g_tensor

Outputs
-------
    extensions/growth/g_tensor_timeseries.csv
        Columns: condition_id, lambda_cc, prolif_rate, t_phys,
                 J_G, g_t, G_11, G_12, G_22, G_33, N_ratio
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT        = Path(__file__).resolve().parent.parent.parent
CORPUS_CSV  = ROOT / "extensions" / "pinn" / "cache" / "corpus_all.csv"
OUT_DIR     = ROOT / "extensions" / "growth"
OUT_CSV     = OUT_DIR / "g_tensor_timeseries.csv"


# ── Main extraction ───────────────────────────────────────────────────────────

def extract_g_tensor(corpus_path: Path = CORPUS_CSV,
                     out_path:    Path = OUT_CSV) -> pd.DataFrame:
    """Compute G(t) from the Chaste corpus and write the time-series CSV.

    Parameters
    ----------
    corpus_path : Path
        Path to corpus_all.csv produced by dataset.py.
    out_path : Path
        Destination CSV (parent directory is created if missing).

    Returns
    -------
    pd.DataFrame
        The g_tensor_timeseries DataFrame (also written to *out_path*).
    """
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found at {corpus_path}.\n"
            "Run extensions/pinn/dataset.py first to build corpus_all.csv."
        )

    df = pd.read_csv(corpus_path)
    _validate_columns(df)

    rows: list[dict] = []

    for cond_id, grp in df.groupby("condition_id"):
        grp = grp.sort_values("t_phys").reset_index(drop=True)

        # Reference values at the earliest available timestep
        A0_cond   = grp.loc[0, "mean_A"]
        N0_cond   = grp.loc[0, "n_cells"]
        lcc       = grp.loc[0, "lambda_cc"]
        prolif    = grp.loc[0, "prolif_rate"]

        if A0_cond <= 0.0:
            raise ValueError(
                f"condition_id={cond_id}: initial mean_A = {A0_cond} ≤ 0. "
                "Cannot compute growth stretch."
            )

        for _, row in grp.iterrows():
            # J_G = total areal Jacobian (all growth, no elastic BCs on tissue)
            J_G = float(row["mean_A"]) / A0_cond

            # Isotropic stretch g = sqrt(J_G)
            g_t = float(np.sqrt(max(J_G, 1e-10)))

            # Out-of-plane (plane-stress incompressibility: det(G)=J_G in 2D)
            G_33 = 1.0 / max(J_G, 1e-10)

            # Cell-count growth reporter
            N_ratio = float(row["n_cells"]) / max(N0_cond, 1)

            # Tissue-level growth stretch (physically correct for proliferating
            # tissues): g_N = sqrt(N_ratio).  Each cell maintains target area A₀,
            # so total tissue area ∝ N(t) → J_G_tissue = N(t)/N₀.
            # g_N is the preferred target for the G meta-surrogate.
            g_N = float(np.sqrt(max(N_ratio, 1e-10)))

            rows.append({
                "condition_id": int(cond_id),
                "lambda_cc":    float(lcc),
                "prolif_rate":  float(prolif),
                "t_phys":       float(row["t_phys"]),
                "J_G":          J_G,
                "g_t":          g_t,      # sqrt(mean_A/A0) — per-cell measure
                "g_N":          g_N,      # sqrt(N/N0)      — tissue-level measure
                "G_11":         g_t,
                "G_12":         0.0,
                "G_22":         g_t,
                "G_33":         G_33,
                "N_ratio":      N_ratio,
            })

    result = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    print(f"[extract_g_tensor] Wrote {len(result)} rows → {out_path}")
    return result


# ── Validation ────────────────────────────────────────────────────────────────

def _validate_columns(df: pd.DataFrame) -> None:
    required = {"condition_id", "t_phys", "mean_A", "n_cells",
                "lambda_cc", "prolif_rate", "J"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"corpus_all.csv is missing required columns: {missing}.\n"
            "Existing columns: " + str(list(df.columns))
        )


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = extract_g_tensor()
    print(df.groupby("condition_id")[["g_t", "J_G", "N_ratio"]].agg(["min", "max"]))
    sys.exit(0)
