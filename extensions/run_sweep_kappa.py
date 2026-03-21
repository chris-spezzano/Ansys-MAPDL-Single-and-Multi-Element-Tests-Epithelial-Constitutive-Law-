"""K_mod × kappa0 parameter sweep using the extended epithelial USERMAT.

Maps how perimeter stiffness (kappa0) moves the operating point in parameter
space, at a fixed gamma0.  Uses the shear patch test (most sensitive to kappa0
since it is a deviatoric perimeter term).

Classification uses the same R-based zones as run_sweep.py; additionally a
"kappa-dominated" regime is detected when the kappa0 deviatoric term is large
relative to the junction-tension term.

Output
------
    results/sweep_kappa/sweep_kappa_results.csv
    results/sweep_kappa/sweep_kappa_heatmap.png
    results/sweep_kappa/representatives/

Usage
-----
    python extensions/run_sweep_kappa.py
    python extensions/run_sweep_kappa.py --gamma0 0.5 --k-vals 0.1 0.5 1.0 2.0 5.0
    python extensions/run_sweep_kappa.py --kappa-vals 0.0 0.01 0.05 0.1 0.5 1.0
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import sys
from pathlib import Path
from typing import Any

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

# ── Path bootstrap ──────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Reuse classification helpers from the base sweep
from run_sweep import (  # noqa: E402
    shear_ratio,
    classify,
    write_csv,
    print_summary,
    CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED,
    SHEAR_RATIO_LO, SHEAR_RATIO_HI, DEFORM_TOL,
    _COLOURS, _CLASS_INT,
)
from extensions.runner_extended import run_test_extended, load_config_extended  # noqa: E402
from mapdl_toolbox.runner import connect_mapdl  # noqa: E402

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

_BASE_CONFIG = Path(__file__).parent / "configs" / "4x4_shear_extended.yaml"
_DEFAULT_DIR = _ROOT / "results" / "sweep_kappa"

# Default grid
_DEFAULT_K_VALS     = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
_DEFAULT_KAPPA_VALS = [0.0, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5]


# ── Config builder ───────────────────────────────────────────────────────────

def _build_cfg(
    base_cfg: dict,
    K_mod: float,
    kappa0: float,
    gamma0: float,
    tag: str,
    sweep_dir: Path,
) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["name"] = tag
    cfg["material"]["params"]["K_mod"]  = K_mod
    cfg["material"]["params"]["kappa0"] = kappa0
    cfg["material"]["params"]["gamma0"] = gamma0
    cfg["output"]["results_dir"] = str(sweep_dir / "_scratch")
    cfg["output"]["plots"] = False
    cfg["output"]["csv"]   = False
    return cfg


# ── Sweep engine ─────────────────────────────────────────────────────────────

def run_sweep_kappa(
    k_vals:     list[float],
    kappa_vals: list[float],
    gamma0:     float,
    sweep_dir:  Path,
    mapdl,
) -> list[dict]:
    base_cfg  = load_config_extended(_BASE_CONFIG)
    magnitude = float(base_cfg["boundary_conditions"]["magnitude"])
    results   : list[dict] = []
    total     = len(k_vals) * len(kappa_vals)
    done      = 0

    for K in k_vals:
        for kappa in kappa_vals:
            done += 1
            tag = f"K{K:.4g}_k{kappa:.4g}_g{gamma0:.4g}"
            log.info("[%d/%d]  %s", done, total, tag)

            R   = shear_ratio(K + kappa, gamma0 + kappa)
            cfg = _build_cfg(base_cfg, K, kappa, gamma0, tag, sweep_dir)

            converged  = True
            max_disp_x = float("nan")
            min_disp_y = float("nan")

            try:
                summary    = run_test_extended(cfg, mapdl=mapdl)
                max_disp_x = summary.get("max_displacement_x", float("nan"))
                min_disp_y = summary.get("min_displacement_y", float("nan"))
            except Exception as exc:
                log.warning("  DIVERGED: %s", exc)
                converged = False

            deform_ratio = (
                max_disp_x / magnitude
                if converged and magnitude != 0.0
                else float("nan")
            )

            label = classify(
                converged,
                R,
                deform_ratio if converged else float("nan"),
            )

            row: dict[str, Any] = {
                "K_mod":        K,
                "kappa0":       kappa,
                "gamma0":       gamma0,
                "shear_ratio":  round(R, 4),
                "max_disp_x":   max_disp_x,
                "min_disp_y":   min_disp_y,
                "deform_ratio": round(deform_ratio, 4) if converged else "nan",
                "converged":    converged,
                "class":        label,
            }
            results.append(row)
            log.info("  R=%.3f  deform=%.3f  kappa=%.4g -> %s", R, deform_ratio if converged else float("nan"), kappa, label)

    return results


# ── Heatmap ──────────────────────────────────────────────────────────────────

def make_kappa_heatmap(
    results: list[dict],
    path: Path,
    gamma0: float,
) -> None:
    if not HAS_PLOT:
        log.warning("matplotlib not available — heatmap skipped")
        return

    import matplotlib.ticker as mticker  # noqa: PLC0415

    k_unique     = sorted(set(float(r["K_mod"])  for r in results))
    kappa_unique = sorted(set(float(r["kappa0"]) for r in results))

    grid = np.full(
        (len(kappa_unique), len(k_unique)),
        _CLASS_INT[CLASS_DIVERGED],
        dtype=int,
    )
    for r in results:
        ki = k_unique.index(float(r["K_mod"]))
        pi = kappa_unique.index(float(r["kappa0"]))
        grid[pi, ki] = _CLASS_INT[r["class"]]

    cmap   = mcolors.ListedColormap(
        [_COLOURS[c] for c in [CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED]]
    )
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm   = BoundaryNorm(bounds, cmap.N)

    k_arr   = np.array(k_unique,    dtype=float)
    kap_arr = np.array(kappa_unique, dtype=float)

    # Build pcolormesh bin edges: geometric midpoints in log-K, arithmetic in kappa
    k_log    = np.log10(k_arr)
    k_log_ed = np.concatenate([
        [k_log[0] - (k_log[1] - k_log[0]) / 2],
        (k_log[:-1] + k_log[1:]) / 2,
        [k_log[-1] + (k_log[-1] - k_log[-2]) / 2],
    ])
    k_edges = 10 ** k_log_ed

    kap_edges = np.concatenate([
        [max(0.0, kap_arr[0] - (kap_arr[1] - kap_arr[0]) / 2)],
        (kap_arr[:-1] + kap_arr[1:]) / 2,
        [kap_arr[-1] + (kap_arr[-1] - kap_arr[-2]) / 2],
    ])

    KK_e, PP_e = np.meshgrid(k_edges, kap_edges)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.pcolormesh(KK_e, PP_e, grid, cmap=cmap, norm=norm, shading="flat")
    ax.set_xscale("log")

    # ── Overlay analytical iso-R contours (full kappa-inclusive formula) ──
    K_fine   = np.logspace(np.log10(k_arr.min()), np.log10(k_arr.max()), 400)
    kap_fine = np.linspace(kap_arr.min(), kap_arr.max(), 400)
    KK, PP   = np.meshgrid(K_fine, kap_fine)
    RR       = (gamma0 + PP) / ((KK + PP) + 2.0 * (gamma0 + PP))

    cs_lo = ax.contour(KK, PP, RR, levels=[SHEAR_RATIO_LO],
                       colors=["white"], linewidths=[2.0], linestyles=["--"])
    ax.clabel(cs_lo, fmt={SHEAR_RATIO_LO: f"R={SHEAR_RATIO_LO}"}, fontsize=9, inline=True)

    if float(RR.max()) >= SHEAR_RATIO_HI:
        cs_hi = ax.contour(KK, PP, RR, levels=[SHEAR_RATIO_HI],
                           colors=["white"], linewidths=[2.0], linestyles=["-."])
        ax.clabel(cs_hi, fmt={SHEAR_RATIO_HI: f"R={SHEAR_RATIO_HI}"}, fontsize=9, inline=True)

    ax.set_xlabel("K_mod  (area elasticity)")
    ax.set_ylabel("kappa0  (perimeter stiffness)")
    ax.set_title(
        f"Epithelial USERMAT v2 — kappa0 sweep  (gamma0={gamma0})\n"
        f"R = (g0+k)/(K+k+2*(g0+k)),  PHYSICAL: R in [{SHEAR_RATIO_LO}, {SHEAR_RATIO_HI}]"
    )
    legend_handles = [
        Patch(facecolor=_COLOURS[CLASS_PHYSICAL], label="Physical"),
        Patch(facecolor=_COLOURS[CLASS_SOFT],     label=f"Soft shear (R < {SHEAR_RATIO_LO})"),
        Patch(facecolor=_COLOURS[CLASS_STIFF],    label=f"Stiff shear (R > {SHEAR_RATIO_HI})"),
        Patch(facecolor=_COLOURS[CLASS_DIVERGED], label="Diverged"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    ax.set_xticks(k_arr)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.4g}"))
    ax.set_yticks(kap_arr)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.4g}"))

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Kappa heatmap -> %s", path)


# ── Representatives re-run ────────────────────────────────────────────────────

def save_representatives(results: list[dict], mapdl, sweep_dir: Path) -> None:
    """Re-run one representative per zone with full CSV + plots."""
    from run_sweep import CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED

    zones = {CLASS_PHYSICAL: [], CLASS_SOFT: [], CLASS_STIFF: []}
    for r in results:
        if r["class"] in zones and r["converged"]:
            zones[r["class"]].append(r)

    base_cfg  = load_config_extended(_BASE_CONFIG)
    magnitude = float(base_cfg["boundary_conditions"]["magnitude"])

    for zone, rows in zones.items():
        if not rows:
            continue
        # Pick the row closest to zone midpoint R
        mid_R = (SHEAR_RATIO_LO + SHEAR_RATIO_HI) / 2.0
        best  = min(rows, key=lambda r: abs(float(r["shear_ratio"]) - mid_R))
        K     = float(best["K_mod"])
        kappa = float(best["kappa0"])
        g     = float(best["gamma0"])
        tag   = f"{zone}_K{K:.4g}_k{kappa:.4g}_g{g:.4g}"

        rep_dir = sweep_dir / "representatives" / tag
        rep_dir.mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        cfg["name"]                               = tag
        cfg["material"]["params"]["K_mod"]        = K
        cfg["material"]["params"]["kappa0"]       = kappa
        cfg["material"]["params"]["gamma0"]       = g
        cfg["output"]["results_dir"]              = str(rep_dir)
        cfg["output"]["plots"]                    = True
        cfg["output"]["csv"]                      = True

        log.info("Representative %s: K=%.4g, kappa=%.4g, gamma=%.4g", zone, K, kappa, g)
        try:
            run_test_extended(cfg, mapdl=mapdl)
        except Exception as exc:
            log.warning("  Representative re-run failed: %s", exc)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="K_mod × kappa0 parameter sweep (extended epithelial USERMAT v2)."
    )
    parser.add_argument("--k-vals",     nargs="+", type=float, default=_DEFAULT_K_VALS)
    parser.add_argument("--kappa-vals", nargs="+", type=float, default=_DEFAULT_KAPPA_VALS)
    parser.add_argument("--gamma0",     type=float, default=0.5,
                        help="Fixed gamma0 for this sweep (default: 0.5)")
    parser.add_argument("--output-dir", type=Path,  default=_DEFAULT_DIR)
    args = parser.parse_args()

    sweep_dir: Path = args.output_dir
    sweep_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = load_config_extended(_BASE_CONFIG)
    mapdl_cfg = base_cfg["mapdl"]

    import os
    from mapdl_toolbox.material import prepare_environment
    prepare_environment(mapdl_cfg)
    mapdl = connect_mapdl(mapdl_cfg)

    try:
        results = run_sweep_kappa(
            k_vals=args.k_vals,
            kappa_vals=args.kappa_vals,
            gamma0=args.gamma0,
            sweep_dir=sweep_dir,
            mapdl=mapdl,
        )

        csv_path     = sweep_dir / "sweep_kappa_results.csv"
        heatmap_path = sweep_dir / "sweep_kappa_heatmap.png"

        write_csv(results, csv_path)
        make_kappa_heatmap(results, heatmap_path, gamma0=args.gamma0)
        print_summary(results)
        save_representatives(results, mapdl, sweep_dir)

    finally:
        if mapdl_cfg.get("start_instance", False):
            mapdl.exit()


if __name__ == "__main__":
    main()
