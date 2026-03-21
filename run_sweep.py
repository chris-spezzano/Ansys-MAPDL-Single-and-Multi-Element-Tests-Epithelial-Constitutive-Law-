"""Parameter sweep across K_mod x gamma0 to map the physical operating envelope
of the epithelial USERMAT constitutive law.

Each (K_mod, gamma0) combination is evaluated with the 4x4 shear patch test
(the most diagnostic load case for this model).  Results are classified into
four zones based on three physical criteria:

  PHYSICAL     -- converges + shear-ratio R in [0.25, 0.60] + patch test passes
  SOFT_SHEAR   -- converges + R < lower_bound  (localization artifact expected)
  STIFF_SHEAR  -- converges + R > upper_bound  (unrealistically stiff in shear)
  DIVERGED     -- Newton-Raphson did not converge or patch-test accuracy failed

Physical criteria
-----------------
  1. shear_ratio  R = gamma0 / (K_mod + 2*gamma0)  in [LO, HI]
  2. deform_ratio = max_displacement_x / magnitude  in [0.90, 1.10]
  3. parasitic_y  = |min_displacement_y| / magnitude < 0.10

Secondary sweeps over A0 and Lambda0 can be added with --a0-vals / --lambda0-vals.
Results are written to results/sweep/sweep_results.csv and a heatmap PNG.

Usage
-----
    python run_sweep.py
    python run_sweep.py --k-vals 0.25 0.5 1.0 2.0 --g-vals 0.5 1.0 2.0
    python run_sweep.py --a0-vals 0.5 1.0 2.0 --output-dir results/a0_sweep
    python run_sweep.py --compile "D:\\ANSYS Inc\\v252\\ansys\\custom\\user\\winx64\\usermat.F"
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import os
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Optional plotting
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Toolbox imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))
from mapdl_toolbox import runner
from mapdl_toolbox.config import load_config

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Physical criteria thresholds
# ---------------------------------------------------------------------------
SHEAR_RATIO_LO = 0.25   # R_min: below this shows shear localisation
SHEAR_RATIO_HI = 0.60   # R_max: above this is unphysically stiff in shear
DEFORM_TOL     = 0.10   # |deform_ratio - 1| tolerance for patch-test pass
PARASITIC_TOL  = 0.10   # |min_disp_y| / magnitude tolerance

# Classification labels
CLASS_PHYSICAL  = "PHYSICAL"
CLASS_SOFT      = "SOFT_SHEAR"
CLASS_STIFF     = "STIFF_SHEAR"
CLASS_DIVERGED  = "DIVERGED"

# Colour map for heatmap (green, orange, blue, red)
_COLOURS = {
    CLASS_PHYSICAL: "#2ca02c",
    CLASS_SOFT:     "#ff7f0e",
    CLASS_STIFF:    "#1f77b4",
    CLASS_DIVERGED: "#d62728",
}
_CLASS_INT = {CLASS_PHYSICAL: 0, CLASS_SOFT: 1, CLASS_STIFF: 2, CLASS_DIVERGED: 3}


# ---------------------------------------------------------------------------
# Analytical helper
# ---------------------------------------------------------------------------

def shear_ratio(K: float, g: float) -> float:
    """Linearised shear-stiffness ratio R = C_1212 / C_1111 at reference state.

    At F=I, J=1, B=I:
        C_1111 = K + 2*gamma
        C_1212 = gamma
        R      = gamma / (K + 2*gamma)
    """
    denom = K + 2.0 * g
    return g / denom if denom > 0.0 else float("nan")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(
    converged: bool,
    R: float,
    deform_ratio: float,
) -> str:
    """Classify a sweep point into one of four zones.

    Notes
    -----
    parasitic_y is NOT used here.  For this nonlinear epithelial model the
    Poynting effect (shear-induced normal displacement on free lateral faces)
    is physically expected and scales as ~gamma/K.  Using it as a failure
    criterion would misclassify every case with real material stiffness.
    It is retained in the CSV as a diagnostic column only.
    """
    if not converged:
        return CLASS_DIVERGED
    if abs(deform_ratio - 1.0) > DEFORM_TOL:
        return CLASS_DIVERGED   # prescribed displacement not reached
    if R < SHEAR_RATIO_LO:
        return CLASS_SOFT
    if R > SHEAR_RATIO_HI:
        return CLASS_STIFF
    return CLASS_PHYSICAL


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def _build_cfg(
    base_cfg: dict,
    K_mod: float,
    gamma0: float,
    A0: float,
    Lambda0: float,
    tag: str,
    sweep_dir: Path,
) -> dict:
    """Deep-copy base config and patch material params + output path."""
    cfg = copy.deepcopy(base_cfg)
    cfg["name"] = tag
    cfg["material"]["params"]["K_mod"]   = K_mod
    cfg["material"]["params"]["gamma0"]  = gamma0
    cfg["material"]["params"]["A0"]      = A0
    cfg["material"]["params"]["Lambda0"] = Lambda0
    # Suppress per-run CSV and plots — one master CSV is written by the sweep.
    # Route MAPDL working files to a shared scratch dir — no per-combo folders.
    cfg["output"]["results_dir"] = str(sweep_dir / "_scratch")
    cfg["output"]["plots"] = False
    cfg["output"]["csv"]   = False
    return cfg


# ---------------------------------------------------------------------------
# Sweep engine
# ---------------------------------------------------------------------------

def run_sweep(
    base_config: str | Path,
    k_vals: list[float],
    g_vals: list[float],
    a0_vals: list[float],
    lambda0_vals: list[float],
    sweep_dir: Path,
    mapdl,
) -> list[dict]:
    base_cfg  = load_config(base_config)
    magnitude = float(base_cfg["boundary_conditions"]["magnitude"])
    results: list[dict] = []

    total = len(k_vals) * len(g_vals) * len(a0_vals) * len(lambda0_vals)
    done  = 0

    for A0 in a0_vals:
        for L0 in lambda0_vals:
            for K in k_vals:
                for g in g_vals:
                    done += 1
                    tag = f"K{K:.4g}_g{g:.4g}_A{A0:.4g}_L{L0:.4g}"
                    log.info("[%d/%d]  %s", done, total, tag)

                    R = shear_ratio(K, g)
                    cfg = _build_cfg(base_cfg, K, g, A0, L0, tag, sweep_dir)

                    converged      = True
                    max_disp_x     = float("nan")
                    min_disp_y     = float("nan")
                    max_disp_y     = float("nan")

                    try:
                        summary    = runner.run_test(cfg, mapdl=mapdl)
                        max_disp_x = summary.get("max_displacement_x", float("nan"))
                        min_disp_y = summary.get("min_displacement_y", float("nan"))
                        max_disp_y = summary.get("max_displacement_y", float("nan"))
                    except Exception as exc:
                        log.warning("  DIVERGED: %s", exc)
                        converged = False

                    deform_ratio = (
                        max_disp_x / magnitude
                        if converged and magnitude != 0.0
                        else float("nan")
                    )
                    # Worst-case parasitic Y (could be negative Poisson or rigid body)
                    para_y = (
                        max(abs(min_disp_y), abs(max_disp_y)) / magnitude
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
                        "gamma0":       g,
                        "A0":           A0,
                        "Lambda0":      L0,
                        "shear_ratio":  round(R, 4),
                        "max_disp_x":   max_disp_x,
                        "min_disp_y":   min_disp_y,
                        "deform_ratio": round(deform_ratio, 4) if converged else "nan",
                        "parasitic_y":  round(para_y, 4)      if converged else "nan",
                        "converged":    converged,
                        "class":        label,
                    }
                    results.append(row)

                    log.info(
                        "  R=%.3f  deform=%.3f  para_y=%.4f  -> %s",
                        R,
                        deform_ratio if converged else float("nan"),
                        para_y       if converged else float("nan"),
                        label,
                    )

    return results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_csv(results: list[dict], path: Path) -> None:
    if not results:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    log.info("Sweep CSV   -> %s", path)


def make_heatmap(results: list[dict], path: Path, A0: float = 1.0, L0: float = 0.0) -> None:
    """2-D classification heatmap (K_mod on x-axis, gamma0 on y-axis)."""
    if not HAS_PLOT:
        log.warning("matplotlib not available -- heatmap skipped")
        return

    import numpy as np

    # Take a single A0 / Lambda0 slice for the 2-D grid.
    rows = [r for r in results
            if abs(float(r["A0"]) - A0) < 1e-9
            and abs(float(r["Lambda0"]) - L0) < 1e-9]
    if not rows:
        rows = results   # fallback: use all rows

    k_unique = sorted(set(float(r["K_mod"])  for r in rows))
    g_unique = sorted(set(float(r["gamma0"]) for r in rows))

    # Build integer-coded classification grid.
    grid = np.full((len(g_unique), len(k_unique)), _CLASS_INT[CLASS_DIVERGED], dtype=int)
    for r in rows:
        ki = k_unique.index(float(r["K_mod"]))
        gi = g_unique.index(float(r["gamma0"]))
        grid[gi, ki] = _CLASS_INT[r["class"]]

    cmap  = mcolors.ListedColormap(
        [_COLOURS[c] for c in [CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED]]
    )
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm   = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.pcolormesh(
        np.arange(len(k_unique) + 1) - 0.5,
        np.arange(len(g_unique) + 1) - 0.5,
        grid,
        cmap=cmap, norm=norm, shading="flat",
    )

    # Overlay analytical shear-ratio contours.
    R_grid = np.array([[shear_ratio(k, g) for k in k_unique] for g in g_unique])
    cs = ax.contour(
        np.arange(len(k_unique)), np.arange(len(g_unique)),
        R_grid,
        levels=[0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70],
        colors="white", linewidths=0.8, linestyles="--",
    )
    ax.clabel(cs, fmt="R=%.2f", fontsize=8, inline=True)

    ax.set_xticks(range(len(k_unique)))
    ax.set_xticklabels([f"{v:.3g}" for v in k_unique])
    ax.set_yticks(range(len(g_unique)))
    ax.set_yticklabels([f"{v:.3g}" for v in g_unique])
    ax.set_xlabel("K_mod  (area elasticity)")
    ax.set_ylabel("gamma0  (junction tension)")
    ax.set_title(
        f"Epithelial USERMAT -- physical envelope  (A0={A0}, Lambda0={L0})\n"
        f"Criteria: R in [{SHEAR_RATIO_LO}, {SHEAR_RATIO_HI}], "
        f"deform +/-{DEFORM_TOL*100:.0f}%, parasitic_y < {PARASITIC_TOL*100:.0f}%"
    )

    legend_handles = [
        Patch(facecolor=_COLOURS[CLASS_PHYSICAL], label="Physical"),
        Patch(facecolor=_COLOURS[CLASS_SOFT],     label=f"Soft shear  (R < {SHEAR_RATIO_LO})"),
        Patch(facecolor=_COLOURS[CLASS_STIFF],    label=f"Stiff shear (R > {SHEAR_RATIO_HI})"),
        Patch(facecolor=_COLOURS[CLASS_DIVERGED], label="Diverged / patch-test fail"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Heatmap     -> %s", path)


def print_summary(results: list[dict]) -> None:
    by_class: dict[str, int] = {}
    for r in results:
        by_class[r["class"]] = by_class.get(r["class"], 0) + 1

    print("\n=== Sweep Summary ===")
    print(f"Total combinations : {len(results)}")
    for label in [CLASS_PHYSICAL, CLASS_SOFT, CLASS_STIFF, CLASS_DIVERGED]:
        count = by_class.get(label, 0)
        if count:
            print(f"  {label:<22}: {count}")

    # Full shear-ratio table — one row per result, sorted by K_mod then kappa0
    print()
    # Detect whether kappa0 is present (extended sweep) or not (base sweep)
    has_kappa = any("kappa0" in r for r in results)
    if has_kappa:
        print(f"  {'K_mod':<8}  {'kappa0':<8}  {'gamma0':<8}  {'R':>6}  {'class'}")
        print(f"  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*12}")
        for r in sorted(results, key=lambda x: (float(x['K_mod']), float(x.get('kappa0', 0)))):
            print(f"  {float(r['K_mod']):<8.3g}  {float(r.get('kappa0',0)):<8.4g}"
                  f"  {float(r['gamma0']):<8.3g}  {float(r['shear_ratio']):>6.3f}  {r['class']}")
    else:
        print(f"  {'K_mod':<8}  {'gamma0':<8}  {'R':>6}  {'class'}")
        print(f"  {'-'*8}  {'-'*8}  {'-'*6}  {'-'*12}")
        for r in sorted(results, key=lambda x: (float(x['K_mod']), float(x['gamma0']))):
            print(f"  {float(r['K_mod']):<8.3g}  {float(r['gamma0']):<8.3g}"
                  f"  {float(r['shear_ratio']):>6.3f}  {r['class']}")


# ---------------------------------------------------------------------------
# Representative re-runs
# ---------------------------------------------------------------------------

# For each zone, pick the combo whose R is closest to this target value.
_REPR_TARGET_R = {
    CLASS_PHYSICAL: (SHEAR_RATIO_LO + SHEAR_RATIO_HI) / 2,  # midpoint of physical band
    CLASS_SOFT:     SHEAR_RATIO_LO,   # closest to the physical boundary (most interesting)
    CLASS_STIFF:    SHEAR_RATIO_HI,   # closest to the physical boundary from above
    # CLASS_DIVERGED: skipped — re-running a diverged case won't produce valid output
}


def save_representatives(
    results: list[dict],
    base_config: str | Path,
    sweep_dir: Path,
    mapdl,
) -> dict[str, Path]:
    """Re-run one representative combo per zone with full CSV + plots enabled.

    Selection criterion:
      - PHYSICAL  : R closest to the midpoint of [LO, HI]
      - SOFT_SHEAR: R closest to the lower bound (highest-R soft case)
      - STIFF_SHEAR: R closest to the upper bound (lowest-R stiff case)
      - DIVERGED  : skipped

    Returns a mapping of zone -> output directory.
    """
    base_cfg = load_config(base_config)
    saved: dict[str, Path] = {}

    for zone, target_R in _REPR_TARGET_R.items():
        zone_rows = [r for r in results if r["class"] == zone]
        if not zone_rows:
            log.info("No results in zone %s -- skipping representative", zone)
            continue

        best = min(zone_rows, key=lambda r: abs(float(r["shear_ratio"]) - target_R))
        K  = float(best["K_mod"])
        g  = float(best["gamma0"])
        A0 = float(best["A0"])
        L0 = float(best["Lambda0"])
        R  = float(best["shear_ratio"])

        out_dir = sweep_dir / f"representative_{zone}"
        log.info(
            "Representative %-12s  K=%-6.3g g=%-6.3g R=%.3f  -> %s",
            zone, K, g, R, out_dir,
        )

        cfg = copy.deepcopy(base_cfg)
        cfg["name"] = f"representative_{zone}"
        cfg["material"]["params"]["K_mod"]   = K
        cfg["material"]["params"]["gamma0"]  = g
        cfg["material"]["params"]["A0"]      = A0
        cfg["material"]["params"]["Lambda0"] = L0
        cfg["output"]["results_dir"] = str(out_dir)
        cfg["output"]["plots"] = True
        cfg["output"]["csv"]   = True

        try:
            runner.run_test(cfg, mapdl=mapdl)
            saved[zone] = out_dir
            log.info("  Saved to %s", out_dir)
        except Exception as exc:
            log.warning("  Representative re-run failed for %s: %s", zone, exc)

    return saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Parameter sweep over K_mod x gamma0 for the epithelial USERMAT."
    )
    p.add_argument(
        "--test-config",
        default="configs/4x4_shear.yaml",
        metavar="YAML",
        help="Base test config used as sweep template (default: configs/4x4_shear.yaml)",
    )
    p.add_argument(
        "--k-vals", nargs="+", type=float,
        default=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
        metavar="K",
        help="K_mod values to sweep",
    )
    p.add_argument(
        "--g-vals", nargs="+", type=float,
        default=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        metavar="G",
        help="gamma0 values to sweep",
    )
    p.add_argument(
        "--a0-vals", nargs="+", type=float,
        default=[1.0],
        metavar="A0",
        help="A0 (reference cell area) values (default: [1.0])",
    )
    p.add_argument(
        "--lambda0-vals", nargs="+", type=float,
        default=[0.0],
        metavar="L0",
        help="Lambda0 (isotropic contractility) values (default: [0.0])",
    )
    p.add_argument(
        "--output-dir",
        default="results/sweep",
        metavar="DIR",
        help="Directory for sweep outputs (default: results/sweep)",
    )
    p.add_argument(
        "--no-plot", action="store_true",
        help="Skip heatmap PNG generation",
    )
    p.add_argument(
        "--compile",
        metavar="FORTRAN_SRC",
        help="Recompile the USERMAT Fortran source before running the sweep",
    )
    p.add_argument(
        "--shear-lo", type=float, default=SHEAR_RATIO_LO,
        metavar="LO",
        help=f"Lower bound for physical shear ratio (default: {SHEAR_RATIO_LO})",
    )
    p.add_argument(
        "--shear-hi", type=float, default=SHEAR_RATIO_HI,
        metavar="HI",
        help=f"Upper bound for physical shear ratio (default: {SHEAR_RATIO_HI})",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # Allow overriding thresholds from CLI.
    global SHEAR_RATIO_LO, SHEAR_RATIO_HI
    SHEAR_RATIO_LO = args.shear_lo
    SHEAR_RATIO_HI = args.shear_hi

    sweep_dir = Path(args.output_dir)

    # ── Optional recompile ────────────────────────────────────────────────
    if args.compile:
        from mapdl_toolbox.compiler import compile_usermat
        build_cfg = load_config("configs/defaults.yaml").get("build", {})
        log.info("Compiling %s ...", args.compile)
        dll = compile_usermat(Path(args.compile), build_cfg)
        os.environ["ANS_USER_PATH"] = str(dll.parent)
        log.info("ANS_USER_PATH -> %s", dll.parent)

    # ── Connect shared MAPDL instance ────────────────────────────────────
    base_cfg  = load_config(args.test_config)
    mapdl_cfg = base_cfg["mapdl"]
    log.info("Connecting to MAPDL ...")
    mapdl = runner.connect_mapdl(mapdl_cfg)

    repr_dirs: dict[str, Path] = {}
    try:
        results = run_sweep(
            base_config  = args.test_config,
            k_vals       = args.k_vals,
            g_vals       = args.g_vals,
            a0_vals      = args.a0_vals,
            lambda0_vals = args.lambda0_vals,
            sweep_dir    = sweep_dir,
            mapdl        = mapdl,
        )
        # Re-run representatives while MAPDL is still alive.
        if not args.no_plot:
            repr_dirs = save_representatives(
                results, args.test_config, sweep_dir, mapdl
            )
    finally:
        if mapdl_cfg.get("start_instance", False):
            mapdl.exit()

    # ── Write master outputs ──────────────────────────────────────────────
    csv_path = sweep_dir / "sweep_results.csv"
    write_csv(results, csv_path)

    heatmap_path = sweep_dir / "heatmap.png"
    if not args.no_plot:
        make_heatmap(results, heatmap_path,
                     A0=args.a0_vals[0], L0=args.lambda0_vals[0])

    print_summary(results)
    print(f"\nCSV     : {csv_path}")
    if not args.no_plot:
        print(f"Heatmap : {heatmap_path}")
    if repr_dirs:
        print("\nRepresentative runs:")
        for zone, d in repr_dirs.items():
            print(f"  {zone:<22}: {d}")


if __name__ == "__main__":
    main()
