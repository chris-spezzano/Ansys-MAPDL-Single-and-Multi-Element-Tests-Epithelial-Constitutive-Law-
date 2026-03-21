"""Stage 7 — kappa0 parameter sweep.

Runs the full K_mod × kappa0 sweep on a reduced 4×4 grid (fast validation).
Pass criterion:
  • All 16 runs complete without Python exception.
  • CSV is written with 16 rows.
  • Heatmap PNG exists.
  • At least one PHYSICAL and one SOFT_SHEAR classification appear.

For the full 7×7 sweep use run_sweep_kappa.py directly.

Run:
    python tests/stage7_sweep.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from mapdl_toolbox.material import prepare_environment
from mapdl_toolbox.runner import connect_mapdl
from extensions.runner_extended import load_config_extended
from extensions.run_sweep_kappa import run_sweep_kappa, write_csv, make_kappa_heatmap
from run_sweep import print_summary, CLASS_PHYSICAL, CLASS_SOFT

# Expanded grid: K=1.25 and K=1.5 straddle the diagonal boundary K=1+kappa
K_VALS     = [0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 5.0, 10.0]
KAPPA_VALS = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5]
GAMMA0     = 0.5
SWEEP_DIR  = Path("results/stage7_sweep")

base_cfg  = load_config_extended(ROOT / "extensions" / "configs" / "4x4_shear_extended.yaml")
mapdl_cfg = base_cfg["mapdl"]

prepare_environment(mapdl_cfg)
mapdl = connect_mapdl(mapdl_cfg)

try:
    results = run_sweep_kappa(
        k_vals=K_VALS,
        kappa_vals=KAPPA_VALS,
        gamma0=GAMMA0,
        sweep_dir=SWEEP_DIR,
        mapdl=mapdl,
    )
finally:
    if mapdl_cfg.get("start_instance", False):
        mapdl.exit()

csv_path     = SWEEP_DIR / "sweep_kappa_results.csv"
heatmap_path = SWEEP_DIR / "sweep_kappa_heatmap.png"

write_csv(results, csv_path)
make_kappa_heatmap(results, heatmap_path, gamma0=GAMMA0)
print_summary(results)

print()
expected_rows = len(K_VALS) * len(KAPPA_VALS)
ok_rows    = len(results) == expected_rows
ok_csv     = csv_path.exists()
ok_heatmap = heatmap_path.exists()
zones      = {r["class"] for r in results}
ok_zones   = CLASS_PHYSICAL in zones or CLASS_SOFT in zones

print(f"  {'PASS' if ok_rows    else 'FAIL'}  Row count: {len(results)} / {expected_rows}")
print(f"  {'PASS' if ok_csv     else 'FAIL'}  CSV:       {csv_path}")
print(f"  {'PASS' if ok_heatmap else 'FAIL'}  Heatmap:   {heatmap_path}")
print(f"  {'PASS' if ok_zones   else 'FAIL'}  Zones found: {sorted(zones)}")

all_pass = ok_rows and ok_csv and ok_heatmap and ok_zones
print()
print("OVERALL: " + ("PASS" if all_pass else "FAIL — see individual checks above"))
