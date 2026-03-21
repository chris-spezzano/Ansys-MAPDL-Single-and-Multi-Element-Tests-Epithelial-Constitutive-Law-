"""Stage 4 — Stress relaxation (D_r > 0).

Checks two things:
  4a. Both elastic (D_r=0) and viscoelastic (D_r=0.5) runs converge and
      reach the prescribed displacement magnitude.
  4b. A GIF is produced for the viscoelastic run.

The actual stress decay can only be inspected in the RST file or by reading
intermediate substep results — this script confirms the solver runs to
completion and the GIF is produced.

Run:
    python tests/stage4_relax.py
"""
import os
import sys
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

base_cfg = load_config_extended(ROOT / "extensions" / "configs" / "relaxation.yaml")
mag = float(base_cfg["boundary_conditions"]["magnitude"])

# ── 4a: elastic relaxation run (D_r = 0) ─────────────────────────────────────
print("Running ELASTIC relaxation (D_r = 0) …")
cfg_el = copy.deepcopy(base_cfg)
cfg_el["material"]["params"]["D_r"] = 0.0
cfg_el["name"] = "stage4_relax_elastic"
cfg_el["output"]["results_dir"] = "results/stage4_relax_elastic"
r_el = run_test_extended(cfg_el)

ux_el = r_el.get("max_displacement_x", float("nan"))
ok_el = abs(ux_el - mag) < mag * 0.05   # within 5% of prescribed mag
print(f"  {'PASS' if ok_el else 'FAIL'}  elastic max_ux={ux_el:.6g}  (expected ~{mag})")

# ── 4b: viscoelastic run (D_r = 0.5) generates GIF ───────────────────────────
print("Running VISCOELASTIC relaxation (D_r = 0.5) …")
cfg_rx = copy.deepcopy(base_cfg)
cfg_rx["name"] = "stage4_relax_Dr05"
cfg_rx["output"]["results_dir"] = "results/stage4_relax_Dr05"
r_rx = run_test_extended(cfg_rx)

ux_rx = r_rx.get("max_displacement_x", float("nan"))
ok_rx = abs(ux_rx - mag) < mag * 0.05
print(f"  {'PASS' if ok_rx else 'FAIL'}  viscoelastic max_ux={ux_rx:.6g}  (expected ~{mag})")

gif_path = Path("results/stage4_relax_Dr05/animation_displacement_norm.gif")
ok_gif = gif_path.exists() and gif_path.stat().st_size > 1024
print(f"  {'PASS' if ok_gif else 'FAIL'}  GIF exists: {gif_path}"
      + (f"  ({gif_path.stat().st_size // 1024} KB)" if gif_path.exists() else "  (NOT FOUND)"))

print()
all_pass = ok_el and ok_rx and ok_gif
print("OVERALL: " + ("PASS" if all_pass else "FAIL — see individual checks above"))
