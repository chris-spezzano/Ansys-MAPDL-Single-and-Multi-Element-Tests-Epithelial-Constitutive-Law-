"""Stage 5 — Cyclic shear loading.

The UXTAB TABLE drives UX = mag * sin(2*pi*freq*t).
At t = n_cycles/freq the sine returns to 0, so the final max|UX| across
all nodes should be close to 0 (within 5% of amplitude).

Also verifies a GIF is produced.

Run:
    python tests/stage5_cyclic.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

cfg = load_config_extended(ROOT / "extensions" / "configs" / "cyclic_shear.yaml")
cfg["name"] = "stage5_cyclic"
cfg["output"]["results_dir"] = "results/stage5_cyclic"
# Elastic first so pass criterion is clean (no residual from D_r)
cfg["material"]["params"]["D_r"] = 0.0

mag  = float(cfg["boundary_conditions"]["magnitude"])

print("Running cyclic shear (D_r=0, 3 cycles) …")
r = run_test_extended(cfg)

# At the end of 3 full cycles sin returns to 0
final_ux = r.get("max_displacement_x", float("nan"))
ok_ux = abs(final_ux) < mag * 0.05
print(f"  {'PASS' if ok_ux else 'FAIL'}  final max_ux={final_ux:.6g}  "
      f"(expected ~0, amplitude={mag})")

gif_path = Path("results/stage5_cyclic/animation_displacement_x.gif")
ok_gif = gif_path.exists() and gif_path.stat().st_size > 1024
print(f"  {'PASS' if ok_gif else 'FAIL'}  GIF exists: {gif_path}"
      + (f"  ({gif_path.stat().st_size // 1024} KB)" if gif_path.exists() else "  (NOT FOUND)"))
if not ok_gif and not gif_path.exists():
    print("       Hint: check that Pillow is installed — pip install Pillow")

print()
all_pass = ok_ux and ok_gif
print("OVERALL: " + ("PASS" if all_pass else "FAIL — see individual checks above"))
