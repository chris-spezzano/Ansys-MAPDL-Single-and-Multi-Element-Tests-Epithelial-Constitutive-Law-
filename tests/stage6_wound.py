"""Stage 6 — Wound healing (spatially-graded active contractility).

Compares two static runs:
  • lambda_decay = 0  (uniform Lambda0 — baseline, spatially homogeneous)
  • lambda_decay = 0.4 (Gaussian decay from origin — breaks field symmetry)

Pass criterion: max_displacement_y differs between the two runs by > 1e-6.
With zero prescribed displacement (magnitude=0) the Lambda gradient is the
only driving force, so even a small spatial variation should shift the field.

Run:
    python tests/stage6_wound.py
"""
import os
import sys
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

base_cfg = load_config_extended(ROOT / "extensions" / "configs" / "wound_healing.yaml")

print("Running UNIFORM Lambda0 (lambda_decay = 0) …")
cfg_u = copy.deepcopy(base_cfg)
cfg_u["material"]["params"]["lambda_decay"] = 0.0
cfg_u["name"] = "stage6_wound_uniform"
cfg_u["output"]["results_dir"] = "results/stage6_wound_uniform"
r_u = run_test_extended(cfg_u)

print("Running SPATIAL Lambda0 (lambda_decay = 0.4) …")
cfg_s = copy.deepcopy(base_cfg)
cfg_s["name"] = "stage6_wound_spatial"
cfg_s["output"]["results_dir"] = "results/stage6_wound_spatial"
r_s = run_test_extended(cfg_s)

print()
KEYS = ("max_displacement_x", "max_displacement_y", "max_displacement_norm")
any_diff = False
for key in KEYS:
    u    = r_u.get(key, float("nan"))
    s    = r_s.get(key, float("nan"))
    diff = abs(u - s)
    if diff > 1e-6:
        any_diff = True
    print(f"  {'DIFF' if diff > 1e-6 else 'same'}  {key:30s}  uniform={u:.6g}  spatial={s:.6g}  diff={diff:.2e}")

print()
print("OVERALL: " + ("PASS — spatial Lambda0 gradient alters the displacement field"
                     if any_diff else
                     "FAIL — spatial decay has no effect; check coords() in Fortran and lambda_decay > 0"))
