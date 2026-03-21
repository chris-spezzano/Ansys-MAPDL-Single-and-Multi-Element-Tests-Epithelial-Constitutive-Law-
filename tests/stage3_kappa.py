"""Stage 3 — kappa0 effect.

kappa0 > 0 adds a deviatoric perimeter-stiffness term.  Under prescribed
displacement BCs this changes the interior stress field, which is reflected
in differences in displacement_y (Poynting-like lateral response) even
though displacement_x is prescribed identically.

Pass criterion:  at least one result quantity differs between kappa0=0 and
                 kappa0=0.1 by more than 1e-6.

Run:
    python tests/stage3_kappa.py
"""
import os
import sys
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from extensions.runner_extended import run_test_extended, load_config_extended

KEYS = ("max_displacement_x", "min_displacement_y", "max_displacement_y",
        "max_displacement_norm")

base_cfg = load_config_extended(ROOT / "extensions" / "configs" / "4x4_shear_extended.yaml")

print("Running kappa0 = 0.0 …")
cfg0 = copy.deepcopy(base_cfg)
cfg0["material"]["params"]["kappa0"] = 0.0
cfg0["name"] = "stage3_kappa0"
cfg0["output"]["results_dir"] = "results/stage3_kappa0"
r0 = run_test_extended(cfg0)

print("Running kappa0 = 0.1 …")
cfg1 = copy.deepcopy(base_cfg)
cfg1["material"]["params"]["kappa0"] = 0.1
cfg1["name"] = "stage3_kappa01"
cfg1["output"]["results_dir"] = "results/stage3_kappa01"
r1 = run_test_extended(cfg1)

print()
any_diff = False
for key in KEYS:
    v0   = r0.get(key, float("nan"))
    v1   = r1.get(key, float("nan"))
    diff = abs(v0 - v1)
    if diff > 1e-6:
        any_diff = True
    print(f"  {'DIFF' if diff > 1e-6 else 'same'}  {key:35s}  k=0: {v0:.8g}  k=0.1: {v1:.8g}  diff={diff:.2e}")

print()
print("OVERALL: " + ("PASS — kappa0 is affecting the solution"
                     if any_diff else
                     "FAIL — kappa0 has no effect; check prop(5) is being read"))
