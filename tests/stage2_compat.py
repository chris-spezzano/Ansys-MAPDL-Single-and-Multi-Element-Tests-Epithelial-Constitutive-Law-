"""Stage 2 — Backward compatibility.

The extended DLL with kappa0=D_r=lambda_decay=0 must produce results
that are machine-identical to the base model (difference < 1e-8).

Prerequisite: Stage 1 must have passed (extended DLL must be compiled).

Run:
    python tests/stage2_compat.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

from mapdl_toolbox.config import load_config
from mapdl_toolbox import runner
from extensions.runner_extended import run_test_extended

TOLERANCE = 1e-8
KEYS = ("max_displacement_x", "min_displacement_y", "max_displacement_y")

print("Loading base config …")
base_cfg = load_config(ROOT / "configs" / "4x4_shear.yaml")

print("Running BASE model …")
base_result = runner.run_test(base_cfg)

print("Running EXTENDED model (all new props = 0) …")
import copy
ext_cfg = copy.deepcopy(base_cfg)
ext_cfg["material"]["nparams"] = 7
ext_cfg["material"]["nstatev"] = 0
ext_cfg["material"]["params"]["kappa0"]       = 0.0
ext_cfg["material"]["params"]["D_r"]          = 0.0
ext_cfg["material"]["params"]["lambda_decay"] = 0.0
ext_cfg["name"] = "stage2_compat"
ext_cfg["output"]["results_dir"] = "results/stage2_compat"
ext_result = run_test_extended(ext_cfg)

print()
all_pass = True
for key in KEYS:
    b    = base_result[key]
    e    = ext_result[key]
    diff = abs(b - e)
    ok   = diff < TOLERANCE
    status = "PASS" if ok else "FAIL"
    if not ok:
        all_pass = False
    print(f"  {status}  {key:35s}  base={b:.10g}  ext={e:.10g}  diff={diff:.2e}")

print()
print("OVERALL: " + ("PASS — extended model is backward-compatible" if all_pass
                     else "FAIL — see mismatches above"))
