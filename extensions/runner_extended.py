"""Extended single-test orchestrator.

Functionally identical to mapdl_toolbox.runner.run_test(), but wires in the
extended material, boundary, and solver modules from the extensions/ package.

Key differences from run_test()
--------------------------------
* Default config base is extensions/configs/defaults_extended.yaml
  (7 material params + nstatev=3 + solver.mode key).
* Calls apply_material_extended()  — issues TB,STATE when nstatev > 0.
* Calls boundary_extended.apply_boundary_conditions()  — supports
  cyclic_shear / relaxation / creep in addition to all base presets.
* Calls solver_extended.dispatch_solution()  — routes to relaxation or
  cyclic solver based on solver_cfg['mode'].

Usage
-----
    from extensions.runner_extended import run_test_extended
    summary = run_test_extended("extensions/configs/relaxation.yaml")

    # Or with a shared, pre-opened MAPDL instance:
    summary = run_test_extended(cfg_dict, mapdl=mapdl)
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ── sys.path bootstrap so imports work whether called directly or as a module ──
import sys
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ansys.mapdl.core import launch_mapdl  # noqa: E402

from mapdl_toolbox.config import _deep_merge  # deep_merge helper  # noqa: E402
from mapdl_toolbox import mesh, postproc       # unchanged modules  # noqa: E402
from mapdl_toolbox.material import prepare_environment  # env setup  # noqa: E402
from mapdl_toolbox.runner import connect_mapdl  # shared connection  # noqa: E402

from extensions.material_extended import apply_material_extended   # noqa: E402
from extensions.boundary_extended import apply_boundary_conditions  # noqa: E402
from extensions.solver_extended   import dispatch_solution          # noqa: E402

log = logging.getLogger(__name__)

_EXTENDED_DEFAULTS = Path(__file__).parent / "configs" / "defaults_extended.yaml"


# ── Config loader with custom default path ────────────────────────────────────

def load_config_extended(config_path: str | Path) -> dict[str, Any]:
    """Load a test YAML merged on top of defaults_extended.yaml."""
    with open(_EXTENDED_DEFAULTS) as fh:
        defaults: dict = yaml.safe_load(fh)
    with open(config_path) as fh:
        overrides: dict = yaml.safe_load(fh) or {}

    merged = _deep_merge(defaults, overrides)
    name: str = merged.get("name", "unnamed")
    merged["output"]["results_dir"] = (
        merged["output"]["results_dir"].replace("{name}", name)
    )
    return merged


# ── Main entry point ──────────────────────────────────────────────────────────

def run_test_extended(
    config_path: str | Path | dict,
    mapdl=None,
) -> dict[str, Any]:
    """Run a single test with the extended stack.

    Parameters
    ----------
    config_path:
        Path to a per-test YAML **or** a pre-merged config dict (e.g. from the
        kappa0 sweep).  When a path is given it is merged against
        defaults_extended.yaml (not the base defaults.yaml).
    mapdl:
        An existing PyMAPDL instance to reuse.  When *None* a new connection is
        launched and exited automatically after the test.
    """
    if isinstance(config_path, dict):
        cfg = config_path
    else:
        cfg = load_config_extended(config_path)

    Path(cfg["output"]["results_dir"]).mkdir(parents=True, exist_ok=True)

    mapdl_cfg   = cfg["mapdl"]
    _owns       = mapdl is None

    if _owns:
        prepare_environment(mapdl_cfg)
        mapdl = connect_mapdl(mapdl_cfg)

    try:
        # ── Pre-processor ─────────────────────────────────────────────────
        mapdl.clear()
        mapdl.prep7()

        mesh.build_mesh(mapdl, cfg["mesh"])
        apply_material_extended(mapdl, cfg["material"])          # TB,STATE + TB,USER
        apply_boundary_conditions(mapdl, cfg["mesh"], cfg["boundary_conditions"])

        mapdl.finish()

        # ── Solver ────────────────────────────────────────────────────────
        dispatch_solution(mapdl, cfg["solver"])                  # static/relax/cyclic

        # ── Post-processing ───────────────────────────────────────────────
        extracted = postproc.extract_results(mapdl, cfg["output"])
        summary   = _build_summary(cfg, extracted)

        if cfg["output"].get("csv", True):
            postproc.write_csv(extracted, cfg["output"])
        if cfg["output"].get("plots", True):
            postproc.save_plots(mapdl, extracted, cfg["output"])

        # Animated GIF — produced automatically for relaxation and cyclic
        # modes (they have meaningful time histories), or when explicitly
        # requested via output.animations: true in the YAML.
        # NOTE: animations defaults to null in the YAML, so .get() returns None
        # rather than falling back to the default — test for None explicitly.
        _solver_mode = cfg["solver"].get("mode", "static")
        _anim_setting = cfg["output"].get("animations")
        _wants_anim  = (_anim_setting if _anim_setting is not None
                        else _solver_mode in ("relaxation", "cyclic"))
        if _wants_anim:
            postproc.save_animation(
                mapdl,
                cfg["output"],
                qty=cfg["output"].get("animation_qty", "displacement_norm"),
                step_every=int(cfg["output"].get("animation_step_every", 1)),
                fps=int(cfg["output"].get("animation_fps", 12)),
                deform_scale=cfg["output"].get("deform_scale"),
            )

    finally:
        if _owns and mapdl_cfg.get("start_instance", False):
            mapdl.exit()

    log.info(
        "Extended test '%s' complete — %s",
        cfg["name"], cfg["output"]["results_dir"],
    )
    return summary


# ── Summary builder ───────────────────────────────────────────────────────────

def _build_summary(cfg: dict, results: dict[str, np.ndarray]) -> dict[str, Any]:
    """Flat summary row from config metadata + per-quantity statistics."""
    summary: dict[str, Any] = {
        "name":         cfg["name"],
        "element_type": cfg["mesh"]["element_type"],
        "nx":           cfg["mesh"]["nx"],
        "ny":           cfg["mesh"]["ny"],
        "Lx":           cfg["mesh"]["Lx"],
        "Ly":           cfg["mesh"]["Ly"],
        "preset":       cfg["boundary_conditions"]["preset"],
        "magnitude":    cfg["boundary_conditions"]["magnitude"],
        "nlgeom":       cfg["solver"]["nlgeom"],
        "solver_mode":  cfg["solver"].get("mode", "static"),
    }
    params = cfg["material"].get("params", {})
    for k, v in params.items():
        summary[f"param_{k}"] = v

    for qty, arr in results.items():
        a = np.asarray(arr)
        summary[f"max_{qty}"] = float(a.max())
        summary[f"min_{qty}"] = float(a.min())
    return summary
