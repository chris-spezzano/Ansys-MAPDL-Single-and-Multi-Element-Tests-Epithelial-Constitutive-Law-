"""Single-test orchestrator: connects to MAPDL, builds model, solves, extracts results."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ansys.mapdl.core import launch_mapdl

from .config import load_config
from . import boundary, material, mesh, postproc, solver

log = logging.getLogger(__name__)


def run_test(
    config_path: str | Path | dict,
    mapdl=None,
) -> dict[str, Any]:
    """Run a single patch test defined by *config_path*.

    Parameters
    ----------
    config_path:
        Path to the per-test YAML config file **or** a pre-merged config dict
        (e.g. produced by the parameter sweep to avoid writing temp files).
    mapdl:
        An already-open PyMAPDL instance to reuse (e.g. shared across a
        batch run).  When provided the caller owns the lifecycle —
        ``exit()`` is **not** called on return.
        When *None* (default) a new connection is created internally;
        if ``start_instance: true`` it is automatically exited after the test.

    Returns
    -------
    dict
        Flat summary dict suitable for appending to a batch summary CSV.
    """
    if isinstance(config_path, dict):
        cfg = config_path
    else:
        cfg = load_config(config_path)
    Path(cfg["output"]["results_dir"]).mkdir(parents=True, exist_ok=True)

    mapdl_cfg = cfg["mapdl"]
    _owns_instance = mapdl is None

    if _owns_instance:
        material.prepare_environment(mapdl_cfg)
        mapdl = _connect(mapdl_cfg)

    try:
        # ── Preprocessor ─────────────────────────────────────────────────────
        mapdl.clear()
        mapdl.prep7()

        mesh.build_mesh(mapdl, cfg["mesh"])
        material.apply_material(mapdl, cfg["material"])
        boundary.apply_boundary_conditions(mapdl, cfg["mesh"], cfg["boundary_conditions"])

        mapdl.finish()

        # ── Solution ──────────────────────────────────────────────────────────
        solver.run_solution(mapdl, cfg["solver"])

        # ── Post-processing ───────────────────────────────────────────────────
        extracted = postproc.extract_results(mapdl, cfg["output"])
        summary = _build_summary(cfg, extracted)

        if cfg["output"].get("csv", True):
            postproc.write_csv(extracted, cfg["output"])

        if cfg["output"].get("plots", True):
            postproc.save_plots(mapdl, extracted, cfg["output"])

    finally:
        # Exit the MAPDL process only if we launched it ourselves.  For
        # pre-existing connections (start_instance: false) we deliberately
        # leave the server running for subsequent tests or interactive use.
        if _owns_instance and mapdl_cfg.get("start_instance", False):
            mapdl.exit()

    log.info(
        "Test '%s' complete — results in %s",
        cfg["name"], cfg["output"]["results_dir"],
    )
    return summary


# ── Internal helpers ──────────────────────────────────────────────────────────

def connect_mapdl(mapdl_cfg: dict):
    """Create a PyMAPDL connection from the *mapdl* section of a config dict.

    Exposed so that batch runners can open one shared connection when
    ``start_instance: false`` and pass it into repeated ``run_test`` calls.
    """
    return _connect(mapdl_cfg)


def _connect(mapdl_cfg: dict):
    kwargs: dict[str, Any] = {
        "start_instance": mapdl_cfg["start_instance"],
        "start_timeout": mapdl_cfg.get("timeout", 60),
    }
    if mapdl_cfg["start_instance"]:
        if mapdl_cfg.get("custom_bin"):
            kwargs["exec_file"] = mapdl_cfg["custom_bin"]
        if mapdl_cfg.get("working_dir"):
            kwargs["run_location"] = mapdl_cfg["working_dir"]
        # usermat_dll: set ANS_USER_PATH so MAPDL loads the shared DLL at startup
        if mapdl_cfg.get("usermat_dll"):
            import os
            dll_path = str(Path(mapdl_cfg["usermat_dll"]).parent)
            os.environ["ANS_USER_PATH"] = dll_path
            log.info("ANS_USER_PATH set to: %s", dll_path)
        # nproc: number of CPUs (default: PyMAPDL auto-selects).  Set to 1 to
        # force single-process mode — required when element-level results (stresses)
        # are needed in POST1, since distributed RST splits element data per rank.
        if mapdl_cfg.get("nproc"):
            kwargs["nproc"] = int(mapdl_cfg["nproc"])
        # -g suppresses the MAPDL GUI window; controlled by show_gui in YAML
        if not mapdl_cfg.get("show_gui", False):
            kwargs["additional_switches"] = "-g"
    else:
        kwargs["ip"] = "127.0.0.1"
        kwargs["port"] = mapdl_cfg["port"]

    log.info(
        "Connecting to MAPDL (start_instance=%s, port=%s, timeout=%ss)…",
        mapdl_cfg["start_instance"],
        mapdl_cfg.get("port", "auto"),
        kwargs["start_timeout"],
    )
    try:
        return launch_mapdl(**kwargs)
    except Exception as exc:
        raise ConnectionError(
            f"Could not connect to MAPDL on port {mapdl_cfg.get('port', 'N/A')}. "
            "Make sure MAPDL is running before calling this script.\n"
            "  Or set start_instance: true in your YAML to let PyMAPDL launch it.\n"
            f'  Verified binary: "C:Program Files\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\ansys252.exe"\n'
            f"Original error: {exc}"
        ) from exc


def _build_summary(cfg: dict, results: dict[str, np.ndarray]) -> dict[str, Any]:
    """Build a flat summary row from config metadata and result statistics."""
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
    }
    for qty, arr in results.items():
        a = np.asarray(arr)
        summary[f"max_{qty}"] = float(a.max())
        summary[f"min_{qty}"] = float(a.min())
    return summary
