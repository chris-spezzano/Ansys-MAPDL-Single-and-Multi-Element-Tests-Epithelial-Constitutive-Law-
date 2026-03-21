"""Material definition helpers: TB,USER + TBPT, and USERMAT DLL env-var linking."""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def prepare_environment(mapdl_cfg: dict) -> None:
    """Set ``ANSYS_EM_USER`` if *usermat_dll* is configured in the YAML.

    Must be called **before** ``launch_mapdl()`` so the environment variable
    is inherited by the spawned MAPDL child process.

    When connecting to an already-running instance (``start_instance: false``)
    the variable cannot retroactively affect that process; a warning is logged.
    """
    dll_path = mapdl_cfg.get("usermat_dll")
    if not dll_path:
        return

    os.environ["ANSYS_EM_USER"] = str(dll_path)

    if not mapdl_cfg.get("start_instance", False):
        log.warning(
            "usermat_dll is set but start_instance=false — the MAPDL process is "
            "already running and ANSYS_EM_USER will not affect it. "
            "Restart MAPDL with the custom binary/DLL pre-loaded, or set "
            "start_instance: true and provide custom_bin."
        )
    else:
        log.info("ANSYS_EM_USER set to: %s", dll_path)


def apply_material(mapdl, mat_cfg: dict) -> None:
    """Dispatch to the correct material handler based on ``type`` in the config.

    Supported types
    ---------------
    USER
        Custom Fortran USERMAT routine (requires a compiled DLL linked into
        the MAPDL executable via ``exec_file`` / ``ANSYS_EM_USER``).
    ELASTIC
        Isotropic linear elasticity via ``MP,EX`` + ``MP,NUXY``.  No Fortran
        needed — useful for validating the toolbox infrastructure.
    """
    mat_type: str = mat_cfg["type"].upper()

    if mat_type == "USER":
        _apply_user(mapdl, mat_cfg)
    elif mat_type == "ELASTIC":
        _apply_elastic(mapdl, mat_cfg)
    else:
        raise NotImplementedError(
            f"Material type '{mat_cfg['type']}' is not supported. "
            "Use 'USER' (custom Fortran USERMAT) or 'ELASTIC' (linear isotropic)."
        )


def _apply_user(mapdl, mat_cfg: dict) -> None:
    """Issue ``TB,USER`` + ``TBDATA`` for a custom Fortran USERMAT routine."""
    mat_id: int = mat_cfg["id"]
    nparams: int = mat_cfg["nparams"]
    param_values: list = list(mat_cfg["params"].values())

    if len(param_values) != nparams:
        raise ValueError(
            f"Expected {nparams} material parameters "
            f"but got {len(param_values)}: {list(mat_cfg['params'].keys())}."
        )

    mapdl.tb("USER", mat_id, "", nparams)  # nparams → npts (4th arg)

    # TBDATA accepts at most 6 constants per call; chunk if nparams > 6.
    chunk_size = 6
    for chunk_start in range(0, len(param_values), chunk_size):
        chunk = param_values[chunk_start: chunk_start + chunk_size]
        mapdl.tbdata(chunk_start + 1, *chunk)

    log.debug(
        "Material %d (USER) defined with %d parameters: %s",
        mat_id, nparams, param_values,
    )


def _apply_elastic(mapdl, mat_cfg: dict) -> None:
    """Issue ``MP,EX`` + ``MP,NUXY`` for isotropic linear elasticity.

    Expected params keys: ``E`` (Young's modulus) and ``nu`` (Poisson's ratio).
    """
    mat_id: int = mat_cfg["id"]
    params: dict = mat_cfg["params"]

    E = params.get("E")
    nu = params.get("nu")

    if E is None or nu is None:
        raise ValueError(
            "ELASTIC material requires 'E' (Young's modulus) and 'nu' "
            f"(Poisson's ratio) in params. Got: {list(params.keys())}"
        )

    mapdl.mp("EX",   mat_id, E)
    mapdl.mp("NUXY", mat_id, nu)

    log.debug("Material %d (ELASTIC): E=%.4g, nu=%.4g", mat_id, E, nu)
