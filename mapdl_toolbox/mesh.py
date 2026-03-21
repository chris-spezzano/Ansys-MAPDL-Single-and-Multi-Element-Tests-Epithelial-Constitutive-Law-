"""Parametric mesh builders for 2-D (and future 3-D) patch tests."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_SUPPORTED_2D = frozenset({"PLANE182"})
_SUPPORTED_3D = frozenset({"SOLID185"})


def build_mesh(mapdl, mesh_cfg: dict) -> None:
    """Dispatch to the appropriate mesh builder based on *element_type*."""
    elem = mesh_cfg["element_type"].upper()
    if elem in _SUPPORTED_2D:
        _build_2d(mapdl, mesh_cfg)
    elif elem in _SUPPORTED_3D:
        raise NotImplementedError(
            "3-D meshing (SOLID185) is not yet implemented. "
            "Set element_type to PLANE182 for 2-D patch tests."
        )
    else:
        raise ValueError(
            f"Unsupported element_type: '{elem}'. "
            f"Supported types: {sorted(_SUPPORTED_2D | _SUPPORTED_3D)}"
        )


def _build_2d(mapdl, cfg: dict) -> None:
    """Build a mapped NX × NY quad mesh over a rectangular domain [0,Lx]×[0,Ly].

    Uses RECTNG + LESIZE (per-edge seeding) + AMESH with mapped quad meshing.
    LESIZE is preferred over global ESIZE so that nx and ny can differ
    independently (non-square element grids are fully supported).
    """
    nx: int = int(cfg["nx"])
    ny: int = int(cfg["ny"])
    Lx: float = float(cfg["Lx"])
    Ly: float = float(cfg["Ly"])
    keyopt_3: int = int(cfg.get("keyopt_3", 0))

    # ── Element type ──────────────────────────────────────────────────────────
    mapdl.et(1, "PLANE182")
    mapdl.keyopt(1, 3, keyopt_3)

    # ── Geometry ──────────────────────────────────────────────────────────────
    mapdl.rectng(0, Lx, 0, Ly)

    # ── Mesh seeding ──────────────────────────────────────────────────────────
    # Use a tolerance relative to the smallest domain dimension to avoid
    # floating-point misses when selecting boundary lines by location.
    tol = min(Lx, Ly) * 1e-6

    # Horizontal edges (bottom Y=0 and top Y=Ly) → nx divisions along X.
    mapdl.lsel("S", "LOC", "Y", -tol, tol)
    mapdl.lsel("A", "LOC", "Y", Ly - tol, Ly + tol)
    mapdl.lesize("ALL", "", "", nx)

    # Vertical edges (left X=0 and right X=Lx) → ny divisions along Y.
    mapdl.lsel("S", "LOC", "X", -tol, tol)
    mapdl.lsel("A", "LOC", "X", Lx - tol, Lx + tol)
    mapdl.lesize("ALL", "", "", ny)

    mapdl.lsel("ALL")

    # ── Mesh: force regular quadrilateral mapped mesh ─────────────────────────
    mapdl.mshape(0, "2D")   # 0 = quadrilateral elements
    mapdl.mshkey(1)          # 1 = mapped meshing
    mapdl.amesh("ALL")

    log.info(
        "2-D mesh ready: %d×%d PLANE182 elements "
        "(keyopt_3=%d) over domain Lx=%.4g × Ly=%.4g",
        nx, ny, keyopt_3, Lx, Ly,
    )
