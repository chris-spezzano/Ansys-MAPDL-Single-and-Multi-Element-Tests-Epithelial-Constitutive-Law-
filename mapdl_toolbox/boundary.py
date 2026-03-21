"""Named boundary condition presets for 2-D patch tests.

All presets use NSEL location queries so boundary conditions are
mesh-density independent — no hardcoded node numbers anywhere.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_VALID_PRESETS = ("tension", "compression", "shear", "biaxial")


def apply_boundary_conditions(mapdl, mesh_cfg: dict, bc_cfg: dict) -> None:
    """Apply the named BC preset to the currently meshed model.

    All node selections are reset to ALL after the preset is applied so the
    model is in a clean state for the solver.
    """
    preset: str = bc_cfg["preset"].lower()
    mag: float = float(bc_cfg["magnitude"])
    Lx: float = float(mesh_cfg["Lx"])
    Ly: float = float(mesh_cfg["Ly"])

    if preset not in _VALID_PRESETS:
        raise ValueError(
            f"Unknown BC preset '{preset}'. Valid options: {_VALID_PRESETS}"
        )

    mapdl.nsel("ALL")

    if preset == "tension":
        _tension(mapdl, Lx, Ly, mag)
    elif preset == "compression":
        _tension(mapdl, Lx, Ly, -abs(mag))   # identical pattern, sign reversed
    elif preset == "shear":
        _shear(mapdl, Lx, Ly, mag)
    elif preset == "biaxial":
        _biaxial(mapdl, Lx, Ly, mag)

    mapdl.nsel("ALL")
    log.info(
        "BC preset '%s' applied (magnitude=%.4g, domain %.4g × %.4g)",
        preset, mag, Lx, Ly,
    )


# ── Private preset implementations ───────────────────────────────────────────

def _edge_tol(Lx: float, Ly: float) -> float:
    return min(Lx, Ly) * 1e-6


def _nsel_edge(mapdl, axis: str, coord: float, tol: float) -> None:
    """Select nodes on a domain boundary at *coord* ± *tol* along *axis*."""
    mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)


def _tension(mapdl, Lx, Ly, mag):
    """
    Uniaxial tension / compression along X.
      • Left edge  (X=0):  UX=0           (no lateral constraint)
      • Node at (0,0):     UY=0           (prevents rigid-body rotation)
      • Right edge (X=Lx): UX=mag         (UY left free)
    """
    tol = _edge_tol(Lx, Ly)

    # Pin UX on left edge only — leave UY free so Poisson contraction can develop
    _nsel_edge(mapdl, "X", 0.0, tol)
    mapdl.d("ALL", "UX", 0)

    # Anchor the bottom-left node in UY to remove the rigid body rotation mode
    mapdl.nsel("R", "LOC", "Y", -tol, tol)   # re-select only the bottom-left node
    mapdl.d("ALL", "UY", 0)

    _nsel_edge(mapdl, "X", Lx, tol)
    mapdl.d("ALL", "UX", mag)


def _shear(mapdl, Lx, Ly, mag):
    """
    Simple shear (pure mode — no lateral edge effect).
      • Bottom edge (Y=0):  UX=0, UY=0  (fully clamped)
      • Top edge    (Y=Ly): UX=mag, UY=0 (prescribed shear, no vertical drift)

    Fixing UY=0 on the top edge enforces pure simple shear kinematics and
    prevents the free-lateral-face traction imbalance that otherwise causes
    spurious vertical displacements at the top corners for any material with
    non-zero sigma_12 on the free faces.
    """
    tol = _edge_tol(Lx, Ly)

    _nsel_edge(mapdl, "Y", 0.0, tol)
    mapdl.d("ALL", "ALL", 0)

    _nsel_edge(mapdl, "Y", Ly, tol)
    mapdl.d("ALL", "UX", mag)
    mapdl.d("ALL", "UY", 0)


def _biaxial(mapdl, Lx, Ly, mag):
    """
    Equibiaxial tension.
      • Corner node (0,0):  UX=0, UY=0  (removes rigid-body modes)
      • Right edge  (X=Lx): UX=mag
      • Top edge    (Y=Ly): UY=mag
    """
    tol = _edge_tol(Lx, Ly)

    # Pin only the single corner node to prevent rigid-body translation/rotation
    # without over-constraining the biaxial field.
    mapdl.nsel("S", "LOC", "X", -tol, tol)
    mapdl.nsel("R", "LOC", "Y", -tol, tol)
    mapdl.d("ALL", "ALL", 0)

    _nsel_edge(mapdl, "X", Lx, tol)
    mapdl.d("ALL", "UX", mag)

    _nsel_edge(mapdl, "Y", Ly, tol)
    mapdl.d("ALL", "UY", mag)
