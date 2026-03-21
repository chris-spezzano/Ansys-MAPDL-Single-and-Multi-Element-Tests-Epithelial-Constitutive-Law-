"""Extended boundary condition presets.

Extends mapdl_toolbox.boundary with three additional presets:

  cyclic_shear  — sinusoidal shear via APDL TABLE (UX = A·sin(2π·f·t)).
                  Requires solver mode 'cyclic' in solver_extended.py.

  relaxation    — identical BCs to tension; the relaxation behaviour comes
                  from the M_ij state variables (D_r > 0).  Use solver
                  mode 'relaxation' to add a hold step after the ramp.

  creep         — force-controlled right-edge traction via SFE surface load
                  (PLANE182 face-2 = right face, CCW node ordering).
                  Use solver mode 'relaxation' or 'static' with a long hold.

All base presets (tension, compression, shear, biaxial) are transparently
forwarded to the original apply_boundary_conditions().
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mapdl_toolbox.boundary import (
    apply_boundary_conditions as _apply_base,
    _tension,
    _edge_tol,
    _nsel_edge,
)

log = logging.getLogger(__name__)

_BASE_PRESETS     = ("tension", "compression", "shear", "biaxial")
_EXTENDED_PRESETS = ("cyclic_shear", "relaxation", "creep", "substrate_adhesion")
_ALL_PRESETS      = _BASE_PRESETS + _EXTENDED_PRESETS


def apply_boundary_conditions(mapdl, mesh_cfg: dict, bc_cfg: dict) -> None:
    """Apply a BC preset — base or extended — to the current MAPDL model.

    Delegates base presets to mapdl_toolbox.boundary intact.
    New extended presets are handled here.
    """
    preset: str = bc_cfg["preset"].lower()
    mag:    float = float(bc_cfg["magnitude"])
    Lx:     float = float(mesh_cfg["Lx"])
    Ly:     float = float(mesh_cfg["Ly"])

    if preset not in _ALL_PRESETS:
        raise ValueError(
            f"Unknown BC preset '{preset}'. Valid options: {_ALL_PRESETS}"
        )

    mapdl.nsel("ALL")

    if preset in _BASE_PRESETS:
        _apply_base(mapdl, mesh_cfg, bc_cfg)
        return   # base already resets to ALL internally

    if preset == "cyclic_shear":
        _cyclic_shear(mapdl, Lx, Ly, mag, bc_cfg)
    elif preset == "relaxation":
        _relaxation(mapdl, Lx, Ly, mag)
    elif preset == "creep":
        _creep(mapdl, Lx, Ly, mag)
    elif preset == "substrate_adhesion":
        _substrate_adhesion(mapdl, Lx, Ly)

    mapdl.nsel("ALL")
    log.info("Extended BC '%s' applied (magnitude=%.4g, %.4g×%.4g)", preset, mag, Lx, Ly)


# ── Private implementations ───────────────────────────────────────────────────

def _cyclic_shear(mapdl, Lx: float, Ly: float, mag: float, bc_cfg: dict) -> None:
    """Sinusoidal shear via APDL TABLE: UX(t) = mag · sin(2π · freq · t).

    Creates a TIME-indexed APDL array called UXTAB, then prescribes it as
    the UX boundary condition on the top edge.  UY=0 on the top edge (pure
    simple shear kinematics).  Bottom edge is fully clamped.

    Extra bc_cfg keys
    -----------------
    frequency   : cycles per unit time (default 1.0)
    n_cycles    : number of complete cycles to cover (default 1)
    n_points    : table resolution per cycle (default 60)
    """
    tol       = _edge_tol(Lx, Ly)
    freq:     float = float(bc_cfg.get("frequency",  1.0))
    n_cycles: int   = int(bc_cfg.get("n_cycles",     1))
    pts_cycle: int  = int(bc_cfg.get("n_points",    60))

    n_pts: int = pts_cycle * n_cycles
    t_end: float = n_cycles / freq
    times   = np.linspace(0.0, t_end, n_pts)
    ux_vals = mag * np.sin(2.0 * np.pi * freq * times)

    # ── Build APDL TABLE ──────────────────────────────────────────────────
    mapdl.run(f"*DIM,UXTAB,TABLE,{n_pts},1,1,TIME,,")
    for idx, (t, u) in enumerate(zip(times, ux_vals), start=1):
        mapdl.run(f"UXTAB({idx},0)={t:.10g}")
        mapdl.run(f"UXTAB({idx},1)={u:.10g}")

    # ── BCs ───────────────────────────────────────────────────────────────
    _nsel_edge(mapdl, "Y", 0.0, tol)
    mapdl.d("ALL", "ALL", 0)

    _nsel_edge(mapdl, "Y", Ly, tol)
    mapdl.run("D,ALL,UX,%UXTAB%")   # table reference must go via run()
    mapdl.d("ALL", "UY", 0)

    log.info(
        "cyclic_shear: freq=%.3g Hz, %d cycles, %d table points, t_end=%.4g",
        freq, n_cycles, n_pts, t_end,
    )


def _relaxation(mapdl, Lx: float, Ly: float, mag: float) -> None:
    """Tension BCs for a stress-relaxation test.

    The actual relaxation behaviour is produced by D_r > 0 in the Fortran
    and the multi-step solver in solver_extended.run_relaxation_solution().
    The BC layout here is identical to the base tension preset.
    """
    _tension(mapdl, Lx, Ly, mag)


def _creep(mapdl, Lx: float, Ly: float, mag: float) -> None:
    """Force-controlled (load-controlled) right-edge traction.

    Applies a surface traction on the right face of all right-edge elements
    using SFE (PLANE182 face 2 = JK edge in CCW node ordering = right face).
    Magnitude is interpreted as nominal Cauchy stress [force per unit length]
    for unit out-of-plane thickness.

    Left edge: UX=0 (axial roller, same as tension).
    Corner (0,0): UY=0 (rigid-body rotation fix).
    Right edge: surface traction via SFE,ALL,2,PRES,,−mag
                (negative ANSYS pressure = tensile in +X).

    Note
    ----
    For accurate integration, PLANE182 elements must be created with standard
    CCW node ordering (the default for RECTNG + AMESH).  If face 2 does not
    align with the right edge, switch to face 1 or use nodal forces.
    """
    tol = _edge_tol(Lx, Ly)

    # Roller on left edge + corner pin (same as tension)
    _nsel_edge(mapdl, "X", 0.0, tol)
    mapdl.d("ALL", "UX", 0)
    mapdl.nsel("R", "LOC", "Y", -tol, tol)   # narrow to bottom-left node
    mapdl.d("ALL", "UY", 0)

    # Surface traction on right-edge elements (face 2)
    mapdl.nsel("ALL")
    mapdl.esel("S", "CENT", "X", Lx - tol, Lx + tol)
    mapdl.sfe("ALL", 2, "PRES", "", -mag)   # negative = tensile in ANSYS
    mapdl.allsel()


def _substrate_adhesion(mapdl, Lx: float, Ly: float) -> None:
    """Full substrate adhesion for a growing tissue monolayer.

    Constraints:
      • UX = UY = 0 on all bottom-edge nodes (Y = 0)

    The tissue is fully bonded to the substrate: it cannot lift off (UY)
    or slide laterally (UX) at the base.  Growth g_x > 1 tries to expand
    the bottom edge, but the clamp prevents it — this creates compressive
    σ_xx in the bottom row and shear stress that decays toward the free top
    surface.  Displacement builds from zero at the bottom to its maximum at
    the top-right free corner.
    """
    tol = _edge_tol(Lx, Ly)

    # Full no-slip clamp on the entire bottom edge
    _nsel_edge(mapdl, "Y", 0.0, tol)
    mapdl.d("ALL", "UY", 0)
    mapdl.d("ALL", "UX", 0)
    mapdl.nsel("ALL")

    log.info(
        "substrate_adhesion: UX=UY=0 on all bottom-edge nodes (full adhesion, no slip)"
    )
