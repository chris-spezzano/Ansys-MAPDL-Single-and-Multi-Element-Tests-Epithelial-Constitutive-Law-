"""Extended solver modes for the epithelial USERMAT v2 model.

Complements mapdl_toolbox.solver (standard static one-step) with:

  relaxation  — two-step static analysis (ramp 0→1, hold 1→t_hold).
                Requires D_r > 0 in prop(6) for visible stress decay.

  cyclic      — quasi-static cyclic analysis driven by the UXTAB TABLE
                defined by boundary_extended._cyclic_shear().

  static      — delegates to the original run_solution() unchanged.

All modes are accessed via dispatch_solution(mapdl, solver_cfg), which reads
solver_cfg['mode'] (default 'static').
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mapdl_toolbox.solver import run_solution  # base implementation

log = logging.getLogger(__name__)


# ── Public entry point ────────────────────────────────────────────────────────

def dispatch_solution(mapdl, solver_cfg: dict) -> None:
    """Dispatch to the correct solver based on solver_cfg['mode'].

    mode='static'      → run_solution()           (base, unchanged)
    mode='relaxation'  → run_relaxation_solution() (ramp + hold)
    mode='cyclic'      → run_cyclic_solution()     (sinusoidal TABLE-driven)
    """
    mode: str = solver_cfg.get("mode", "static").lower()

    if mode == "static":
        run_solution(mapdl, solver_cfg)
    elif mode == "relaxation":
        run_relaxation_solution(mapdl, solver_cfg)
    elif mode == "cyclic":
        run_cyclic_solution(mapdl, solver_cfg)
    elif mode == "growth":
        run_growth_solution(mapdl, solver_cfg)
    else:
        raise ValueError(
            f"Unknown solver mode '{mode}'. "
            "Valid options: static, relaxation, cyclic, growth."
        )


# ── Relaxation solver ─────────────────────────────────────────────────────────

def run_relaxation_solution(mapdl, solver_cfg: dict) -> None:
    """Two-step static analysis for stress-relaxation experiments.

    Step 1 (TIME 0 → 1.0):  Ramp boundary displacement to the target value.
                              Uses nsubst from solver_cfg to resolve loading.
    Step 2 (TIME 1.0 → t_hold): Hold displacement constant.
                              Stress decays as M_ij relaxes toward I (D_r > 0).

    Without D_r > 0 the model is rate-independent and stress is constant in
    Step 2 — the ramp step still validates the elastic response.

    Additional solver_cfg keys
    --------------------------
    t_hold      : end time of the hold step (default 5.0)
    nsubst_hold : substeps in the hold step (default 20)
    """
    nsubst_cfg  = solver_cfg.get("nsubst", {})
    initial:     int   = int(nsubst_cfg.get("initial", 10))
    maximum:     int   = int(nsubst_cfg.get("max",    100))
    minimum:     int   = int(nsubst_cfg.get("min",      1))
    t_hold:      float = float(solver_cfg.get("t_hold",       5.0))
    nsubst_hold: int   = int(solver_cfg.get("nsubst_hold",   20))
    nlgeom_flag: str   = "ON" if solver_cfg.get("nlgeom", True) else "OFF"

    mapdl.run("/SOLU")
    mapdl.antype("STATIC")
    mapdl.nlgeom(nlgeom_flag)
    mapdl.outres("ALL", "ALL")   # must be set ONCE before all solves

    # ── Step 1: ramp 0 → 1 ───────────────────────────────────────────────
    # Two sequential SOLVE calls in one /SOLU block.  This is more reliable
    # than LSWRITE/LSSOLVE because OUTRES,ALL,ALL is active for both and
    # MAPDL writes every substep to the RST without the LS-file round-trip.
    mapdl.time(1.0)
    mapdl.nsubst(initial, maximum, minimum)
    mapdl.solve()

    # ── Step 2: hold 1 → t_hold ──────────────────────────────────────────
    # BCs are unchanged (displacement locked); only time advances while
    # M_ij relaxes under D_r.
    mapdl.time(t_hold)
    hold_max = max(nsubst_hold * 4, nsubst_hold + 1)
    hold_min = max(1, nsubst_hold // 4)
    mapdl.nsubst(nsubst_hold, hold_max, hold_min)
    mapdl.solve()

    mapdl.finish()

    log.info(
        "Relaxation solution: ramp (0→1, nsubst=%d) + hold (1→%.2f, nsubst=%d) | nlgeom=%s",
        initial, t_hold, nsubst_hold, nlgeom_flag,
    )


# ── Cyclic solver ─────────────────────────────────────────────────────────────

def run_cyclic_solution(mapdl, solver_cfg: dict) -> None:
    """Quasi-static cyclic solution for the cyclic_shear BC preset.

    Drives TIME from 0 to n_cycles/frequency, matching the UXTAB TABLE
    defined by boundary_extended._cyclic_shear().  The number of substeps
    is set high enough to resolve the sinusoidal waveform.

    Additional solver_cfg keys
    --------------------------
    frequency     : cycles per unit time — must match bc_cfg.frequency (default 1.0)
    n_cycles      : total cycles to solve — must match bc_cfg.n_cycles (default 1)
    nsubst_cycle  : substeps per cycle for waveform resolution (default 60)
    """
    freq:          float = float(solver_cfg.get("frequency",    1.0))
    n_cycles:      int   = int(solver_cfg.get("n_cycles",       1))
    nsubst_cycle:  int   = int(solver_cfg.get("nsubst_cycle",  60))
    nlgeom_flag:   str   = "ON" if solver_cfg.get("nlgeom", True) else "OFF"

    t_end:        float = n_cycles / freq
    total_subst:  int   = nsubst_cycle * n_cycles

    mapdl.run("/SOLU")
    mapdl.antype("STATIC")
    mapdl.nlgeom(nlgeom_flag)
    mapdl.time(t_end)
    # Allow up to 4× refinement while keeping minimum substeps reasonable
    mapdl.nsubst(total_subst, total_subst * 4, max(1, total_subst // 4))
    mapdl.outres("ALL", "ALL")
    mapdl.solve()
    mapdl.finish()

    log.info(
        "Cyclic solution: %.1f cycles @ %.3g Hz | t_end=%.4g | %d substeps | nlgeom=%s",
        n_cycles, freq, t_end, total_subst, nlgeom_flag,
    )


# ── Growth solver (Phase 2 — Rodriguez G) ────────────────────────────────────

def run_growth_solution(mapdl, solver_cfg: dict) -> None:
    """Transient-static growth simulation driven by usermat_growth.F.

    The Rodriguez growth tensor G(t) = g(t)·I is evaluated *inside Fortran*
    at every integration point via:

        g(t) = 1 + (G_inf - 1) * (1 - exp(-TIME / tau_G))

    where G_inf = prop(8), tau_G = prop(9).  No Python time-loop is needed —
    a single MAPDL SOLVE call advances TIME from 0 to t_final with MAPDL's
    own substep bisection.  OUTRES,ALL,ALL writes every substep so the G_ij
    state variables (ustatev 4–6) are available for the full time history.

    If solver_cfg contains a parent config dict (key 'parent_config') with a
    ``growth_surrogate.enabled: true`` section, G_inf and tau_G are resolved
    automatically via the RBF meta-surrogate before solving.

    Additional solver_cfg keys
    --------------------------
    t_final            : end time of the growth simulation (default 50.0)
    nsubst_growth      : initial substep count  (default 50)
    predictor          : enable substep predictor PRED,ON (default True)
    stabilize_factor   : STABILIZE,CONST,ENERGY factor (default 0 = off).
                         Adds pseudo-viscous nodal damping during NR iterations,
                         greatly reducing element-distortion divergence for large
                         growth stretches.  Values 1e-5 … 1e-3 are typical;
                         the converged solution is unaffected when factor << 1.
    fictitious_pressure       : pressure on top edge only (legacy, default 0)
    fictitious_bulk_pressure  : balanced inward pressure applied to all four
                                exterior faces simultaneously instead of just the
                                top edge.  Gives every element a non-zero NR
                                reference stress (scales with element volume),
                                more stable than single-face seeding.  The net
                                force is zero (hydrostatic compression), so
                                reaction forces on constrained faces absorb their
                                share without altering free-face displacements.
                                Requires _mesh_Lx and _mesh_Ly in solver_cfg.
    parent_config              : full config dict (optional) — surrogate resolution
    """
    # Optional: resolve G_inf/tau_G from surrogate when parent config is present
    parent_cfg = solver_cfg.get("parent_config")
    if parent_cfg is not None:
        try:
            from extensions.growth.g_meta_surrogate import resolve_growth_params
            resolve_growth_params(parent_cfg)
        except Exception as exc:
            log.warning("G meta-surrogate resolution skipped: %s", exc)

    t_final:       float = float(solver_cfg.get("t_final",        50.0))
    nsubst_growth: int   = int(solver_cfg.get("nsubst_growth",    50))
    nlgeom_flag:   str   = "ON" if solver_cfg.get("nlgeom", True) else "OFF"

    nsubst_cfg = solver_cfg.get("nsubst", {})
    maximum:   int = int(nsubst_cfg.get("max", nsubst_growth * 4))
    minimum:   int = int(nsubst_cfg.get("min", max(1, nsubst_growth // 10)))

    neqit: int = int(solver_cfg.get("neqit", 25))
    # Explicit force/disp convergence tolerances.  When growth is the sole
    # driver (no external forces), MAPDL's auto-scaled reference force can be
    # near zero, causing the "initial assembly bisection" failure.  Supplying
    # MINREF forces a non-trivial reference value.
    cnvtol_f: float = float(solver_cfg.get("cnvtol_f", 1e-4))
    cnvtol_u: float = float(solver_cfg.get("cnvtol_u", 1e-3))
    cnvtol_minref_f: float = float(solver_cfg.get("cnvtol_minref_f", 1e-6))

    # ── Stability options ─────────────────────────────────────────────────────
    predictor:        bool  = bool(solver_cfg.get("predictor",        True))
    stabilize_factor: float = float(solver_cfg.get("stabilize_factor", 0.0))

    # ── Fictitious loads to seed the NR reference force ───────────────────────
    # Option A (legacy): top-edge surface pressure only.
    fictitious_pressure: float = float(solver_cfg.get("fictitious_pressure", 0.0))
    fp_top_y:            float = float(solver_cfg.get("_mesh_Ly", 1.0))

    # Option B (bulk): balanced inward pressure on all four exterior faces.
    # Net force is zero (hydrostatic), so it does not alter free-face displacements
    # and is absorbed by reaction forces at constrained faces.  Provides a
    # spatially uniform NR reference stress (proportional to edge length, not
    # concentrated at one boundary), which is more stable for large growth.
    fictitious_bulk_pressure: float = float(solver_cfg.get("fictitious_bulk_pressure", 0.0))
    fp_Lx: float = float(solver_cfg.get("_mesh_Lx", 1.0))

    mapdl.run("/SOLU")
    mapdl.antype("STATIC")
    mapdl.nlgeom(nlgeom_flag)
    mapdl.neqit(neqit)
    # Force convergence: leave MINREF empty so MAPDL derives the reference from
    # the predominant load (reaction forces at constrained BCs or applied loads),
    # whichever is larger.  For growth-only problems the reaction forces can be
    # O(1) while the fictitious pressure is O(1e-4) — setting MINREF=1e-6 here
    # would produce a reference ≈ 1e-4 → absolute threshold ≈ 1e-8, causing the
    # free-surface growth residual (~0.87) to go unchecked and NR to falsely
    # converge at F≈I (zero displacement).
    mapdl.cnvtol("F", "", cnvtol_f, 2, "")
    mapdl.cnvtol("U", "", cnvtol_u, 2, "")

    # Substep predictor: uses the previous substep's displacement increment as
    # the initial iterate for the next one.  Reduces NR iteration count by ~30%
    # and keeps elements in the convergence basin for large growth increments.
    if predictor:
        mapdl.pred("ON")

    # Nonlinear energy stabilization: MAPDL adds a pseudo-viscous force
    # F_stab = factor * K_tangent * Δu at each iteration, damping out
    # oscillations that lead to element-distortion divergence.  The factor is
    # dimensionless relative to the tangent stiffness, so it is material-
    # parameter agnostic.  The force vanishes at convergence (Δu → 0) and
    # therefore does NOT affect the converged stress or displacement state.
    # Recommended range: 1e-5 (very mild) … 1e-3 (aggressive).
    if stabilize_factor > 0.0:
        mapdl.run(f"STABILIZE,CONST,ENERGY,{stabilize_factor:.3e}")
        log.info("Nonlinear stabilization: STABILIZE,CONST,ENERGY,%.2e", stabilize_factor)

    if fictitious_pressure > 0.0:
        # Top-edge only (legacy option).
        mapdl.nsel("S", "LOC", "Y", fp_top_y)
        mapdl.sf("ALL", "PRES", fictitious_pressure)
        mapdl.nsel("ALL")
        log.info(
            "Fictitious pressure %.2e on top edge (Y=%.4g) — single-face NR seed",
            fictitious_pressure, fp_top_y,
        )

    if fictitious_bulk_pressure > 0.0:
        # Balanced inward pressure on all four edges: Y=0, Y=Ly, X=0, X=Lx.
        # SF on a node selection applies only to element faces whose *all* nodes
        # lie in the selected set, so only the exposed exterior face is loaded.
        tol = min(fp_top_y, fp_Lx) * 1e-6
        for loc, axis, coord in [
            ("bottom", "Y", 0.0),
            ("top",    "Y", fp_top_y),
            ("left",   "X", 0.0),
            ("right",  "X", fp_Lx),
        ]:
            mapdl.nsel("S", "LOC", axis, coord - tol, coord + tol)
            mapdl.sf("ALL", "PRES", fictitious_bulk_pressure)
        mapdl.nsel("ALL")
        log.info(
            "Bulk fictitious pressure %.2e on all 4 faces "
            "(balanced hydrostatic — net force = 0)",
            fictitious_bulk_pressure,
        )

    mapdl.outres("ALL",  "ALL")   # write every substep for statevar post-processing
    mapdl.outres("ESOL", "ALL")   # explicitly request element solution (needed for TB,USER)
    mapdl.time(t_final)
    mapdl.nsubst(nsubst_growth, maximum, minimum)
    mapdl.solve()
    mapdl.finish()

    log.info(
        "Growth solution: TIME 0 → %.2f | nsubst=%d (max=%d, min=%d) | nlgeom=%s"
        " | neqit=%d | cnvtol_f=%.1e cnvtol_u=%.1e | predictor=%s | stabilize=%.2e",
        t_final, nsubst_growth, maximum, minimum, nlgeom_flag,
        neqit, cnvtol_f, cnvtol_u, predictor, stabilize_factor,
    )
