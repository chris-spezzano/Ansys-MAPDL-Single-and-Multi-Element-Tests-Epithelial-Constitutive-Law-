"""Solution settings and execution."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def run_solution(mapdl, solver_cfg: dict) -> None:
    """Configure and execute a static structural solution."""
    mapdl.run("/SOLU")
    mapdl.antype("STATIC")

    nlgeom_flag = "ON" if solver_cfg.get("nlgeom", True) else "OFF"
    mapdl.nlgeom(nlgeom_flag)

    nsubst_cfg = solver_cfg.get("nsubst", {})
    initial: int = int(nsubst_cfg.get("initial", 10))
    maximum: int = int(nsubst_cfg.get("max", 100))
    minimum: int = int(nsubst_cfg.get("min", 1))
    mapdl.nsubst(initial, maximum, minimum)

    mapdl.outres("ALL", "ALL")
    mapdl.solve()
    mapdl.finish()

    log.info(
        "Static solution complete — nlgeom=%s, nsubst=(%d, %d, %d)",
        nlgeom_flag, initial, maximum, minimum,
    )
