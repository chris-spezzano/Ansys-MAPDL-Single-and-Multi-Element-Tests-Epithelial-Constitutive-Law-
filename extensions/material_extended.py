"""Extended material helper: adds TB,STATE declaration for usermat_extended.F.

Drop-in replacement for mapdl_toolbox.material.apply_material() when using the
extended Fortran model that tracks cell-shape state variables (M_ij).

Usage in runner_extended.py
---------------------------
    from extensions.material_extended import apply_material_extended
    apply_material_extended(mapdl, cfg["material"])

Extra YAML key
--------------
    material:
      nstatev: 3      # 0 (default) = no state vars; 3 = M11, M12, M22
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mapdl_toolbox.material import apply_material  # base implementation

log = logging.getLogger(__name__)


def apply_material_extended(mapdl, mat_cfg: dict) -> None:
    """Apply material with optional state-variable declaration (TB,STATE).

    When *mat_cfg* contains ``nstatev: N`` with N > 0, issues::

        TB,STATE,matid,,N

    before the standard ``TB,USER,matid,,nparams`` + ``TBDATA`` calls.
    The state variable count tells MAPDL how many double-precision values to
    persist per integration point across substeps — used by usermat_extended.F
    to store the cell shape tensor M_ij (ustatev 1..3).

    When ``nstatev`` is 0 (or absent) this call is identical to apply_material().
    """
    nstatev: int = int(mat_cfg.get("nstatev", 0))
    mat_id:  int = int(mat_cfg["id"])

    if nstatev > 0:
        # TB,STATE,MAT,NTEMP,NPTS — NPTS is the state variable count
        mapdl.tb("STATE", mat_id, "", nstatev)
        log.info(
            "Material %d: declared %d state variable(s) (TB,STATE)",
            mat_id, nstatev,
        )

    apply_material(mapdl, mat_cfg)
