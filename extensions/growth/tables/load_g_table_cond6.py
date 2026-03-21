"""Loader helper: imports G(t) lookup table for condition 6 into MAPDL.

Generated automatically by extensions/growth/export_g_table.py.

Usage inside your MAPDL session script::

    from extensions.growth.tables.load_g_table_cond6 import load_gtable
    load_gtable(mapdl)

The TABLE array 'GTABC6' will be available as a MAPDL parameter and can
be interrogated via USERMAT prop lookups or postprocessing scripts.
"""

from __future__ import annotations

N_ROWS   = 100
DAT_FILE = r"D:\\Projects\\MAPDL\\extensions\\growth\\tables\\g_table_cond6.dat"
DAT_DIR  = r"D:\\Projects\\MAPDL\\extensions\\growth\\tables"
TABLE_NAME = "GTABC6"


def load_gtable(mapdl) -> None:
    """Load the G(t) table into a running MAPDL session.

    Parameters
    ----------
    mapdl : ansys.mapdl.core.Mapdl
        Connected MAPDL instance.
    """
    # Allocate a TABLE array indexed by TIME (first dimension = n_rows data rows)
    # ANSYS TABLE format: *DIM,ParName,TABLE,iSize,jSize,kSize,Var1,Var2,Var3
    mapdl.run(f"*DIM,{TABLE_NAME},TABLE,{N_ROWS},1,1,TIME")

    # *TREAD loads a two-column (time, value) file.
    # The 4th argument is the file extension; 5th is the directory.
    mapdl.run(
        f"*TREAD,{TABLE_NAME},g_table_cond6,dat,{DAT_DIR}"
    )

    print(f"[load_gtable] {TABLE_NAME} loaded ({N_ROWS} time points)")
