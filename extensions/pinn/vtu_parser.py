"""
PINN Pipeline — Step 1: VTU Frame Loader
=========================================

Teaching note — The Data Pipeline
----------------------------------
A neural network can only learn from numbers.  The VTU files coming out of
Chaste are binary XML meshes.  This module is the *translation layer* that
converts the raw mesh into physics-meaningful scalars and tensors.

What is a VTU file?
  VTK Unstructured Grid (.vtu).  Chaste stores each cell in the vertex model
  as a polygon element.  The file contains:
    - Points array  : 3-D coordinates of every vertex  (z = 0 for 2-D tissue)
    - Cells array   : polygon connectivity (vertex indices per polygon)
    - Cell data     : "target area", "Legacy Cell types", "Prolif Cell types"
  PyVista reads this with a single pv.read() call; no manual binary parsing.

Physical quantities extracted per cell
---------------------------------------
  A     area              — relates to areal Jacobian  J = A / A₀
  P     perimeter         — drives perimeter contractility in NH
  q     shape index       — q = P / √A   (jamming threshold q* ≈ 3.81)
                            q < q*  → solid (jammed)   q > q* → fluid (unjammed)
  M_ij  shape tensor      — 2×2 symmetric,  M_ij = Σ_e lₑ t̂_{e,i} t̂_{e,j} / P
                            its eigenvectors are the principal elongation axes
                            this is the microscale analogue of the USERMAT
                            state variables M_11, M_12, M_22

Units: Chaste NH natural units — A₀_NH = 1, K_NH = 50, Γ_NH = 1, Λ_cc varies.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pyvista as pv
from pathlib import Path


# ---------------------------------------------------------------------------
# Low-level polygon geometry helpers
# ---------------------------------------------------------------------------

def _polygon_area(pts: np.ndarray) -> float:
    """
    Shoelace (Gauss) formula for the signed area of a 2-D polygon.

      A = ½ |Σᵢ (xᵢ yᵢ₊₁ − xᵢ₊₁ yᵢ)|

    O(n), exact for any simple (non-self-intersecting) polygon.
    """
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _polygon_perimeter(pts: np.ndarray) -> float:
    """Sum of Euclidean edge lengths for a closed n-gon."""
    edges = np.roll(pts, -1, axis=0) - pts      # (n, 2)  edge displacement vectors
    return float(np.linalg.norm(edges, axis=1).sum())


def _edge_shape_tensor(pts: np.ndarray) -> np.ndarray:
    """
    2×2 edge-weighted shape tensor.

      M_ij = (1/P) Σ_edges  lₑ · t̂_{e,i} · t̂_{e,j}

    Each edge contributes its length lₑ times the outer product of its unit
    tangent t̂ₑ.  Normalising by P keeps tr(M) = 1.

    Physical meaning
    ----------------
    - tr(M) = 1                    (by construction)
    - λ₁ − λ₂ = anisotropy         (0 = isotropic hexagon, →1 = needle cell)
    - eigenvectors = elongation axes

    Connection to the MAPDL USERMAT
    ---------------------------------
    The state variables M_11, M_12, M_22 tracked by the upper-convected Maxwell
    ODE in the Fortran USERMAT are the components of this exact tensor averaged
    over the continuum volume element.  Here we compute the "ground truth" value
    directly from discrete vertex positions.
    """
    edges   = np.roll(pts, -1, axis=0) - pts             # (n, 2)
    lengths = np.linalg.norm(edges, axis=1)              # (n,)
    P       = lengths.sum()
    t_hat   = edges / (lengths[:, None] + 1e-12)         # unit tangents (n, 2)
    # einsum: Σ_e  lₑ t̂_{e,i} t̂_{e,j}  →  (2, 2)
    M = np.einsum('e,ei,ej->ij', lengths, t_hat, t_hat) / P
    return M


# ---------------------------------------------------------------------------
# Frame-level loader
# ---------------------------------------------------------------------------

def load_frame(vtu_path: str | Path) -> dict:
    """
    Load one Chaste VTU snapshot → per-cell geometry dictionary.

    PyVista handles the base64-encoded binary VTK format automatically.
    ``mesh.get_cell(i).point_ids`` returns the global vertex indices for cell i,
    which we store so later stages can reconstruct the mesh topology without
    a slow nearest-neighbour search.

    Returns
    -------
    frame : dict
        'timestep'      int                   — raw Chaste timestep from filename
        'n_cells'       int
        'n_vertices'    int
        'vertex_xy'     (N_pts, 2) float64    — all vertex positions
        'cells'         list[dict]            — per-cell records (see below)

    Per-cell dict keys
    ------------------
    'vertex_ids'          list[int]           — global indices into 'vertex_xy'
    'vertices'            (n_v, 2) float64    — ordered vertex coordinates
    'area'                float
    'perimeter'           float
    'shape_index'         float               q = P / √A
    'centroid'            (2,) float64
    'edge_shape_tensor'   (2, 2) float64      M_ij
    'cell_type'           int or None         — Legacy Cell types array
    'target_area'         float or None       — SimpleTargetAreaModifier value
    """
    # Suppress VTK's C++ error messages that get routed through the Python
    # root logger and PyVista UserWarning when reading malformed VTU files.
    # We detect and handle empty/corrupt files ourselves via the n_cells check.
    _vtk_logger = logging.getLogger('vtkmodules')
    _root_logger = logging.getLogger()
    _prev_vtk_level  = _vtk_logger.level
    _prev_root_level = _root_logger.level
    _vtk_logger.setLevel(logging.CRITICAL)
    # Temporarily raise root only if it hasn't been deliberately set below WARNING
    if _root_logger.level < logging.ERROR:
        _root_logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            mesh = pv.read(str(vtu_path))
    finally:
        _vtk_logger.setLevel(_prev_vtk_level)
        _root_logger.setLevel(_prev_root_level)

    if mesh.n_cells == 0:
        raise ValueError(
            f'Empty mesh (0 cells) in {Path(vtu_path).name}. '
            'This usually means the VTU file is an initial-condition '
            'placeholder that Chaste writes before the first simulation step.'
        )

    # Parse timestep from filename: "results_1200.vtu" → 1200
    try:
        timestep = int(Path(vtu_path).stem.rsplit('_', 1)[-1])
    except (ValueError, IndexError):
        timestep = None

    has_ctypes = 'Legacy Cell types' in mesh.cell_data
    has_tarea  = 'target area'        in mesh.cell_data
    ctype_arr  = mesh.cell_data['Legacy Cell types'] if has_ctypes else None
    tarea_arr  = mesh.cell_data['target area']        if has_tarea  else None

    vertex_xy = mesh.points[:, :2].copy()   # drop z = 0

    cells = []
    for i in range(mesh.n_cells):
        cell_obj    = mesh.get_cell(i)
        global_ids  = list(cell_obj.point_ids)          # global vertex indices
        pts         = vertex_xy[global_ids]              # (n_v, 2)

        A = _polygon_area(pts)
        P = _polygon_perimeter(pts)
        q = P / np.sqrt(max(A, 1e-12))

        cells.append({
            'vertex_ids'        : global_ids,
            'vertices'          : pts,
            'area'              : float(A),
            'perimeter'         : float(P),
            'shape_index'       : float(q),
            'centroid'          : pts.mean(axis=0),
            'edge_shape_tensor' : _edge_shape_tensor(pts),
            'cell_type'         : int(ctype_arr[i]) if has_ctypes else None,
            'target_area'       : float(tarea_arr[i]) if has_tarea  else None,
        })

    return {
        'timestep'   : timestep,
        'n_cells'    : mesh.n_cells,
        'n_vertices' : mesh.n_points,
        'vertex_xy'  : vertex_xy,
        'cells'      : cells,
    }


# ---------------------------------------------------------------------------
# Directory scanner
# ---------------------------------------------------------------------------

def scan_condition_dir(results_dir: str | Path, stride: int = 10) -> list[Path]:
    """
    Return sorted VTU paths for one simulation condition, sub-sampled by stride.

    Parameters
    ----------
    results_dir : path to ``results_from_time_0/``
    stride      : keep every n-th frame.
                  stride = 1  → all  ~271 frames  (full temporal resolution)
                  stride = 5  → ~55 frames         (good training coverage)
                  stride = 10 → ~28 frames          (rapid dev/debug)

    Teaching note
    -------------
    With dt_Chaste = 0.005 and SamplingTimestepMultiple = 100, consecutive
    VTU files are Δt = 0.005 × 100 = 0.5 natural time units apart.
    stride = 5 gives Δt_eff = 2.5 time units, sufficient to capture the
    jamming transition dynamics (~10–20 time unit timescale).
    """
    d = Path(results_dir)
    all_vtus = sorted(
        d.glob('results_*.vtu'),
        key=lambda p: int(p.stem.rsplit('_', 1)[-1]),
    )
    return all_vtus[::stride]


# ---------------------------------------------------------------------------
# Quick frame summary (used for visual sanity checks)
# ---------------------------------------------------------------------------

def frame_summary(frame: dict) -> dict:
    """
    Aggregate per-cell quantities into frame-level scalars.

    Returns a flat dict ready for building a pandas DataFrame row.
    """
    cells = frame['cells']
    if not cells:
        return {}

    areas        = np.array([c['area']         for c in cells])
    perimeters   = np.array([c['perimeter']     for c in cells])
    shape_idxs   = np.array([c['shape_index']   for c in cells])
    M_tensors    = np.stack([c['edge_shape_tensor'] for c in cells])  # (n_c, 2, 2)

    # Area-weighted mean shape tensor — a 2×2 "tissue anisotropy" descriptor
    w        = areas / areas.sum()
    M_mean   = np.einsum('c,cij->ij', w, M_tensors)

    return {
        'timestep'    : frame['timestep'],
        'n_cells'     : frame['n_cells'],
        'mean_area'   : float(areas.mean()),
        'mean_perim'  : float(perimeters.mean()),
        'mean_q'      : float(shape_idxs.mean()),
        'std_q'       : float(shape_idxs.std()),
        'M_11'        : float(M_mean[0, 0]),
        'M_12'        : float(M_mean[0, 1]),
        'M_22'        : float(M_mean[1, 1]),
        # Anisotropy λ₁ − λ₂ (elongation measure)
        'anisotropy'  : float(np.diff(np.linalg.eigvalsh(M_mean))[-1]),
    }
