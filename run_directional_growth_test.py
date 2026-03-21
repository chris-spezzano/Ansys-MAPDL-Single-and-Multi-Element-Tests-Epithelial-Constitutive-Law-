"""Directional growth MAPDL test — anisotropic Rodriguez G + substrate adhesion.

Runs a real MAPDL solve using usermat_growth_aniso.F (v4), extracts deformed
mesh + stress results at every substep, and produces an animated GIF showing:

  Panel A — Deformed mesh coloured by Von Mises stress (σ_VM)
             Nodes displaced by actual UX/UY; mesh edges drawn at deformed positions.
             The original (undeformed) mesh outline is shown as a faint reference.

  Panel B — σ_xx (axial stress in the growth direction)
             Reveals the build-up of X-direction eigenstress as g_x(t) grows.

  Panel C — Principal-stress ellipses on the deformed mesh
             Size encodes stress magnitude; orientation shows principal direction.
             Helps visualise the transition from isotropic stress (uniform circles)
             to uniaxial (elongated horizontal ellipses at the substrate clamp).

Growth parameters (from directional_growth.yaml):
  G_inf_x = 3.0   (prop 8)  — strong X growth, g_x → 3 as t → ∞
  G_inf_y = 1.0   (prop 10) — no Y growth
  tau_G   = 20.0  (prop 9)  — 95 % growth reached by t ≈ 60

Boundary conditions:
  substrate_adhesion — bottom edge UX = UY = 0;  top / left / right free

Output:
  docs/figures/directional_growth.gif

Prerequisites:
  1. Compile the aniso DLL:
       python extensions/compile_aniso.py
  2. Ensure MAPDL is running (or start_instance: true in the YAML).
  3. Activate the pymapdl_env conda environment.
  4. Run:
       python run_directional_growth_test.py

Optional flags:
  --no-gif     Skip GIF rendering (solve + extract only)
  --deform-scale FLOAT
               Displacement amplification for visualisation (default: auto)
  --config PATH
               Path to a different YAML config (default: directional_growth.yaml)
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from pathlib import Path

# Ensure MAPDL finds the compiled anisotropic-growth DLL before launching.
# The system ANS_USER_PATH may point to the DLL *file* path — MAPDL needs
# the *directory* path so it can locate usermatLib.dll automatically.
# Force-set to the directory (mirrors stage7_sweep.py).
os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import yaml

# ── Project root on sys.path ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from mapdl_toolbox.material import prepare_environment              # noqa: E402
from mapdl_toolbox.runner import connect_mapdl                      # noqa: E402
from mapdl_toolbox import mesh as _mesh_toolbox                     # noqa: E402
from extensions.boundary_extended import apply_boundary_conditions  # noqa: E402
from extensions.solver_extended import dispatch_solution            # noqa: E402

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Paths ─────────────────────────────────────────────────────────────────────
_CONFIGS_DIR = ROOT / "extensions" / "configs"
_DEFAULT_CFG = _CONFIGS_DIR / "directional_growth.yaml"
_EXTENDED_DEFAULTS = _CONFIGS_DIR / "defaults_extended.yaml"
_FIGURES_DIR = ROOT / "docs" / "figures"

# ── Dark theme colours ────────────────────────────────────────────────────────
_DARK_BG  = "#1a1a2e"
_PANEL_BG = "#16213e"
_GRID_C   = "#334455"
_TEXT_C   = "#ccddee"
_MESH_C   = "#445566"
_REF_C    = "#223344"   # undeformed mesh reference


# ══════════════════════════════════════════════════════════════════════════════
# Config loading
# ══════════════════════════════════════════════════════════════════════════════

def _load_config(cfg_path: Path) -> dict:
    """Merge config onto defaults_extended.yaml."""
    from mapdl_toolbox.config import _deep_merge
    with open(_EXTENDED_DEFAULTS) as fh:
        defaults = yaml.safe_load(fh)
    with open(cfg_path) as fh:
        overrides = yaml.safe_load(fh) or {}
    merged = _deep_merge(defaults, overrides)
    name = merged.get("name", "directional_growth")
    merged["output"]["results_dir"] = (
        merged["output"]["results_dir"].replace("{name}", name)
    )
    return merged


# ══════════════════════════════════════════════════════════════════════════════
# MAPDL mesh setup
# ══════════════════════════════════════════════════════════════════════════════

def _build_mesh(mapdl, mesh_cfg: dict) -> None:
    """Build a structured rectangular PLANE182 mesh."""
    nx  = int(mesh_cfg["nx"])
    ny  = int(mesh_cfg["ny"])
    Lx  = float(mesh_cfg["Lx"])
    Ly  = float(mesh_cfg["Ly"])
    k3  = int(mesh_cfg.get("keyopt_3", 0))

    mapdl.et(1, "PLANE182")
    mapdl.keyopt(1, 3, k3)      # 0 = plane stress
    # NOTE: Do NOT set MP,EX / MP,NUXY here — TB,USER provides the full
    # constitutive response and adding MP properties causes the initial
    # assembly to fail with "bisection key" errors in MAPDL 2025 R2.

    mapdl.rectng(0, Lx, 0, Ly)
    mapdl.lesize("ALL", "", "", nx)   # global seed — overridden per line below
    mapdl.lsel("S", "LOC", "X", 0, Lx)   # vertical lines
    mapdl.lesize("ALL", "", "", ny)
    mapdl.lsel("ALL")
    mapdl.amesh("ALL")
    mapdl.emodif("ALL", "MAT", 1)


# ══════════════════════════════════════════════════════════════════════════════
# Material setup (handles G_inf_y as prop 10)
# ══════════════════════════════════════════════════════════════════════════════

def _apply_material_aniso(mapdl, mat_cfg: dict) -> None:
    """Apply material with state vars and chunked TBDATA, including prop(10)."""
    nstatev: int = int(mat_cfg.get("nstatev", 0))
    nparams: int = int(mat_cfg["nparams"])
    mat_id:  int = int(mat_cfg["id"])

    if nstatev > 0:
        mapdl.tb("STATE", mat_id, "", nstatev)

    mapdl.tb("USER", mat_id, "", nparams)

    # Build ordered param list matching the prop(i) ordering
    param_keys = [
        "K_mod", "A0", "gamma0", "Lambda0",
        "kappa0", "D_r", "lambda_decay",
        "G_inf", "tau_G", "G_inf_y",
    ]
    params_dict = mat_cfg.get("params", {})
    values = [float(params_dict.get(k, 0.0)) for k in param_keys[:nparams]]

    # TBDATA accepts max 6 values per call; chunk accordingly
    for start in range(0, nparams, 6):
        chunk = values[start:start + 6]
        mapdl.tbdata(start + 1, *chunk)

    log.info(
        "Material %d: nparams=%d, nstatev=%d | G_inf_x=%.4g, tau_G=%.4g, G_inf_y=%.4g",
        mat_id, nparams, nstatev,
        params_dict.get("G_inf", 1.0),
        params_dict.get("tau_G", 1.0),
        params_dict.get("G_inf_y", params_dict.get("G_inf", 1.0)),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Post-processing: extract per-substep results
# ══════════════════════════════════════════════════════════════════════════════

def _get_node_coords(mapdl) -> np.ndarray:
    """Return (N, 2) array of reference node coordinates [X, Y]."""
    mapdl.nsel("ALL")
    result = mapdl.mesh.nodes          # (N, 3) array [x, y, z]
    return result[:, :2].copy()


def _get_node_ids(mapdl) -> np.ndarray:
    """Return 1-D array of node IDs (1-based, length N)."""
    return np.array(mapdl.mesh.nnum, dtype=int)


def _get_element_connectivity(mapdl) -> list[list[int]]:
    """Return list of element node ID lists (0-based index into node array)."""
    nnum = mapdl.mesh.nnum
    node_idx = {nid: i for i, nid in enumerate(nnum)}
    connectivity = []
    for elem_nodes in mapdl.mesh.elem:
        # PyMAPDL elem row format: [mat, type, real, csys, 0×4, elem_id, 0, node1..nodeN]
        # For PLANE182 (4-node), the 4 corner node IDs are the LAST 4 entries.
        conn = [node_idx[n] for n in elem_nodes[-4:] if n in node_idx]
        if len(conn) == 4:
            connectivity.append(conn)
    return connectivity


def _prnsol_to_array(text: str, n_node: int, col: int) -> np.ndarray:
    """Parse PRNSOL,S,COMP output and extract a single stress column.

    col=0→SX, 1→SY, 2→SZ, 3→SXY, 4→SYZ, 5→SZX
    Returns zeros if parsing fails (e.g. S data not available for this set).
    """
    out = np.zeros(n_node)
    node_vals: dict[int, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].lstrip("-").isdigit():
            try:
                nid = int(parts[0])
                val = float(parts[1 + col])
                node_vals[nid] = val
            except ValueError:
                pass
    for i, nid in enumerate(sorted(node_vals)):
        if i < n_node:
            out[i] = node_vals[nid]
    return out


def _etable_nodal_avg(mapdl, label: str, item: str, comp: str,
                      n_node: int, node_ids: np.ndarray) -> np.ndarray:
    """Average an element-table quantity to nodes via ESOL + nodal average.

    PLANE182 + TB,USER stores the returned stress(i) array at the element-
    integration-point level.  The standard nodal-averaging pipeline (PRNSOL/
    *VGET with NODE entity) is unavailable when OUTRES does not include σ_ij.
    We use ETABLE + ESOL to read per-element centroidal stress, then assign
    each node the mean of its surrounding elements.

    Parameters
    ----------
    label  : ETABLE label string (must be ≤ 8 chars)
    item   : ETABLE item  (e.g. 'S')
    comp   : ETABLE comp  (e.g. 'X', 'Y', 'XY', 'EQV')
    n_node : number of nodes
    node_ids: 1-D array of node IDs (length n_node, 1-based)

    Returns
    -------
    1-D float array of length n_node (nodal average stress component)
    """
    # ETABLE,label,SMISC is not useful for user-material; use LS item family.
    # For PLANE182 TB,USER the element solution stores results via ESOL.
    # ETABLE with item=S, comp=X/Y/XY works when OUTRES,ESOL was requested.
    mapdl.etable(label, item, comp)
    # *VGET element values into a temp array
    n_elem = int(mapdl.get("_NE_", "ELEM", 0, "COUNT"))
    if n_elem == 0:
        return np.zeros(n_node)
    mapdl.run(f"*DIM,_ETMP_,ARRAY,{n_elem}")
    mapdl.run(f"*VGET,_ETMP_(1),ELEM,1,ETAB,{label}")
    # Retrieve values into Python via get_array
    try:
        elem_vals = np.asarray(mapdl.parameters["_ETMP_"], dtype=float)
    except Exception:
        return np.zeros(n_node)
    # Build element→node connectivity from mesh
    try:
        nnum = np.asarray(mapdl.mesh.nnum, dtype=int)
        node_idx = {nid: i for i, nid in enumerate(nnum)}
        # Average element value over its connected nodes
        node_sum   = np.zeros(n_node)
        node_count = np.zeros(n_node, dtype=int)
        for ei, elem_row in enumerate(mapdl.mesh.elem):
            if ei >= len(elem_vals):
                break
            v = elem_vals[ei]
            if not np.isfinite(v):
                continue
            for nid in elem_row[:4]:
                idx = node_idx.get(int(nid), -1)
                if idx >= 0:
                    node_sum[idx]   += v
                    node_count[idx] += 1
        mask = node_count > 0
        node_sum[mask] /= node_count[mask]
        return node_sum
    except Exception:
        return np.zeros(n_node)


def extract_substep_results(mapdl, n_node: int) -> dict:
    """Extract UX, UY, SEQV, SX, SY, SXY at the current post-processing set.

    Returns dict with keys: ux, uy, seqv, sx, sy, sxy — each a 1-D array
    of length n_node ordered by node ID.

    PLANE182 + TB,USER: ETABLE with item=S is unavailable in MAPDL 2025 R2
    ("S data not available" warning).  nodal_component_stress() uses PRNSOL
    internally which reads from the same element-solution data written by the
    USERMAT routine and works correctly.
    """
    pp = mapdl.post_processing
    mapdl.allsel()
    mapdl.run("RSYS,0")

    ux = np.asarray(pp.nodal_displacement("X"), dtype=float)
    uy = np.asarray(pp.nodal_displacement("Y"), dtype=float)

    try:
        sx  = np.asarray(pp.nodal_component_stress("X"),  dtype=float)
        sy  = np.asarray(pp.nodal_component_stress("Y"),  dtype=float)
        sxy = np.asarray(pp.nodal_component_stress("XY"), dtype=float)
        seqv = np.sqrt(np.maximum(sx**2 + sy**2 - sx * sy + 3 * sxy**2, 0.0))
    except Exception:
        seqv = sx = sy = sxy = np.zeros(n_node)

    return {"ux": ux, "uy": uy, "seqv": seqv, "sx": sx, "sy": sy, "sxy": sxy}


# ══════════════════════════════════════════════════════════════════════════════
# Rendering helpers
# ══════════════════════════════════════════════════════════════════════════════

def _compute_deform_scale(ref_coords: np.ndarray, all_ux: list, all_uy: list,
                           target_frac: float = 0.30) -> float:
    """Auto-scale deformations so the maximum displacement ≈ target_frac × domain."""
    domain_size = max(float(np.ptp(ref_coords[:, 0])),
                      float(np.ptp(ref_coords[:, 1])), 1e-8)
    max_disp = max(
        (np.sqrt(ux**2 + uy**2).max() for ux, uy in zip(all_ux, all_uy)),
        default=1e-8,
    )
    if max_disp < 1e-12:
        return 1.0
    scale = (target_frac * domain_size) / max_disp
    # Don't amplify if displacements are already physically meaningful (> 5% of domain).
    # Cap at 50 to avoid noise amplification for nearly-rigid cases.
    if max_disp > 0.05 * domain_size:
        return 1.0
    return float(np.clip(scale, 1.0, 50.0))


def _deformed_coords(ref: np.ndarray, ux: np.ndarray, uy: np.ndarray,
                     scale: float) -> np.ndarray:
    """Return deformed (N, 2) node positions."""
    deformed = ref.copy()
    deformed[:, 0] += scale * ux
    deformed[:, 1] += scale * uy
    return deformed


def _principal_stress(sx: np.ndarray, sy: np.ndarray, sxy: np.ndarray):
    """Return (s1, s2, angle_deg) principal stresses and angle from +X axis."""
    avg   = 0.5 * (sx + sy)
    delta = 0.5 * (sx - sy)
    r     = np.sqrt(delta**2 + sxy**2)
    s1    = avg + r
    s2    = avg - r
    angle = np.degrees(0.5 * np.arctan2(sxy, delta + 1e-30))  # -90..+90
    return s1, s2, angle


def _elem_centroid(deformed_pos: np.ndarray, connectivity: list[list[int]]) -> np.ndarray:
    """Compute element centroids on the deformed mesh."""
    centroids = np.zeros((len(connectivity), 2))
    for k, conn in enumerate(connectivity):
        centroids[k] = deformed_pos[conn].mean(axis=0)
    return centroids


def _elem_average(nodal: np.ndarray, connectivity: list[list[int]]) -> np.ndarray:
    """Average a nodal quantity to element centres."""
    out = np.zeros(len(connectivity))
    for k, conn in enumerate(connectivity):
        out[k] = nodal[conn].mean()
    return out


def _draw_mesh(ax, deformed_pos: np.ndarray, connectivity: list[list[int]],
               values: np.ndarray, vmin: float, vmax: float,
               cmap: str = "inferno") -> None:
    """Draw filled quads coloured by element-average value."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)

    quads = []
    colors = []
    for k, conn in enumerate(connectivity):
        quad = deformed_pos[conn]          # (4, 2)
        quads.append(quad[[0, 1, 2, 3]])  # CCW quad corners
        colors.append(cmap_obj(norm(values[k])))

    col = PolyCollection(quads, facecolors=colors, edgecolors=_MESH_C,
                         linewidths=0.5, zorder=2)
    ax.add_collection(col)
    return col


def _draw_reference_outline(ax, ref_pos: np.ndarray, connectivity: list[list[int]]) -> None:
    """Draw the undeformed mesh outline as a faint reference."""
    from matplotlib.collections import PolyCollection
    quads = [ref_pos[conn] for conn in connectivity]
    col = PolyCollection(quads, facecolors="none",
                         edgecolors=_REF_C, linewidths=0.4,
                         linestyles="dashed", zorder=1, alpha=0.5)
    ax.add_collection(col)


def _draw_principal_ellipses(ax, centroids: np.ndarray, s1: np.ndarray,
                              s2: np.ndarray, angle: np.ndarray,
                              scale: float) -> None:
    """Draw principal-stress ellipses at element centroids.

    Ellipse size is proportional to the stress magnitude; colour encodes the
    ratio s1/s2 (red = uniaxial tension, cyan = biaxial).
    """
    max_stress = max(np.abs(s1).max(), np.abs(s2).max(), 1e-8)
    norm_scale = scale * 0.4

    orient_norm = plt.Normalize(vmin=-1, vmax=1)
    cmap_ratio  = plt.get_cmap("coolwarm")

    for k in range(len(centroids)):
        cx, cy = centroids[k]
        a_maj = norm_scale * abs(float(s1[k])) / max_stress
        a_min = norm_scale * abs(float(s2[k])) / max_stress
        a_maj = max(a_maj, norm_scale * 0.05)
        a_min = max(a_min, norm_scale * 0.05)

        # ratio: +1 = purely uniaxial (s1 >> s2), 0 = equal biaxial
        ratio = (abs(float(s1[k])) - abs(float(s2[k]))) / (
            abs(float(s1[k])) + abs(float(s2[k])) + 1e-12
        )
        colour = cmap_ratio(orient_norm(ratio))

        ell = Ellipse(
            xy=(cx, cy), width=a_maj * 2, height=a_min * 2,
            angle=float(angle[k]),
            edgecolor=colour, facecolor="none",
            linewidth=1.1, alpha=0.8, zorder=4,
        )
        ax.add_patch(ell)


def _setup_ax(ax, Lx: float, Ly: float, title: str, pad: float = 0.15,
              xlim: tuple | None = None, ylim: tuple | None = None) -> None:
    ax.set_facecolor(_PANEL_BG)
    ax.set_xlim(*(xlim if xlim else (-pad * Lx, Lx * (1 + pad))))
    ax.set_ylim(*(ylim if ylim else (-pad * Ly, Ly * (1 + pad))))
    ax.set_aspect("equal")
    ax.set_title(title, color=_TEXT_C, fontsize=9, pad=4)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)


def _render_frame(
    ref_pos: np.ndarray,
    connectivity: list[list[int]],
    ux: np.ndarray,
    uy: np.ndarray,
    seqv: np.ndarray,
    cfg: dict,
    time_val: float,
    G_inf_x: float,
    G_inf_y: float,
    tau_G: float,
    deform_scale: float,
    ux_vmax: float,
    uy_vmax: float,
    vm_vmax: float,
) -> plt.Figure:
    """Render a 2×2 frame: UX | UY (top row),  |u| | σ_VM (bottom row).

    Panel A — UX (lateral spreading): indicator of x-axis growth.
    Panel B — UY (vertical lifting):  indicator of y-axis growth.
    Panel C — |u| displacement magnitude: combined growth pattern.
    Panel D — Von Mises stress: elastic stress from growth constraint at pin.

    All panels use per-frame viewport so the mesh always fills the view —
    the progressive expansion is immediately visible as the axes grow each frame.
    Undeformed reference mesh drawn as dashed overlay for scale reference.
    """
    Lx = float(cfg["mesh"]["Lx"])
    Ly = float(cfg["mesh"]["Ly"])

    g_x = 1.0 + (G_inf_x - 1.0) * (1.0 - np.exp(-time_val / tau_G))
    g_y = 1.0 + (G_inf_y - 1.0) * (1.0 - np.exp(-time_val / tau_G))

    def_pos = _deformed_coords(ref_pos, ux, uy, deform_scale)

    # Per-frame viewport: always fits the current deformed mesh with padding.
    # This makes the tissue expansion immediately legible — each frame the axes
    # grow with the tissue, rather than showing a tiny mesh in a huge viewport.
    _pad = 0.12
    fr_xlim = (def_pos[:, 0].min() - _pad * Lx,
               def_pos[:, 0].max() + _pad * Lx)
    fr_ylim = (def_pos[:, 1].min() - _pad * Ly,
               def_pos[:, 1].max() + _pad * Ly)

    # Element-averaged quantities
    ux_elem   = _elem_average(ux,   connectivity)
    uy_elem   = _elem_average(uy,   connectivity)
    seqv_elem = _elem_average(seqv, connectivity)
    umag_elem = np.sqrt(ux_elem**2 + uy_elem**2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor(_DARK_BG)

    # ── Panel A (top-left): UX displacement ──────────────────────────────────
    ax = axes[0, 0]
    _setup_ax(ax, Lx, Ly, f"UX — lateral spread  (g_x={g_x:.3f})",
              xlim=fr_xlim, ylim=fr_ylim)
    _draw_reference_outline(ax, ref_pos, connectivity)
    _draw_mesh(ax, def_pos, connectivity, ux_elem,
               vmin=0.0, vmax=ux_vmax, cmap="plasma")
    sm_ux = plt.cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0.0, ux_vmax))
    sm_ux.set_array([])
    cb = fig.colorbar(sm_ux, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("UX", color=_TEXT_C, fontsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    # ── Panel B (top-right): UY displacement ──────────────────────────────────
    ax = axes[0, 1]
    _setup_ax(ax, Lx, Ly, f"UY — vertical lift  (g_y={g_y:.3f})",
              xlim=fr_xlim, ylim=fr_ylim)
    _draw_reference_outline(ax, ref_pos, connectivity)
    _draw_mesh(ax, def_pos, connectivity, uy_elem,
               vmin=0.0, vmax=uy_vmax, cmap="viridis")
    sm_uy = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0.0, uy_vmax))
    sm_uy.set_array([])
    cb2 = fig.colorbar(sm_uy, ax=ax, fraction=0.04, pad=0.03)
    cb2.set_label("UY", color=_TEXT_C, fontsize=8)
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    # ── Panel C (bottom-left): |u| magnitude ─────────────────────────────────
    ax = axes[1, 0]
    umag_vmax = np.sqrt(ux_vmax**2 + uy_vmax**2)
    _setup_ax(ax, Lx, Ly, "|u| — displacement magnitude",
              xlim=fr_xlim, ylim=fr_ylim)
    _draw_reference_outline(ax, ref_pos, connectivity)
    _draw_mesh(ax, def_pos, connectivity, umag_elem,
               vmin=0.0, vmax=umag_vmax, cmap="magma")
    sm_um = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0.0, umag_vmax))
    sm_um.set_array([])
    cb3 = fig.colorbar(sm_um, ax=ax, fraction=0.04, pad=0.03)
    cb3.set_label("|u|", color=_TEXT_C, fontsize=8)
    plt.setp(cb3.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    # ── Panel D (bottom-right): Von Mises stress ──────────────────────────────
    ax = axes[1, 1]
    _setup_ax(ax, Lx, Ly, "Von Mises stress  σ_VM",
              xlim=fr_xlim, ylim=fr_ylim)
    _draw_reference_outline(ax, ref_pos, connectivity)
    _draw_mesh(ax, def_pos, connectivity, seqv_elem,
               vmin=0.0, vmax=vm_vmax, cmap="inferno")
    sm_vm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0.0, vm_vmax))
    sm_vm.set_array([])
    cb4 = fig.colorbar(sm_vm, ax=ax, fraction=0.04, pad=0.03)
    cb4.set_label("σ_VM", color=_TEXT_C, fontsize=8)
    plt.setp(cb4.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    # ── Suptitle ──────────────────────────────────────────────────────────────
    disp_label = (f"disp×{deform_scale:.0f}" if deform_scale != 1.0
                  else "actual displacement")
    fig.suptitle(
        f"Directional tissue growth  |  t={time_val:.1f}  |  "
        f"G_inf_x={G_inf_x:.2f}  G_inf_y={G_inf_y:.2f}  τ_G={tau_G:.1f}  |  {disp_label}\n"
        "Dashed outline = undeformed 1×1 reference  |  substrate adhesion: UY=0 bottom, UX=0 at (0,0)",
        color="#eeeeff", fontsize=9, y=1.01,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.91, bottom=0.06,
                        hspace=0.32, wspace=0.32)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# GIF assembly
# ══════════════════════════════════════════════════════════════════════════════

def _frames_to_gif(frames_rgba: list[np.ndarray], out_path: Path,
                   fps: int = 5) -> None:
    """Save a list of RGBA uint8 arrays as an animated GIF via Pillow."""
    from PIL import Image
    imgs = [Image.fromarray(arr, mode="RGBA").convert("P", dither=0)
            for arr in frames_rgba]
    imgs[0].save(
        str(out_path),
        save_all=True,
        append_images=imgs[1:],
        loop=0,
        duration=int(1000 / fps),
        optimize=False,
    )
    size_kb = out_path.stat().st_size // 1024
    log.info("GIF saved → %s  (%d KB, %d frames)", out_path, size_kb, len(imgs))


# ══════════════════════════════════════════════════════════════════════════════
# Main solve + extract + render pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_directional_growth(cfg: dict, make_gif: bool = True,
                            deform_scale_override: float | None = None,
                            out_path: Path | None = None) -> Path | None:
    """Run the full MAPDL solve and produce the animated GIF.

    Parameters
    ----------
    cfg                    : merged config dict
    make_gif               : if False, solve and extract only (no rendering)
    deform_scale_override  : override auto-computed displacement scale
    out_path               : GIF output path (default: docs/figures/directional_growth.gif)
    """
    mapdl_cfg = cfg["mapdl"]
    mesh_cfg  = cfg["mesh"]
    sol_cfg   = cfg["solver"]
    params    = cfg["material"].get("params", {})

    G_inf_x = float(params.get("G_inf",   3.0))
    G_inf_y = float(params.get("G_inf_y", 1.0))
    tau_G   = float(params.get("tau_G",  20.0))

    # ── Connect / launch MAPDL ────────────────────────────────────────────────
    prepare_environment(mapdl_cfg)
    mapdl = connect_mapdl(mapdl_cfg)

    try:
        # ── Pre-processor ─────────────────────────────────────────────────────
        mapdl.clear()
        mapdl.prep7()

        _mesh_toolbox.build_mesh(mapdl, mesh_cfg)
        _apply_material_aniso(mapdl, cfg["material"])
        apply_boundary_conditions(mapdl, mesh_cfg, cfg["boundary_conditions"])

        mapdl.finish()  # clean PREP7 exit before solve

        # ── Solver ────────────────────────────────────────────────────────────
        log.info("Starting growth solve: t_final=%.1f, G_inf_x=%.3f, G_inf_y=%.3f, tau_G=%.1f",
                 sol_cfg.get("t_final", 100.0), G_inf_x, G_inf_y, tau_G)
        # Inject domain height so run_growth_solution can locate the top edge
        # for the fictitious pressure load (growth-only BCs need a non-zero
        # reference force to seed the Newton-Raphson initial assembly check).
        sol_cfg_exec = dict(sol_cfg)
        sol_cfg_exec["_mesh_Ly"] = float(mesh_cfg.get("Ly", 1.0))
        sol_cfg_exec["_mesh_Lx"] = float(mesh_cfg.get("Lx", 1.0))
        dispatch_solution(mapdl, sol_cfg_exec)

        # ── Post-processing ───────────────────────────────────────────────────
        mapdl.post1()

        # Fetch reference geometry here (safe in POST1, no risk of corrupting
        # material/BC state before SOLVE as when done in PREP7).
        ref_coords   = _get_node_coords(mapdl)
        connectivity = _get_element_connectivity(mapdl)

        # Find all solution sets (substeps)
        n_sets = mapdl.post_processing.nsets
        log.info("Post-processing %d solution sets", n_sets)

        all_results: list[tuple[float, dict]] = []
        # Probe: check what data types are available for user-material elements
        mapdl.run("SET,FIRST")
        mapdl.allsel()
        _t0 = float(np.atleast_1d(mapdl.post_processing.time_values)[0])
        log.info("First set: time=%.4f", _t0)
        # Iterate using FIRST/NEXT navigation to avoid SET load-step vs set-number ambiguity.
        mapdl.run("SET,FIRST")
        for _ in range(n_sets):
            # time_values returns all set times; current_set_time selects the active one
            _tv = mapdl.post_processing.time_values
            try:
                time_val = float(mapdl.post_processing.selected_time_step)
            except Exception:
                time_val = float(np.atleast_1d(_tv)[min(_, len(_tv) - 1)])
            res = extract_substep_results(mapdl, len(ref_coords))
            all_results.append((time_val, res))
            if _ < n_sets - 1:
                mapdl.run("SET,NEXT")

        log.info("Extracted %d substep results", len(all_results))

        if not make_gif or len(all_results) == 0:
            return None

        # ── Compute global colour limits across all substeps ──────────────────
        all_seqv = [r["seqv"] for _, r in all_results]
        all_ux   = [r["ux"]   for _, r in all_results]
        all_uy   = [r["uy"]   for _, r in all_results]

        vm_vmax  = float(np.percentile(np.concatenate(all_seqv), 99.0))
        ux_vmax  = float(np.percentile(np.concatenate(all_ux),   99.0))
        uy_vmax  = float(np.percentile(np.concatenate(all_uy),   99.0))
        vm_vmax  = max(vm_vmax, 1e-6)
        ux_vmax  = max(ux_vmax, 1e-6)
        uy_vmax  = max(uy_vmax, 1e-6)
        log.info("Colour limits — σ_VM: 0..%.4g  UX: 0..%.4g  UY: 0..%.4g",
                 vm_vmax, ux_vmax, uy_vmax)

        # Displacement scale
        if deform_scale_override is not None:
            deform_scale = float(deform_scale_override)
        else:
            deform_scale = _compute_deform_scale(ref_coords, all_ux, all_uy,
                                                  target_frac=0.30)
        log.info("Displacement scale factor: %.2f", deform_scale)

        # ── Render GIF ────────────────────────────────────────────────────────
        # Subsample: at most 40 frames to keep GIF size manageable
        max_frames = 40
        step = max(1, len(all_results) // max_frames)
        selected = all_results[::step]
        log.info("Rendering %d frames from %d substeps", len(selected), len(all_results))

        frames_rgba: list[np.ndarray] = []
        for time_val, res in selected:
            fig = _render_frame(
                ref_pos=ref_coords,
                connectivity=connectivity,
                ux=res["ux"], uy=res["uy"],
                seqv=res["seqv"],
                cfg=cfg,
                time_val=time_val,
                G_inf_x=G_inf_x,
                G_inf_y=G_inf_y,
                tau_G=tau_G,
                deform_scale=deform_scale,
                ux_vmax=ux_vmax,
                uy_vmax=uy_vmax,
                vm_vmax=vm_vmax,
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                        facecolor=_DARK_BG)
            plt.close(fig)
            buf.seek(0)
            from PIL import Image
            img = Image.open(buf).convert("RGBA")
            frames_rgba.append(np.asarray(img))

        # Save GIF
        if out_path is None:
            _FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            out_path = _FIGURES_DIR / "directional_growth.gif"

        _frames_to_gif(frames_rgba, out_path, fps=5)
        return out_path

    finally:
        if mapdl_cfg.get("start_instance", False):
            mapdl.exit()


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Directional growth MAPDL test.\n"
            "Runs usermat_growth_aniso.F with substrate-adhesion BCs and\n"
            "produces an animated GIF of the deforming, stressed tissue."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=Path, default=_DEFAULT_CFG,
        help=f"YAML config path (default: {_DEFAULT_CFG})",
    )
    parser.add_argument(
        "--no-gif", action="store_true",
        help="Solve and extract results without rendering the GIF.",
    )
    parser.add_argument(
        "--deform-scale", type=float, default=None,
        help="Manual displacement amplification factor (default: auto).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output GIF path (default: docs/figures/directional_growth.gif).",
    )
    args = parser.parse_args()

    cfg = _load_config(args.config)

    out = run_directional_growth(
        cfg,
        make_gif=(not args.no_gif),
        deform_scale_override=args.deform_scale,
        out_path=args.out,
    )
    if out is not None:
        print(f"\n[directional_growth] GIF ready → {out}")
    else:
        print("\n[directional_growth] Solve complete (no GIF requested).")


if __name__ == "__main__":
    _cli()
