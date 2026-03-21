"""Post-processing: extract nodal displacements, write CSV, and save plots.

Plot saving attempts the PyMAPDL/PyVista native renderer first (good for
contour plots on the actual mesh geometry), and falls back to a simple
matplotlib line plot of nodal values if PyVista is unavailable or off-screen
rendering fails (e.g., headless CI environments).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Maps YAML quantity names to MAPDL displacement component identifiers.
_COMPONENT_MAP: dict[str, str] = {
    "displacement_x":    "X",
    "displacement_y":    "Y",
    "displacement_norm": "NORM",
}


def extract_results(mapdl, out_cfg: dict) -> dict[str, np.ndarray]:
    """Enter POST1, read the last result set, return per-node displacement arrays."""
    mapdl.post1()
    mapdl.set("LAST")

    quantities: list[str] = out_cfg.get("quantities", list(_COMPONENT_MAP.keys()))
    results: dict[str, np.ndarray] = {}

    for qty in quantities:
        component = _COMPONENT_MAP.get(qty)
        if component is None:
            log.warning("Unknown quantity '%s' — skipping.", qty)
            continue

        arr = np.asarray(mapdl.post_processing.nodal_displacement(component))
        results[qty] = arr
        log.info(
            "  %-24s min=%+.6g   max=%+.6g",
            qty, float(arr.min()), float(arr.max()),
        )

    return results


def write_csv(results: dict[str, np.ndarray], out_cfg: dict) -> Path:
    """Write per-node results to ``nodal_results.csv``; returns the file path."""
    results_dir = Path(out_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "nodal_results.csv"

    keys = list(results.keys())
    n_nodes = len(next(iter(results.values())))

    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node_index"] + keys)
        for i in range(n_nodes):
            writer.writerow([i] + [float(results[k][i]) for k in keys])

    log.info("CSV written → %s  (%d nodes, %d quantities)", csv_path, n_nodes, len(keys))
    return csv_path


def save_plots(mapdl, results: dict[str, np.ndarray], out_cfg: dict) -> list[Path]:
    """Save displacement contour PNGs and a deformed-shape overlay.

    Produces one contour PNG per requested quantity, plus a
    ``deformed_shape.png`` showing the mesh warped by its displacement
    field (scaled by ``output.deform_scale`` for visibility).
    """
    results_dir = Path(out_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for qty in out_cfg.get("quantities", list(_COMPONENT_MAP.keys())):
        component = _COMPONENT_MAP.get(qty)
        if component is None:
            continue

        fig_path = results_dir / f"{qty}.png"

        if _pyvista_plot(mapdl, component, fig_path):
            saved.append(fig_path)
        elif _matplotlib_plot(results, qty, fig_path):
            saved.append(fig_path)
        else:
            log.warning("Could not save plot for '%s'.", qty)

    # ── Deformed shape overlay ────────────────────────────────────────────────
    deform_scale = float(out_cfg.get("deform_scale", 10.0))
    deformed_path = results_dir / "deformed_shape.png"
    if _deformed_shape_plot(mapdl, results, deform_scale, deformed_path):
        saved.append(deformed_path)

    return saved


def _deformed_shape_plot(
    mapdl,
    results: dict[str, np.ndarray],
    scale: float,
    fig_path: Path,
) -> bool:
    """Save a deformed-shape PNG using PyVista warp_by_vector.

    Renders the undeformed mesh as a grey wireframe and the deformed
    mesh as a colour-mapped surface (coloured by displacement norm).
    The deformation is scaled by *scale* so small strains are visible.
    """
    try:
        import pyvista as pv
        import numpy as np

        pv.OFF_SCREEN = True

        # ── Gather node coordinates and displacement vectors ──────────────────
        nodes_xyz = mapdl.mesh.nodes                        # (N, 3) float array
        ux = np.asarray(results.get("displacement_x", np.zeros(len(nodes_xyz))))
        uy = np.asarray(results.get("displacement_y", np.zeros(len(nodes_xyz))))
        uz = np.zeros(len(nodes_xyz))                       # 2-D model: UZ = 0

        # PyMAPDL returns one value per MAPDL node index (size = max_node_id).
        # mapdl.mesh.nodes has one row per node in declaration order.  Match by
        # count — for a clean mapped mesh they are the same size.
        n = len(nodes_xyz)
        ux, uy, uz = ux[:n], uy[:n], uz[:n]
        disp_vectors = np.column_stack([ux, uy, uz])        # (N, 3)
        disp_norm    = np.linalg.norm(disp_vectors, axis=1)

        # ── Build an unstructured PyVista mesh from the MAPDL mesh ────────────
        mesh = mapdl.mesh._surf.copy(deep=True)             # pyvista surface
        node_ids = (mesh["ansys_node_num"].astype(int) - 1) # 0-based indices

        mesh.point_data["displacement"] = disp_vectors[node_ids]
        mesh.point_data["disp_norm"]    = disp_norm[node_ids]

        # ── Warp the mesh by displacement × scale factor ──────────────────────
        warped = mesh.warp_by_vector("displacement", factor=scale)

        # ── Render ────────────────────────────────────────────────────────────
        pl = pv.Plotter(off_screen=True, window_size=(1200, 800))
        pl.set_background("white")

        # Undeformed mesh — translucent grey wireframe
        pl.add_mesh(
            mesh,
            style="wireframe",
            color="grey",
            opacity=0.4,
            label="Undeformed",
        )
        # Deformed mesh — coloured by displacement norm
        pl.add_mesh(
            warped,
            scalars="disp_norm",
            cmap="jet",
            opacity=1.0,
            scalar_bar_args={"title": "|U| (m)"},
            label=f"Deformed (×{scale:.0f})",
        )
        pl.add_text(
            f"Deformed shape  (scale ×{scale:.0f})",
            position="upper_edge",
            font_size=12,
            color="black",
        )
        pl.camera_position = "xy"
        pl.screenshot(str(fig_path))
        pl.close()

        log.info("Deformed shape plot saved → %s  (scale ×%.0f)", fig_path, scale)
        return True

    except Exception as exc:
        log.debug("Deformed shape plot failed: %s", exc)
        return False


# ── Private plot helpers ──────────────────────────────────────────────────────

def _pyvista_plot(mapdl, component: str, fig_path: Path) -> bool:
    """Try to save a PyMAPDL mesh contour plot via PyVista."""
    try:
        mapdl.post_processing.plot_nodal_displacement(
            component,
            savefig=str(fig_path),
            off_screen=True,
        )
        log.info("Plot saved → %s", fig_path)
        return True
    except Exception as exc:
        log.debug("PyVista plot failed for component '%s': %s", component, exc)
        return False


def _matplotlib_plot(
    results: dict[str, np.ndarray], qty: str, fig_path: Path
) -> bool:
    """Fallback: save a simple per-node scalar line plot using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arr = results.get(qty)
        if arr is None:
            return False

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(arr, "o-", markersize=3, linewidth=0.8)
        ax.set_xlabel("Node index")
        ax.set_ylabel(qty.replace("_", " "))
        ax.set_title(qty.replace("_", " ").title())
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        fig.savefig(str(fig_path), dpi=150)
        plt.close(fig)

        log.info("Fallback matplotlib plot saved → %s", fig_path)
        return True
    except Exception as exc:
        log.debug("Matplotlib fallback failed for '%s': %s", qty, exc)
        return False


# ── Animated GIF ──────────────────────────────────────────────────────────────

def save_animation(
    mapdl,
    out_cfg: dict,
    qty: str = "displacement_norm",
    step_every: int = 1,
    fps: int = 12,
    deform_scale: float | None = None,
) -> Path | None:
    """Save an animated GIF stepping through every stored result set in the RST.

    Loops over all substeps written to POST1 (OUTRES,ALL,ALL) and renders a
    deformed-mesh frame per substep, producing a GIF that shows the full
    time history.  Works for static multi-step, relaxation, and cyclic runs.

    Parameters
    ----------
    mapdl : PyMAPDL instance (must still be live; called *before* mapdl.exit()).
    out_cfg : the ``output:`` block from the merged config dict.
    qty : displacement quantity to use as the colour scalar (default: displacement_norm).
    step_every : keep every N-th result set to limit GIF size (default: 1 = all).
    fps : frames per second in the output GIF (default: 12).
    deform_scale : displacement scale factor for warp; if None uses out_cfg['deform_scale'].

    Returns
    -------
    Path to the saved GIF, or None if rendering failed.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib.cm as cm
        from matplotlib.patches import Polygon
        from matplotlib.collections import PatchCollection
        import numpy as np
    except ImportError:
        log.warning("matplotlib not available — animation skipped")
        return None

    results_dir = Path(out_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    gif_path = results_dir / f"animation_{qty}.gif"

    scale = float(deform_scale if deform_scale is not None
                  else out_cfg.get("deform_scale", 10.0))
    component = _COMPONENT_MAP.get(qty, "NORM")

    try:
        mapdl.post1()
    except Exception:
        pass  # already in POST1

    # ── Discover available result sets via APDL *GET (reliable in gRPC mode) ──
    try:
        set_list_out = mapdl.run("SET,LIST")
        n_sets = int(float(mapdl.get("_NANIM_", "ACTIVE", 0, "SET", "NSET")))
    except Exception as _e:
        n_sets = _count_result_sets(mapdl)

    if n_sets == 0:
        log.warning("No result sets found — animation skipped")
        return None

    indices = list(range(1, n_sets + 1, max(1, step_every)))
    log.info("Animation: %d frames from %d result sets (qty=%s, scale=×%.0f)",
             len(indices), n_sets, qty, scale)

    # ── Collect global colour limits over all frames ──────────────────────────
    node_coords, elem_conn = _get_mesh_topology(mapdl)
    all_vals = []
    all_times = []
    for i in indices:
        try:
            mapdl.set(nset=i)   # nset= accesses by sequence number, not load step
            t_val = float(mapdl.get("_TVAL_", "ACTIVE", 0, "SET", "TIME"))
            vals = np.asarray(mapdl.post_processing.nodal_displacement(component))
            all_vals.append(vals)
            all_times.append(t_val)
        except Exception:
            all_vals.append(None)
            all_times.append(float(i))

    valid = [v for v in all_vals if v is not None]
    if not valid:
        log.warning("Could not read any result sets — animation skipped")
        return None
    vmin = float(min(v.min() for v in valid))
    vmax = float(max(v.max() for v in valid))
    if abs(vmax - vmin) < 1e-14:
        vmax = vmin + 1.0   # prevent degenerate colourbar

    cmap_obj = cm.get_cmap("jet")
    norm_obj  = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # ── Fixed axis limits from maximally-deformed frame ───────────────────────
    # Compute the worst-case deformed bounding box across ALL frames so that
    # the viewport is constant — fixed nodes stay fixed, only displaced nodes
    # visibly move between frames.
    _all_ux = []
    _all_uy = []
    for i in indices:
        try:
            mapdl.set(nset=i)
            _all_ux.append(np.asarray(mapdl.post_processing.nodal_displacement("X")))
            _all_uy.append(np.asarray(mapdl.post_processing.nodal_displacement("Y")))
        except Exception:
            pass

    if _all_ux:
        _ux_max = np.max(np.abs(np.stack(_all_ux)), axis=0)
        _uy_max = np.max(np.abs(np.stack(_all_uy)), axis=0)
        _n = len(node_coords)
        _ux_max = _ux_max[:_n];  _uy_max = _uy_max[:_n]
        _x_def = node_coords[:_n, 0] + scale * _ux_max
        _y_def = node_coords[:_n, 1] + scale * _uy_max
        _x_neg = node_coords[:_n, 0] - scale * _ux_max
        _y_neg = node_coords[:_n, 1] - scale * _uy_max
        _pad = 0.05 * max(np.ptp(node_coords[:_n, 0]), np.ptp(node_coords[:_n, 1]), 1e-9)
        _xlim = (min(_x_neg.min(), node_coords[:_n, 0].min()) - _pad,
                 max(_x_def.max(), node_coords[:_n, 0].max()) + _pad)
        _ylim = (min(_y_neg.min(), node_coords[:_n, 1].min()) - _pad,
                 max(_y_def.max(), node_coords[:_n, 1].max()) + _pad)
    else:
        _n = len(node_coords)
        _pad = 0.05
        _xlim = (node_coords[:_n, 0].min() - _pad, node_coords[:_n, 0].max() + _pad)
        _ylim = (node_coords[:_n, 1].min() - _pad, node_coords[:_n, 1].max() + _pad)

    # ── Render frames ─────────────────────────────────────────────────────────
    frames: list = []
    for result_idx, vals, t_val in zip(indices, all_vals, all_times):
        if vals is None:
            continue

        # Displacements for warping (already at correct set from colour-limits loop)
        try:
            mapdl.set(nset=result_idx)   # nset= accesses by sequence number
            ux_arr = np.asarray(mapdl.post_processing.nodal_displacement("X"))
            uy_arr = np.asarray(mapdl.post_processing.nodal_displacement("Y"))
        except Exception:
            ux_arr = np.zeros(len(node_coords))
            uy_arr = np.zeros(len(node_coords))

        n = len(node_coords)
        ux_arr = ux_arr[:n]
        uy_arr = uy_arr[:n]
        vals   = vals[:n]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.set_aspect("equal")
        ax.set_axis_off()

        # Draw deformed elements as filled polygons
        patches = []
        patch_vals = []
        for conn in elem_conn:
            node_ids = [c for c in conn if c < n]
            if len(node_ids) < 3:
                continue
            xy_def = np.array([
                [node_coords[k, 0] + scale * ux_arr[k],
                 node_coords[k, 1] + scale * uy_arr[k]]
                for k in node_ids
            ])
            patches.append(Polygon(xy_def, closed=True))
            patch_vals.append(float(np.mean(vals[node_ids])))

        pc = PatchCollection(patches, cmap=cmap_obj, norm=norm_obj,
                             edgecolors="k", linewidths=0.3)
        pc.set_array(np.array(patch_vals))
        ax.add_collection(pc)
        # Fixed viewport — keeps undeformed nodes stationary across all frames
        ax.set_xlim(_xlim)
        ax.set_ylim(_ylim)

        plt.colorbar(pc, ax=ax, fraction=0.03, pad=0.02,
                     label=qty.replace("_", " "))
        ax.set_title(
            f"{qty.replace('_', ' ')}  t={t_val:.4g}  (warp ×{scale:.0f})",
            fontsize=9,
        )
        fig.tight_layout(pad=0.5)

        # Render to numpy array
        fig.canvas.draw()
        # buffer_rgba() replaces tostring_rgb() (removed in matplotlib 3.8)
        rgba = np.asarray(fig.canvas.buffer_rgba())          # H×W×4 uint8
        frame_arr = rgba[:, :, :3]                           # drop alpha → H×W×3
        frames.append(frame_arr)
        plt.close(fig)

    if not frames:
        log.warning("No frames rendered — animation skipped")
        return None

    # ── Write GIF via PIL (Pillow) ────────────────────────────────────────────
    try:
        from PIL import Image
        pil_frames = [Image.fromarray(f) for f in frames]
        duration_ms = max(1, int(1000 / fps))
        pil_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        log.info("GIF saved → %s  (%d frames @ %d fps)", gif_path, len(frames), fps)
        return gif_path
    except ImportError:
        log.warning(
            "Pillow not installed — cannot write GIF.  "
            "Install it with: pip install Pillow"
        )
        return None
    except Exception as exc:
        log.warning("GIF write failed: %s", exc)
        return None


# ── Animation helpers ─────────────────────────────────────────────────────────

def _count_result_sets(mapdl) -> int:
    """Count available result sets by stepping through sequence numbers."""
    count = 0
    try:
        mapdl.set(nset=1)
        count = 1
        while True:
            mapdl.set(nset=count + 1)
            count += 1
    except Exception:
        pass
    return count


def _get_mesh_topology(mapdl):
    """Return (node_coords, elem_conn) for the current mesh.

    node_coords : (N, 3) float array — node XYZ in declaration order.
    elem_conn   : list of int arrays  — 0-based node indices per element.
    """
    import numpy as np

    nodes_xyz = np.atleast_2d(mapdl.mesh.nodes)  # (N, 3)

    # Build a node_id → row_index map
    node_ids_raw = mapdl.mesh.nnum                # 1-based MAPDL node numbers
    id_to_idx = {int(nid): i for i, nid in enumerate(node_ids_raw)}

    elem_conn = []
    for el in mapdl.mesh.elem:
        el = np.asarray(el, dtype=int)
        # Each row from mapdl.mesh.elem has 10 header columns (mat, type, real,
        # csys, birth/death, solidm, shape, elem_num, base_elem, padding) before
        # the actual node IDs.  Treating header values as node IDs produces
        # garbage polygons (slivers) because small metadata values coincide with
        # valid node numbers.  Slice from column 10 onwards and drop zero padding.
        node_ids = el[10:]
        node_ids = node_ids[node_ids > 0]
        conn = [id_to_idx[int(n)] for n in node_ids if int(n) in id_to_idx]
        if len(conn) >= 3:
            elem_conn.append(conn)

    return nodes_xyz, elem_conn
