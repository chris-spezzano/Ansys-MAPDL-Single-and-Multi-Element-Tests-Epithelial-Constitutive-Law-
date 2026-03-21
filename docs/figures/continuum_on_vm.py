"""Continuum element grid superimposed on the Chaste vertex model.

Concept (homogenization / grain coarsening)
--------------------------------------------
The Chaste simulation tracks every cell polygon explicitly — a vertex model
with O(100) cells.  The MAPDL FEA represents the same tissue as a coarse
continuum mesh of nx×ny PLANE182 elements.  Each element "coarse grains"
the microscale behavior of the ~(N_cells / n_elements) cells that fall inside
its domain.

What the figure shows
---------------------
Layer 1 — Vertex model (background):
    Cell polygons filled by the shape index q = P/√A.
    Color scale: blue = q < q*  (jammed solid)
                 red  = q > q*  (unjammed fluid)
                 q*  ≈ 3.81 (Atia et al. 2018 jamming threshold)

Layer 2 — Continuum element grid (foreground overlay):
    nx×ny rectangles scaled to the tissue bounding box at each frame.
    Element boundaries drawn as thick dark lines.

Layer 3 — M-tensor ellipses (per element):
    Principal axes of the tissue-averaged edge shape tensor M_ij.
    Length of semi-axes ∝ eigenvalues → shows local anisotropy.
    Isotropic element → circle;  elongated element → ellipse.

Layer 4 — Annotation:
    Each element label shows ⟨q⟩ and the approximate cell count
    ("~k cells") inside that element.

Output
------
    Single PNG    : docs/figures/continuum_on_vm_frame.png
    Animated GIF  : docs/figures/continuum_on_vm.gif   (if multiple frames)

Usage
-----
    # Static snapshot of the last frame for a given condition:
    python docs/figures/continuum_on_vm.py \\
        --data-root "D:/data_root" \\
        --condition 6 --nx 4 --ny 4 --mode static

    # Animated GIF cycling through every 10th VTU frame:
    python docs/figures/continuum_on_vm.py \\
        --data-root "D:/data_root" \\
        --condition 6 --nx 4 --ny 4 --mode gif --stride 15 --fps 8

    # Demo mode (no data needed — draws synthetic hexagonal lattice):
    python docs/figures/continuum_on_vm.py --mode demo
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon, Ellipse, FancyArrowPatch
import numpy as np

# ── Resolve project root and imports ─────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

FIGURES_DIR = ROOT / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Jamming threshold (Atia 2018, Bi 2016)
Q_STAR = 3.813

# ── Dataset helpers (lazy import — tolerate missing pyvista gracefully) ───────

def _load_vtu_frames(data_root: Path, condition_id: int,
                     stride: int = 10) -> list:
    """Return a list of frame dicts from the Chaste VTU files."""
    from extensions.pinn.vtu_parser import load_frame, scan_condition_dir
    from extensions.pinn.dataset import (
        ADHESION_CONDITIONS, PROLIF_CONDITIONS,
        BASE_CONDITIONS, RESULTS_SUBDIR,
    )

    all_conds = ADHESION_CONDITIONS + PROLIF_CONDITIONS + BASE_CONDITIONS
    match = [c for c in all_conds if c[0] == condition_id]
    if not match:
        raise ValueError(f"condition_id={condition_id} not in catalogue.")
    _, label, _, _, rel_path = match[0]

    results_dir = data_root / rel_path / RESULTS_SUBDIR
    if not results_dir.exists():
        raise FileNotFoundError(
            f"VTU directory not found: {results_dir}\n"
            "Check --data-root path."
        )

    vtu_files = scan_condition_dir(results_dir, stride=stride)
    print(f"[continuum_on_vm] condition={label}: {len(vtu_files)} frames")

    frames = []
    for f in vtu_files:
        try:
            frames.append(load_frame(f))
        except Exception as exc:
            print(f"  SKIP {f.name}: {exc}")
    return frames


# ── Synthetic demo lattice (no Chaste data required) ─────────────────────────

def _hexagonal_lattice(n_rows: int = 8, n_cols: int = 10,
                       r: float = 0.6, jitter: float = 0.08,
                       rng: np.random.Generator | None = None) -> dict:
    """Generate a synthetic hexagonal cell lattice for demo mode.

    Returns a frame dict compatible with the real `load_frame()` output.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n_sides = 6  # hexagon
    theta_base = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)

    cells = []
    all_pts = []

    for row in range(n_rows):
        for col in range(n_cols):
            # Hex grid offset
            cx = col * 2 * r * np.cos(np.pi / 6)
            cy = row * 2 * r + (col % 2) * r
            cx += rng.uniform(-jitter, jitter)
            cy += rng.uniform(-jitter, jitter)

            # Hex vertices with per-cell shape noise
            theta = theta_base + rng.uniform(-0.12, 0.12, n_sides)
            r_noise = r * (1 + rng.uniform(-0.06, 0.06, n_sides))
            pts = np.stack([cx + r_noise * np.cos(theta),
                            cy + r_noise * np.sin(theta)], axis=1)

            A = abs(0.5 * (np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
                          - np.dot(np.roll(pts[:, 0], -1), pts[:, 1])))
            P = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
            q = P / np.sqrt(max(A, 1e-12))

            edges   = np.roll(pts, -1, axis=0) - pts
            lengths = np.linalg.norm(edges, axis=1)
            t_hat   = edges / (lengths[:, None] + 1e-12)
            M = np.einsum('e,ei,ej->ij', lengths, t_hat, t_hat) / P

            cells.append({
                'vertices'          : pts,
                'area'              : float(A),
                'perimeter'         : float(P),
                'shape_index'       : float(q),
                'centroid'          : pts.mean(axis=0),
                'edge_shape_tensor' : M,
                'cell_type'         : None,
                'target_area'       : None,
            })
            all_pts.append(pts)

    vertex_xy = np.vstack(all_pts)
    return {
        'timestep'   : 0,
        'n_cells'    : len(cells),
        'n_vertices' : sum(len(c['vertices']) for c in cells),
        'vertex_xy'  : vertex_xy,
        'cells'      : cells,
    }


# ── Per-element averaging ─────────────────────────────────────────────────────

def _element_stats(frame: dict,
                   elem_xbins: np.ndarray,
                   elem_ybins: np.ndarray) -> list[list[dict]]:
    """Compute cell-averaged q and M_ij for each element.

    Returns a 2-D list stats[row][col] with keys:
        'q_mean', 'n_cells', 'M_avg', 'cells_in'
    """
    nx = len(elem_xbins) - 1
    ny = len(elem_ybins) - 1
    stats = [[{'q_mean': np.nan, 'n_cells': 0, 'M_avg': 0.5 * np.eye(2),
               'cells_in': []}
              for _ in range(nx)] for _ in range(ny)]

    for c in frame['cells']:
        cx, cy = c['centroid']
        col = int(np.searchsorted(elem_xbins[1:], cx))
        row = int(np.searchsorted(elem_ybins[1:], cy))
        col = min(col, nx - 1)
        row = min(row, ny - 1)
        stats[row][col]['cells_in'].append(c)

    for row in range(ny):
        for col in range(nx):
            cs = stats[row][col]['cells_in']
            if cs:
                qs = np.array([c['shape_index'] for c in cs])
                stats[row][col]['q_mean']  = float(qs.mean())
                stats[row][col]['n_cells'] = len(cs)
                Ms = np.array([c['edge_shape_tensor'] for c in cs])
                stats[row][col]['M_avg']   = Ms.mean(axis=0)

    return stats


# ── Single-frame render ───────────────────────────────────────────────────────

def _render_frame(frame: dict,
                  nx: int = 4,
                  ny: int = 4,
                  ax: plt.Axes | None = None,
                  show_element_labels: bool = True,
                  show_m_ellipses: bool = True,
                  fixed_bbox: tuple | None = None,
                  title: str | None = None) -> plt.Figure:
    """Draw one frame.  Returns the Figure.

    Parameters
    ----------
    frame : dict
        Output of load_frame() or _hexagonal_lattice().
    nx, ny : int
        Element grid dimensions.
    show_element_labels : bool
        Annotate each element with ⟨q⟩ and cell count.
    show_m_ellipses : bool
        Draw M-tensor principal-axis ellipses per element.
    fixed_bbox : (xmin, xmax, ymin, ymax) or None
        Lock the axes limits (for consistent animation).  If None,
        compute from the current frame.
    title : str or None
        Figure title override.
    """
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(9, 8))
        fig.patch.set_facecolor('#1a1a2e')
    else:
        fig = ax.get_figure()

    ax.set_facecolor('#1a1a2e')
    ax.set_aspect('equal')

    # ── Tissue bounding box ───────────────────────────────────────────────────
    if frame['n_cells'] == 0:
        return fig

    all_xy = frame['vertex_xy']
    xmin, xmax = float(all_xy[:, 0].min()), float(all_xy[:, 0].max())
    ymin, ymax = float(all_xy[:, 1].min()), float(all_xy[:, 1].max())

    if fixed_bbox is not None:
        bx0, bx1, by0, by1 = fixed_bbox
    else:
        pad = max((xmax - xmin), (ymax - ymin)) * 0.05
        bx0, bx1, by0, by1 = xmin - pad, xmax + pad, ymin - pad, ymax + pad

    ax.set_xlim(bx0, bx1)
    ax.set_ylim(by0, by1)

    # ── Layer 1: cell polygons colored by shape index q ────────────────────────
    q_vals   = np.array([c['shape_index'] for c in frame['cells']])
    q_norm   = plt.Normalize(vmin=3.6, vmax=4.1)
    cmap_q   = plt.get_cmap('RdBu_r')

    patch_list  = []
    face_colors = []
    for c in frame['cells']:
        poly = MplPolygon(c['vertices'], closed=True)
        patch_list.append(poly)
        face_colors.append(cmap_q(q_norm(c['shape_index'])))

    pc = PatchCollection(patch_list, facecolors=face_colors,
                         edgecolors='#8899aa', linewidths=0.35, zorder=2)
    ax.add_collection(pc)

    # ── Layer 2: continuum element grid ───────────────────────────────────────
    # Scale the continuum domain to the tissue bounding box
    elem_xbins = np.linspace(xmin, xmax, nx + 1)
    elem_ybins = np.linspace(ymin, ymax, ny + 1)

    for xi in elem_xbins:
        ax.axvline(xi, color='#f0e030', lw=1.6, zorder=5, alpha=0.85)
    for yi in elem_ybins:
        ax.axhline(yi, color='#f0e030', lw=1.6, zorder=5, alpha=0.85)

    # Draw thick outer boundary
    rect = mpatches.Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        linewidth=2.5, edgecolor='#f0e030', facecolor='none', zorder=6
    )
    ax.add_patch(rect)

    # ── Per-element statistics ─────────────────────────────────────────────────
    stats = _element_stats(frame, elem_xbins, elem_ybins)

    elem_w = (xmax - xmin) / nx
    elem_h = (ymax - ymin) / ny

    for row in range(ny):
        for col in range(nx):
            s   = stats[row][col]
            ecx = elem_xbins[col] + elem_w * 0.5
            ecy = elem_ybins[row] + elem_h * 0.5

            # ── Layer 3: M-tensor ellipse ──────────────────────────────────────
            if show_m_ellipses and s['n_cells'] > 0:
                M = s['M_avg']
                # Eigendecomposition: semi-axes ∝ eigenvalues
                eigvals, eigvecs = np.linalg.eigh(M)
                # Scale ellipse to ~40 % of element size
                scale = 0.40 * min(elem_w, elem_h)
                a1 = max(eigvals[1], 0.05) * scale * 2  # semi-major
                a2 = max(eigvals[0], 0.05) * scale * 2  # semi-minor
                angle_deg = float(np.degrees(
                    np.arctan2(eigvecs[1, 1], eigvecs[0, 1])))

                ell = Ellipse(
                    xy=(ecx, ecy),
                    width=a1, height=a2,
                    angle=angle_deg,
                    edgecolor='#00ffcc', facecolor='none',
                    linewidth=1.4, zorder=7, alpha=0.9,
                )
                ax.add_patch(ell)

                # Draw principal axes as small arrows
                v1 = eigvecs[:, 1] * a1 / 2
                v2 = eigvecs[:, 0] * a2 / 2
                for v in (v1, -v1, v2, -v2):
                    ax.annotate('',
                                xy  =(ecx + v[0], ecy + v[1]),
                                xytext=(ecx, ecy),
                                arrowprops=dict(
                                    arrowstyle='-',
                                    color='#00ffcc',
                                    lw=0.9,
                                    alpha=0.7,
                                ),
                                zorder=8)

            # ── Layer 4: element label ─────────────────────────────────────────
            if show_element_labels and s['n_cells'] > 0:
                txt = f"q={s['q_mean']:.2f}\n~{s['n_cells']}⬡"
                ax.text(ecx, ecy - elem_h * 0.26,
                        txt,
                        color='#ffe080', fontsize=6.5,
                        ha='center', va='center',
                        zorder=9,
                        bbox=dict(boxstyle='round,pad=0.15',
                                  facecolor='#1a1a2e',
                                  edgecolor='none',
                                  alpha=0.65))

    # ── Colorbar + legends ────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap_q, norm=q_norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, aspect=30)
    cbar.set_label('Shape index  q = P/√A', color='#ccddee', fontsize=8, labelpad=6)
    cbar.ax.yaxis.set_tick_params(color='#ccddee')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#ccddee', fontsize=7)
    cbar.ax.set_facecolor('#1a1a2e')
    # Mark jamming threshold
    cbar.ax.axhline(Q_STAR, color='white', lw=1.2, linestyle='--')
    cbar.ax.text(2.8, Q_STAR + 0.01, 'q*', color='white', fontsize=7, va='bottom')

    # Legend patches
    solid_patch  = mpatches.Patch(color=cmap_q(q_norm(3.6)),
                                  label=f'q < q*={Q_STAR:.2f}  (jammed solid)')
    fluid_patch  = mpatches.Patch(color=cmap_q(q_norm(4.1)),
                                  label=f'q > q*={Q_STAR:.2f}  (unjammed fluid)')
    elem_patch   = mpatches.Patch(facecolor='none', edgecolor='#f0e030',
                                  linewidth=1.5, label=f'{nx}×{ny} continuum elements')
    ell_patch    = mpatches.Patch(facecolor='none', edgecolor='#00ffcc',
                                  linewidth=1.2,
                                  label='M-tensor ellipse (tissue anisotropy)')

    leg = ax.legend(
        handles=[solid_patch, fluid_patch, elem_patch, ell_patch],
        loc='lower left', fontsize=6.5,
        facecolor='#1a1a2e', edgecolor='#445566',
        labelcolor='#ccddee',
        framealpha=0.85,
    )

    # ── Labels and title ──────────────────────────────────────────────────────
    ax.tick_params(colors='#778899', labelsize=7)
    ax.spines[:].set_color('#445566')
    ax.set_xlabel('x  (Chaste natural units)', color='#8899aa', fontsize=8)
    ax.set_ylabel('y  (Chaste natural units)', color='#8899aa', fontsize=8)

    n_cells_total = frame['n_cells']
    n_per_elem    = n_cells_total / (nx * ny)
    ts_info       = (f"t = {frame['timestep']}"
                     if frame.get('timestep') is not None else "")

    _title = title or (
        f"Vertex model  →  continuum grain-coarsening  {ts_info}\n"
        f"{n_cells_total} cells  ÷  {nx}×{ny} elements  ≈  {n_per_elem:.1f} cells/element"
    )
    ax.set_title(_title, color='#eeeeff', fontsize=9, pad=8)

    if standalone:
        fig.subplots_adjust(left=0.08, right=0.93, top=0.92, bottom=0.07)
    return fig


# ── Static PNG export ─────────────────────────────────────────────────────────

def save_static(frames: list[dict],
                nx: int = 4, ny: int = 4,
                out_path: Path = FIGURES_DIR / "continuum_on_vm_frame.png",
                frame_idx: int = -1) -> Path:
    """Save a single-frame PNG.  Defaults to the last frame."""
    frame = frames[frame_idx]
    fig   = _render_frame(frame, nx=nx, ny=ny)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=180, bbox_inches='tight',
                facecolor='#1a1a2e')
    plt.close(fig)
    print(f"[continuum_on_vm] Saved PNG → {out_path}")
    return out_path


# ── Animated GIF export ───────────────────────────────────────────────────────

def save_gif(frames: list[dict],
             nx: int = 4, ny: int = 4,
             out_path: Path = FIGURES_DIR / "continuum_on_vm.gif",
             fps: int = 8,
             max_frames: int = 40) -> Path:
    """Save an animated GIF stepping through all frames.

    Parameters
    ----------
    frames    : list of frame dicts (from load_frame or _hexagonal_lattice)
    nx, ny    : element grid dimensions
    out_path  : output .gif path
    fps       : frames per second
    max_frames: sub-sample if more frames than this (to keep file size sane)
    """
    from PIL import Image

    if len(frames) > max_frames:
        step = max(1, len(frames) // max_frames)
        frames = frames[::step]
        print(f"[continuum_on_vm] Subsampled to {len(frames)} frames "
              f"(every {step}th frame).")

    # Compute a fixed bounding box from all frames (tissue may grow/translate)
    all_xmin, all_xmax, all_ymin, all_ymax = [], [], [], []
    for f in frames:
        xy = f['vertex_xy']
        all_xmin.append(xy[:, 0].min())
        all_xmax.append(xy[:, 0].max())
        all_ymin.append(xy[:, 1].min())
        all_ymax.append(xy[:, 1].max())

    pad = 0.05
    xspan = max(all_xmax) - min(all_xmin)
    yspan = max(all_ymax) - min(all_ymin)
    fixed_bbox = (
        min(all_xmin) - xspan * pad,
        max(all_xmax) + xspan * pad,
        min(all_ymin) - yspan * pad,
        max(all_ymax) + yspan * pad,
    )

    gif_frames = []
    total = len(frames)
    for i, frame in enumerate(frames):
        print(f"  Rendering frame {i+1}/{total}  "
              f"(t={frame.get('timestep', '?')}, "
              f"n_cells={frame['n_cells']})  ", end='\r', flush=True)

        fig = _render_frame(
            frame, nx=nx, ny=ny,
            fixed_bbox=fixed_bbox,
            show_element_labels=(total <= 20),  # skip labels on dense animations
        )

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=110,
                    bbox_inches='tight', facecolor='#1a1a2e')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert('RGBA')
        gif_frames.append(img)

    print()  # newline after progress

    if not gif_frames:
        raise RuntimeError("No frames rendered — cannot save GIF.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(1000 / fps)
    gif_frames[0].save(
        str(out_path),
        format='GIF',
        append_images=gif_frames[1:],
        save_all=True,
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_kb = out_path.stat().st_size // 1024
    print(f"[continuum_on_vm] Saved GIF → {out_path}  "
          f"({len(gif_frames)} frames @ {fps} fps, {size_kb} KB)")
    return out_path


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Overlay continuum element grid on Chaste vertex model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "--------\n"
            "  Demo (no data needed):\n"
            "    python docs/figures/continuum_on_vm.py --mode demo\n\n"
            "  Static PNG from real VTU data:\n"
            "    python docs/figures/continuum_on_vm.py \\\n"
            "        --data-root D:/chaste_data --condition 6 --mode static\n\n"
            "  Animated GIF:\n"
            "    python docs/figures/continuum_on_vm.py \\\n"
            "        --data-root D:/chaste_data --condition 6 --mode gif\n"
        ),
    )
    parser.add_argument(
        '--mode', choices=['demo', 'static', 'gif'], default='demo',
        help="'demo' = synthetic hexagonal lattice (no data path needed); "
             "'static' = single PNG from last VTU frame; "
             "'gif' = animated GIF through all frames. (default: demo)"
    )
    parser.add_argument(
        '--data-root', default=None,
        help="Root directory of Chaste output data "
             "(required for --mode static/gif)."
    )
    parser.add_argument(
        '--condition', type=int, default=6,
        help="Condition ID to visualize (default: 6 = 2× prolif)."
    )
    parser.add_argument(
        '--nx', type=int, default=4,
        help="Number of continuum elements in x (default: 4)."
    )
    parser.add_argument(
        '--ny', type=int, default=4,
        help="Number of continuum elements in y (default: 4)."
    )
    parser.add_argument(
        '--stride', type=int, default=10,
        help="VTU stride — load every Nth file (default: 10)."
    )
    parser.add_argument(
        '--fps', type=int, default=8,
        help="Frames per second in the output GIF (default: 8)."
    )
    parser.add_argument(
        '--out', default=None,
        help="Output file path (auto-named by mode if omitted)."
    )
    args = parser.parse_args()

    # ── Demo mode: synthetic hexagonal lattice ─────────────────────────────────
    if args.mode == 'demo':
        print("[continuum_on_vm] Demo mode — generating synthetic hexagonal lattice.")
        frames = [_hexagonal_lattice(n_rows=9, n_cols=11)]
        out_path = Path(args.out) if args.out else FIGURES_DIR / "continuum_on_vm_demo.png"
        save_static(frames, nx=args.nx, ny=args.ny, out_path=out_path)
        return

    # ── Real VTU data ──────────────────────────────────────────────────────────
    if args.data_root is None:
        parser.error(
            "--data-root is required for --mode static/gif.\n"
            "Use --mode demo to run without data."
        )

    data_root = Path(args.data_root)
    frames    = _load_vtu_frames(data_root, args.condition, stride=args.stride)
    if not frames:
        sys.exit("Error: no valid VTU frames loaded. Check --data-root and --condition.")

    if args.mode == 'static':
        out_path = (Path(args.out) if args.out
                    else FIGURES_DIR / f"continuum_on_vm_cond{args.condition}.png")
        save_static(frames, nx=args.nx, ny=args.ny, out_path=out_path)
    else:
        out_path = (Path(args.out) if args.out
                    else FIGURES_DIR / f"continuum_on_vm_cond{args.condition}.gif")
        save_gif(frames, nx=args.nx, ny=args.ny, out_path=out_path, fps=args.fps)


if __name__ == '__main__':
    _cli()
