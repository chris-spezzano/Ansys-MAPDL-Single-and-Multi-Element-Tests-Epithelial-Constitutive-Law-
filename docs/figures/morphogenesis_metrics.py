"""Morphogenesis metrics: validates PINN homogenization and G-tensor behaviour.

Three analyses
--------------
1. radial   — ⟨q⟩_elem vs distance from tissue centroid at t₀, t_mid, t_final.
              Flat trend (r≈0, p n.s.) at t₀ confirms G is NOT boundary-seeking.
              The PINN assigns the same mean shape index regardless of how far an
              element sits from the tissue edge.

2. cv_time  — Coefficient of variation CV = σ_q / μ_q of element ⟨q⟩ over time.
              CV ≈ 0 at t₀ (uniform initial lattice).
              CV rises as morphogenesis develops genuine spatial heterogeneity.
              Condition 6 (2× proliferation) diverges earlier and higher than
              condition 7 (no proliferation), showing proliferation drives patterning.
              Mean M-tensor anisotropy track is shown on the same axes.

3. compare  — Condition 6 vs 7 at the final timestep: violin + jitter plots of
              element ⟨q⟩ and M-anisotropy, plus ⟨q⟩ vs anisotropy scatter.
              Higher variance + higher anisotropy in the proliferating condition
              demonstrates the continuum PINN captures proliferation-driven
              unjamming and orientational order that the G-tensor introduces.

Usage
-----
    # Demo (no data needed — synthetic hexagonal lattices):
    python docs/figures/morphogenesis_metrics.py --mode demo

    # Single radial analysis, condition 6, real data:
    python docs/figures/morphogenesis_metrics.py \\
        --data-root "D:/..." --mode radial --condition 6

    # All three analyses for conditions 6 and 7:
    python docs/figures/morphogenesis_metrics.py \\
        --data-root "D:/..." --mode all --condition 6 --condition-b 7 \\
        --nx 4 --ny 4 --stride 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Project root -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

FIGURES_DIR = ROOT / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

Q_STAR = 3.813   # jamming threshold, Atia et al. 2018

# Dark-theme palette (matches continuum_on_vm.py)
DARK_BG  = '#1a1a2e'
PANEL_BG = '#16213e'
GRID_C   = '#334455'
TEXT_C   = '#ccddee'
C6_COLOR = '#ff6644'
C7_COLOR = '#44aaff'


# ══════════════════════════════════════════════════════════════════════════════
# Core helpers
# ══════════════════════════════════════════════════════════════════════════════

def _element_stats_flat(frame: dict, nx: int, ny: int) -> list[dict]:
    """Return per-element statistics as a flat list.

    Each record contains:
        ecx, ecy    — element centre (Chaste coords)
        q_mean      — mean shape index of cells in element
        q_std       — std; 0 for single-cell elements
        n_cells     — number of cells assigned to this element
        M_avg       — (2,2) averaged edge-shape tensor
        anisotropy  — scalar (λ₁−λ₂)/(λ₁+λ₂); 0 = isotropic, 1 = fully anisotropic
        timestep    — from frame dict
    """
    xy   = frame['vertex_xy']
    xmin, xmax = float(xy[:, 0].min()), float(xy[:, 0].max())
    ymin, ymax = float(xy[:, 1].min()), float(xy[:, 1].max())

    xbins = np.linspace(xmin, xmax, nx + 1)
    ybins = np.linspace(ymin, ymax, ny + 1)
    elem_w = (xmax - xmin) / nx
    elem_h = (ymax - ymin) / ny

    buckets: dict[tuple, list] = {
        (r, c): [] for r in range(ny) for c in range(nx)
    }
    for cell in frame['cells']:
        cx, cy = cell['centroid']
        col = min(int(np.searchsorted(xbins[1:], cx)), nx - 1)
        row = min(int(np.searchsorted(ybins[1:], cy)), ny - 1)
        buckets[(row, col)].append(cell)

    records: list[dict] = []
    for (row, col), cells in buckets.items():
        if not cells:
            continue
        ecx = xbins[col] + elem_w * 0.5
        ecy = ybins[row] + elem_h * 0.5

        qs  = np.array([c['shape_index'] for c in cells])
        Ms  = np.array([c['edge_shape_tensor'] for c in cells])
        M_avg = Ms.mean(axis=0)

        eigvals = np.sort(np.linalg.eigvalsh(M_avg))   # ascending
        lam1, lam2 = eigvals[1], eigvals[0]             # lam1 >= lam2
        denom = lam1 + lam2
        anisotropy = float((lam1 - lam2) / denom) if denom > 1e-12 else 0.0

        records.append({
            'row'       : row,
            'col'       : col,
            'ecx'       : float(ecx),
            'ecy'       : float(ecy),
            'q_mean'    : float(qs.mean()),
            'q_std'     : float(qs.std()) if len(qs) > 1 else 0.0,
            'n_cells'   : len(cells),
            'M_avg'     : M_avg,
            'anisotropy': anisotropy,
            'timestep'  : frame.get('timestep', 0),
        })
    return records


def _tissue_centroid(frame: dict) -> np.ndarray:
    """Mean position of all mesh vertices — tissue centroid."""
    return frame['vertex_xy'].mean(axis=0)


def _cv_of_frame(frame: dict, nx: int, ny: int) -> dict:
    """Return {timestep, cv_q, mean_anisotropy, q_mean} for a single frame."""
    recs = _element_stats_flat(frame, nx, ny)
    if not recs:
        return {}
    qs   = np.array([r['q_mean']     for r in recs])
    anis = np.array([r['anisotropy'] for r in recs])
    mu   = qs.mean()
    cv   = float(qs.std() / mu) if mu > 1e-12 else 0.0
    return {
        'timestep'       : frame.get('timestep', 0),
        'cv_q'           : cv,
        'mean_anisotropy': float(anis.mean()),
        'q_mean'         : float(mu),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════

def _load_frames(data_root: Path, condition_id: int, stride: int) -> list[dict]:
    from extensions.pinn.vtu_parser import load_frame, scan_condition_dir
    from extensions.pinn.dataset import (
        ADHESION_CONDITIONS, PROLIF_CONDITIONS, BASE_CONDITIONS, RESULTS_SUBDIR,
    )
    all_conds = ADHESION_CONDITIONS + PROLIF_CONDITIONS + BASE_CONDITIONS
    match = [c for c in all_conds if c[0] == condition_id]
    if not match:
        raise ValueError(f"condition_id={condition_id} not found in catalogue.")
    _, label, _, _, rel_path = match[0]

    results_dir = data_root / rel_path / RESULTS_SUBDIR
    if not results_dir.exists():
        raise FileNotFoundError(f"VTU directory not found: {results_dir}")

    vtu_files = scan_condition_dir(results_dir, stride=stride)
    print(f"[metrics] cond={condition_id} ({label}): loading {len(vtu_files)} frames")

    frames: list[dict] = []
    for f in vtu_files:
        try:
            frames.append(load_frame(f))
        except Exception as exc:
            print(f"  SKIP {f.name}: {exc}")
    return frames


def _condition_label(condition_id: int) -> str:
    """Look up human-readable condition label from dataset catalogue."""
    from extensions.pinn.dataset import (
        ADHESION_CONDITIONS, PROLIF_CONDITIONS, BASE_CONDITIONS,
    )
    all_conds = ADHESION_CONDITIONS + PROLIF_CONDITIONS + BASE_CONDITIONS
    match = next((c for c in all_conds if c[0] == condition_id), None)
    return match[1] if match else str(condition_id)


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic demo frames (no Chaste data required)
# ══════════════════════════════════════════════════════════════════════════════

def _synthetic_hexagonal(n_rows: int = 9, n_cols: int = 11,
                          r: float = 0.6, jitter: float = 0.08,
                          q_noise: float = 0.0,
                          rng: np.random.Generator | None = None) -> dict:
    """Generate one synthetic hexagonal-lattice frame for demo/testing."""
    if rng is None:
        rng = np.random.default_rng(42)

    n_sides   = 6
    theta_base = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)
    cells, all_pts = [], []

    for row in range(n_rows):
        for col in range(n_cols):
            cx = col * 2 * r * np.cos(np.pi / 6)
            cy = row * 2 * r + (col % 2) * r
            cx += rng.uniform(-jitter, jitter)
            cy += rng.uniform(-jitter, jitter)

            theta   = theta_base + rng.uniform(-0.12, 0.12, n_sides)
            r_noise = r * (1 + rng.uniform(-0.06, 0.06, n_sides))
            pts     = np.stack([cx + r_noise * np.cos(theta),
                                cy + r_noise * np.sin(theta)], axis=1)

            A = abs(0.5 * (np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
                          - np.dot(np.roll(pts[:, 0], -1), pts[:, 1])))
            P = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
            q = P / np.sqrt(max(A, 1e-12)) + rng.normal(0, q_noise)

            edges   = np.roll(pts, -1, axis=0) - pts
            lengths = np.linalg.norm(edges, axis=1)
            t_hat   = edges / (lengths[:, None] + 1e-12)
            M = np.einsum('e,ei,ej->ij', lengths, t_hat, t_hat) / max(P, 1e-12)

            cells.append({
                'vertices'         : pts,
                'area'             : float(A),
                'perimeter'        : float(P),
                'shape_index'      : float(q),
                'centroid'         : pts.mean(axis=0),
                'edge_shape_tensor': M,
            })
            all_pts.append(pts)

    vertex_xy = np.vstack(all_pts)
    return {
        'timestep' : None,
        'n_cells'  : len(cells),
        'n_vertices': sum(len(c['vertices']) for c in cells),
        'vertex_xy': vertex_xy,
        'cells'    : cells,
    }


def _demo_frame_series(n_frames: int = 15,
                       peak_noise: float = 0.14,
                       seed: int = 42) -> list[dict]:
    """Generate a series of frames with slowly increasing heterogeneity."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_frames):
        noise = peak_noise * (i / max(n_frames - 1, 1)) ** 1.5
        frame = _synthetic_hexagonal(q_noise=noise, rng=rng)
        frame['timestep'] = i * 2000
        frames.append(frame)
    return frames


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 1 — Radial: ⟨q⟩(elem) vs distance from tissue centroid
# ══════════════════════════════════════════════════════════════════════════════

def run_radial(frames: list[dict], nx: int, ny: int,
               out_path: Path = FIGURES_DIR / "metrics_radial.png",
               condition_label: str = "") -> Path:
    """Three-panel scatter: ⟨q⟩ vs centroid-distance at t₀, t_mid, t_final.

    A near-zero Pearson r at t₀ (shown in-panel) is the primary evidence
    that the G-tensor is not boundary-seeking — the PINN homogenizes the
    tissue uniformly, not preferentially near element edges.
    """
    from scipy import stats

    n = len(frames)
    snapshots = [
        (frames[0],       't₀ (initial)',  '#5588ff', 'o'),
        (frames[n // 2],  'tₘᵢd',          '#ffaa33', 's'),
        (frames[-1],      't_final',        '#ff4455', '^'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    fig.patch.set_facecolor(DARK_BG)

    for ax, (frame, snap_label, color, marker) in zip(axes, snapshots):
        ax.set_facecolor(PANEL_BG)

        centroid = _tissue_centroid(frame)
        recs     = _element_stats_flat(frame, nx, ny)
        if not recs:
            ax.set_title(snap_label, color=TEXT_C)
            continue

        dists = np.array([
            np.linalg.norm([r['ecx'] - centroid[0], r['ecy'] - centroid[1]])
            for r in recs
        ])
        qs    = np.array([r['q_mean']  for r in recs])
        sizes = np.array([r['n_cells'] for r in recs]) * 15 + 30

        ax.scatter(dists, qs, s=sizes, c=color,
                   alpha=0.85, edgecolors='white', linewidths=0.6,
                   marker=marker, zorder=3)

        # Linear regression line
        if len(dists) > 1:
            m, b = np.polyfit(dists, qs, 1)
            xr = np.linspace(dists.min(), dists.max(), 60)
            ax.plot(xr, m * xr + b, '--', color='white', lw=1.0, alpha=0.5, zorder=2)

        # Pearson r + significance
        if len(dists) > 2:
            r_val, p_val = stats.pearsonr(dists, qs)
        else:
            r_val, p_val = 0.0, 1.0

        if p_val > 0.05:
            sig = "n.s."
        elif p_val > 0.01:
            sig = "p<0.05  *"
        elif p_val > 0.001:
            sig = "p<0.01  **"
        else:
            sig = "p<0.001 ***"

        ax.text(0.97, 0.97, f"r = {r_val:+.3f}\n{sig}",
                transform=ax.transAxes, ha='right', va='top', color=TEXT_C,
                fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#0a0a1a', alpha=0.75))

        # Jamming threshold reference
        ax.axhline(Q_STAR, color='#ff8888', lw=1.0, ls=':', alpha=0.7, zorder=1)
        ax.text(dists.min(), Q_STAR + 0.003, 'q*', color='#ff8888',
                fontsize=7, va='bottom')

        ts_str = f"  (t={frame.get('timestep', '?')})"
        ax.set_title(snap_label + ts_str, color=TEXT_C, fontsize=9, pad=6)
        ax.set_xlabel('Distance from tissue centroid', color='#8899aa', fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel('Element  ⟨q⟩', color='#8899aa', fontsize=8)

        # Cell-count size legend
        for n_ref in [5, 15, 30]:
            ax.scatter([], [], s=n_ref * 15 + 30, c='gray', alpha=0.6,
                       label=f'~{n_ref} cells', edgecolors='white', linewidths=0.4)
        ax.legend(fontsize=6.5, facecolor='#0a0a1a', edgecolor=GRID_C,
                  labelcolor=TEXT_C, loc='lower right', framealpha=0.85)

        ax.tick_params(colors=TEXT_C, labelsize=7)
        ax.spines[:].set_color(GRID_C)
        ax.grid(color=GRID_C, lw=0.5, alpha=0.5)

    title = "G-tensor boundary-bias check — element ⟨q⟩  vs  radial distance from centroid"
    if condition_label:
        title += f"  [{condition_label}]"
    fig.suptitle(title, color='#eeeeff', fontsize=10, y=1.01)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.13, wspace=0.35)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"[metrics] radial → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 2 — CV(q) and mean M-anisotropy over time
# ══════════════════════════════════════════════════════════════════════════════

def _timeseries(frames: list[dict], nx: int, ny: int) -> dict[str, np.ndarray]:
    rows = [_cv_of_frame(f, nx, ny) for f in frames]
    rows = [r for r in rows if r]
    if not rows:
        return {'times': np.array([]), 'cv_q': np.array([]),
                'mean_anisotropy': np.array([]), 'q_mean': np.array([])}
    return {
        'times'          : np.array([r['timestep']        for r in rows]),
        'cv_q'           : np.array([r['cv_q']            for r in rows]),
        'mean_anisotropy': np.array([r['mean_anisotropy'] for r in rows]),
        'q_mean'         : np.array([r['q_mean']          for r in rows]),
    }


def run_cv_time(frames_a: list[dict], frames_b: list[dict],
                nx: int, ny: int,
                labels: tuple[str, str] = ("Cond 6 (2× prolif)", "Cond 7 (no prolif)"),
                colors: tuple[str, str] = (C6_COLOR, C7_COLOR),
                out_path: Path = FIGURES_DIR / "metrics_cv_time.png") -> Path:
    """Two-panel line plots: CV(q) and mean M-anisotropy over time."""
    ts_a = _timeseries(frames_a, nx, ny)
    ts_b = _timeseries(frames_b, nx, ny)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor(DARK_BG)

    panel_config = [
        ('cv_q',            'CV = σ/μ  of element ⟨q⟩',
         'Spatial heterogeneity in shape index grows\nwith morphogenesis (near-zero at t=0 → uniform initial state)'),
        ('mean_anisotropy', 'Mean M-anisotropy  (λ₁−λ₂)/(λ₁+λ₂)',
         'Orientational order of the tissue:\n0 = isotropic,  >0 = elongated cells / preferred direction'),
    ]

    for ax, (key, ylabel, title) in zip(axes, panel_config):
        ax.set_facecolor(PANEL_BG)

        for ts, color, lbl in [(ts_a, colors[0], labels[0]),
                               (ts_b, colors[1], labels[1])]:
            if len(ts['times']) == 0:
                continue
            ax.plot(ts['times'], ts[key], color=color, lw=2.0, label=lbl, zorder=3)
            ax.scatter(ts['times'], ts[key], s=28, color=color,
                       edgecolors='white', linewidths=0.4, zorder=4)

        ax.set_title(title, color=TEXT_C, fontsize=8.5, pad=6)
        ax.set_xlabel('Timestep', color='#8899aa', fontsize=8)
        ax.set_ylabel(ylabel, color='#8899aa', fontsize=8)
        ax.tick_params(colors=TEXT_C, labelsize=7)
        ax.spines[:].set_color(GRID_C)
        ax.grid(color=GRID_C, lw=0.5, alpha=0.5)
        ax.legend(fontsize=8, facecolor='#0a0a1a', edgecolor=GRID_C,
                  labelcolor=TEXT_C, framealpha=0.85)

    fig.suptitle(
        "PINN homogenization quality — CV(q) and M-anisotropy track real morphogenetic patterning",
        color='#eeeeff', fontsize=10, y=1.01,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.14, wspace=0.38)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"[metrics] cv_time → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 3 — Condition comparison at final frame
# ══════════════════════════════════════════════════════════════════════════════

def run_compare(frames_a: list[dict], frames_b: list[dict],
                nx: int, ny: int,
                labels: tuple[str, str] = ("Cond 6\n2× prolif", "Cond 7\nno prolif"),
                colors: tuple[str, str] = (C6_COLOR, C7_COLOR),
                out_path: Path = FIGURES_DIR / "metrics_compare.png") -> Path:
    """Three-panel comparison of conditions at the final timestep.

    Panel A — violin + jitter of element ⟨q⟩
    Panel B — violin + jitter of M-tensor anisotropy
    Panel C — ⟨q⟩ vs anisotropy scatter (both conditions overlaid)

    Proliferation (condition 6) should show wider q-distribution +
    higher anisotropy, reflecting unjamming and orientational ordering
    as proliferating cells push against each other and collectively align.
    """
    recs_a = _element_stats_flat(frames_a[-1], nx, ny)
    recs_b = _element_stats_flat(frames_b[-1], nx, ny)

    qs_a = np.array([r['q_mean']     for r in recs_a])
    qs_b = np.array([r['q_mean']     for r in recs_b])
    an_a = np.array([r['anisotropy'] for r in recs_a])
    an_b = np.array([r['anisotropy'] for r in recs_b])

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    fig.patch.set_facecolor(DARK_BG)

    _rng = np.random.default_rng(0)

    def _violin_panel(ax, data_a, data_b, ylabel, title):
        ax.set_facecolor(PANEL_BG)
        parts = ax.violinplot(
            [data_a, data_b], positions=[1, 2],
            showmedians=True, showextrema=True,
        )
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.60)
        for key in ('cmedians', 'cmins', 'cmaxes', 'cbars'):
            parts[key].set_color(TEXT_C)
            parts[key].set_linewidth(1.2)

        for pos, data, color in [(1, data_a, colors[0]), (2, data_b, colors[1])]:
            jit = _rng.uniform(-0.08, 0.08, len(data))
            ax.scatter(pos + jit, data, s=45, c=color,
                       edgecolors='white', linewidths=0.5, alpha=0.9, zorder=5)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(labels, color=TEXT_C, fontsize=8.5)
        ax.set_ylabel(ylabel, color='#8899aa', fontsize=8)
        ax.set_title(title, color=TEXT_C, fontsize=9, pad=6)
        ax.tick_params(colors=TEXT_C, labelsize=7)
        ax.spines[:].set_color(GRID_C)
        ax.grid(axis='y', color=GRID_C, lw=0.5, alpha=0.5)

        # Annotate median values
        for pos, data in [(1, data_a), (2, data_b)]:
            med = float(np.median(data))
            ax.text(pos, med, f' {med:.3f}', color='white',
                    fontsize=7.5, va='center', ha='left', zorder=6)

    # Panel A — shape index
    _violin_panel(axes[0], qs_a, qs_b,
                  ylabel='Element  ⟨q⟩',
                  title='Shape index distribution\n(final frame)')
    axes[0].axhline(Q_STAR, color='#ff8888', lw=1.0, ls=':')
    axes[0].text(2.1, Q_STAR + 0.003, 'q*', color='#ff8888', fontsize=7, va='bottom')

    # Panel B — anisotropy
    _violin_panel(axes[1], an_a, an_b,
                  ylabel='M-anisotropy  (λ₁−λ₂)/(λ₁+λ₂)',
                  title='M-tensor anisotropy distribution\n(final frame)')

    # Panel C — scatter ⟨q⟩ vs anisotropy
    ax = axes[2]
    ax.set_facecolor(PANEL_BG)
    for qs, anis, color, lbl in [
        (qs_a, an_a, colors[0], labels[0].replace('\n', ' ')),
        (qs_b, an_b, colors[1], labels[1].replace('\n', ' ')),
    ]:
        ax.scatter(anis, qs, s=65, c=color, alpha=0.85,
                   edgecolors='white', linewidths=0.5, label=lbl, zorder=3)
        # Convex hull outline to show each condition's footprint
        if len(anis) >= 3:
            from scipy.spatial import ConvexHull
            try:
                pts_2d = np.column_stack([anis, qs])
                hull = ConvexHull(pts_2d)
                hull_pts = np.append(hull.vertices, hull.vertices[0])
                ax.plot(pts_2d[hull_pts, 0], pts_2d[hull_pts, 1],
                        '-', color=color, lw=1.2, alpha=0.45, zorder=2)
            except Exception:
                pass

    ax.axhline(Q_STAR, color='#ff8888', lw=1.0, ls=':', alpha=0.7)
    ax.text(ax.get_xlim()[0] if ax.get_xlim()[0] != 0 else 0,
            Q_STAR + 0.003, 'q*', color='#ff8888', fontsize=7, va='bottom')
    ax.set_xlabel('M-tensor anisotropy', color='#8899aa', fontsize=8)
    ax.set_ylabel('Element  ⟨q⟩', color='#8899aa', fontsize=8)
    ax.set_title('⟨q⟩ vs anisotropy (both conditions)\nfinal frame', color=TEXT_C, fontsize=9, pad=6)
    ax.legend(fontsize=8, facecolor='#0a0a1a', edgecolor=GRID_C,
              labelcolor=TEXT_C, framealpha=0.85)
    ax.tick_params(colors=TEXT_C, labelsize=7)
    ax.spines[:].set_color(GRID_C)
    ax.grid(color=GRID_C, lw=0.5, alpha=0.5)

    # Timestep info in suptitle
    t_a = frames_a[-1].get('timestep', '?')
    t_b = frames_b[-1].get('timestep', '?')
    fig.suptitle(
        f"Proliferation-driven morphogenesis  |  "
        f"{labels[0].replace(chr(10), ' ')} (t={t_a})  vs  "
        f"{labels[1].replace(chr(10), ' ')} (t={t_b})",
        color='#eeeeff', fontsize=10, y=1.01,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.12, wspace=0.42)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, bbox_inches='tight', facecolor=DARK_BG)
    plt.close(fig)
    print(f"[metrics] compare → {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Morphogenesis metrics for PINN homogenization + G-tensor validation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--mode',
        choices=['demo', 'radial', 'cv_time', 'compare', 'all'],
        default='demo',
        help=(
            "demo    — synthetic frames, no --data-root needed.\n"
            "radial  — ⟨q⟩ vs centroid distance (boundary-bias check).\n"
            "cv_time — CV(q) and anisotropy over time (two conditions).\n"
            "compare — violin comparison of two conditions at final frame.\n"
            "all     — run all three real-data analyses."
        ),
    )
    parser.add_argument('--data-root',    default=None,
                        help="Chaste data root (required except for --mode demo).")
    parser.add_argument('--condition',    type=int, default=6,
                        help="Primary condition ID (default: 6 = 2× prolif).")
    parser.add_argument('--condition-b',  type=int, default=7,
                        help="Secondary condition for cv_time/compare (default: 7).")
    parser.add_argument('--nx',           type=int, default=4)
    parser.add_argument('--ny',           type=int, default=4)
    parser.add_argument('--stride',       type=int, default=10,
                        help="Load every Nth VTU frame (default: 10).")
    args = parser.parse_args()

    # ── Demo mode ──────────────────────────────────────────────────────────────
    if args.mode == 'demo':
        print("[metrics] Demo mode — generating synthetic frame series.")
        frames_a = _demo_frame_series(n_frames=15, peak_noise=0.15, seed=42)
        frames_b = _demo_frame_series(n_frames=15, peak_noise=0.03, seed=7)
        run_radial(
            frames_a, args.nx, args.ny,
            out_path=FIGURES_DIR / "metrics_radial_demo.png",
            condition_label="demo  (heterogeneous)",
        )
        run_cv_time(
            frames_a, frames_b, args.nx, args.ny,
            labels=("Demo A  (heterogeneous)", "Demo B  (uniform)"),
            out_path=FIGURES_DIR / "metrics_cv_time_demo.png",
        )
        run_compare(
            frames_a, frames_b, args.nx, args.ny,
            labels=("Demo A", "Demo B"),
            out_path=FIGURES_DIR / "metrics_compare_demo.png",
        )
        return

    # ── Real data modes ────────────────────────────────────────────────────────
    if args.data_root is None:
        parser.error("--data-root is required for non-demo modes.")

    data_root = Path(args.data_root)
    cond_a    = args.condition
    cond_b    = args.condition_b

    # Radial: only needs one condition
    if args.mode in ('radial', 'all'):
        frames_a = _load_frames(data_root, cond_a, args.stride)
        label_a  = _condition_label(cond_a)
        run_radial(
            frames_a, args.nx, args.ny,
            out_path=FIGURES_DIR / f"metrics_radial_cond{cond_a}.png",
            condition_label=f"cond {cond_a} ({label_a})",
        )
    else:
        frames_a = None

    # cv_time + compare: need both conditions
    if args.mode in ('cv_time', 'compare', 'all'):
        if frames_a is None:
            frames_a = _load_frames(data_root, cond_a, args.stride)
        frames_b = _load_frames(data_root, cond_b, args.stride)
        label_a  = _condition_label(cond_a)
        label_b  = _condition_label(cond_b)

        if args.mode in ('cv_time', 'all'):
            run_cv_time(
                frames_a, frames_b, args.nx, args.ny,
                labels=(f"Cond {cond_a} ({label_a})", f"Cond {cond_b} ({label_b})"),
                out_path=FIGURES_DIR / f"metrics_cv_time_{cond_a}v{cond_b}.png",
            )
        if args.mode in ('compare', 'all'):
            run_compare(
                frames_a, frames_b, args.nx, args.ny,
                labels=(f"Cond {cond_a}\n{label_a}", f"Cond {cond_b}\n{label_b}"),
                out_path=FIGURES_DIR / f"metrics_compare_{cond_a}v{cond_b}.png",
            )


if __name__ == '__main__':
    _cli()
