"""Continuum-scale morphogenesis demo.

End-to-end pipeline:
  1. Read (lambda_cc, prolif_rate) from config (or CLI override).
  2. Query the RBF meta-surrogate for (G_inf, tau_G).
  3. Generate a per-timestep continuum field evolution — either:
       --mode demo  : synthetic physics, no MAPDL / data files required.
       --mode real  : (scaffolded) live MAPDL solve via usermat_growth.F.
  4. Render three animated panels:
       Panel A — ⟨q⟩ jamming map  (diverging, centred at q*=3.813)
       Panel B — Von Mises stress  (sequential, blue→red)
       Panel C — M anisotropy ellipses  (coloured by orientation)
  5. Optionally render a side-by-side comparison with a Chaste VTU condition.

Outputs (written to config output.out_dir):
    morphogenesis_continuum.gif   — 3-panel continuum animation
    morphogenesis_comparison.gif  — 2-panel Chaste vs continuum (if --condition)

Usage
-----
    # Fully synthetic demo (no data files, no MAPDL required):
    python docs/figures/morphogenesis_demo.py --mode demo

    # Demo with side-by-side Chaste comparison:
    python docs/figures/morphogenesis_demo.py --mode demo \\
        --condition 6 \\
        --data-root "D:/New Downloads/a bunch of data (for chris)/a bunch of data (for chris)"

    # Override condition parameters at the CLI:
    python docs/figures/morphogenesis_demo.py --mode demo \\
        --lambda-cc 0.5 --prolif-rate 1.2

    # Use a non-default config:
    python docs/figures/morphogenesis_demo.py \\
        --config extensions/configs/my_demo.yaml --mode demo

No existing scripts are modified by this module.
"""

from __future__ import annotations

import argparse
import copy
import io
import sys
from pathlib import Path
from typing import TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import numpy as np
import yaml

# ── Project root ──────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

CONFIGS_DIR = ROOT / "extensions" / "configs"
FIGURES_DIR = ROOT / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONFIG = CONFIGS_DIR / "morphogenesis_demo.yaml"

# ── Physics constants ─────────────────────────────────────────────────────────

Q_STAR      = 3.813   # jamming threshold (Atia 2018)
Q_JAMMED    = 3.60    # typical jammed mean q
Q_UNJAMMED  = 4.05    # typical unjammed mean q

# ── Dark-theme palette (matching existing figure scripts) ─────────────────────

_DARK_BG  = '#1a1a2e'
_PANEL_BG = '#16213e'
_GRID_C   = '#334455'
_TEXT_C   = '#ccddee'
_LABEL_C  = '#8899aa'
_ELEM_C   = '#f0e030'
_M_C      = '#00ffcc'


# ══════════════════════════════════════════════════════════════════════════════
# Data structures
# ══════════════════════════════════════════════════════════════════════════════

class ElemFrame(TypedDict):
    """Per-timestep continuum field snapshot.

    Array shapes are (ny, nx) — row-major, origin at bottom-left.
    mask[row, col] = True  → element is inside the blob domain.
    """
    t:          float            # physical time
    g_t:        float            # tissue-averaged growth stretch g(t)
    q_mean:     np.ndarray       # ⟨q⟩ per element   (ny, nx)
    q_std:      np.ndarray       # std(q) per element (ny, nx)
    vm_stress:  np.ndarray       # Von Mises σ_VM    (ny, nx)
    M_aniso:    np.ndarray       # M anisotropy (λ₁-λ₂)/(λ₁+λ₂)  (ny, nx)
    M_angle:    np.ndarray       # principal-axis angle [deg]      (ny, nx)
    mask:       np.ndarray       # bool, True = active element      (ny, nx)


# ══════════════════════════════════════════════════════════════════════════════
# Config loading
# ══════════════════════════════════════════════════════════════════════════════

def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, 'r') as fh:
        return yaml.safe_load(fh)


def _apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Mutate cfg in-place with CLI-level overrides, return it."""
    cfg = copy.deepcopy(cfg)
    gs = cfg.setdefault('growth_surrogate', {})
    if args.lambda_cc is not None:
        gs['lambda_cc']   = args.lambda_cc
        gs['enabled']     = True
    if args.prolif_rate is not None:
        gs['prolif_rate'] = args.prolif_rate
        gs['enabled']     = True
    if args.t_end is not None:
        cfg.setdefault('demo', {})['t_end'] = args.t_end
    if args.n_frames is not None:
        cfg.setdefault('demo', {})['n_frames'] = args.n_frames
    if args.nx is not None:
        cfg.setdefault('demo', {})['nx'] = args.nx
    if args.ny is not None:
        cfg.setdefault('demo', {})['ny'] = args.ny
    return cfg


# ══════════════════════════════════════════════════════════════════════════════
# Surrogate integration
# ══════════════════════════════════════════════════════════════════════════════

def _resolve_growth_params(cfg: dict) -> tuple[float, float]:
    """Return (G_inf, tau_G) — from surrogate if enabled, else YAML."""
    gs = cfg.get('growth_surrogate', {})
    if gs.get('enabled', False):
        try:
            from extensions.growth.g_meta_surrogate import get_growth_params
            lam = float(gs['lambda_cc'])
            pr  = float(gs['prolif_rate'])
            G_inf, tau_G = get_growth_params(lam, pr)
            print(f"[morphogenesis_demo] Surrogate: λ_cc={lam}, prolif={pr} "
                  f"→ G_inf={G_inf:.4f}, tau_G={tau_G:.2f}")
            return G_inf, tau_G
        except Exception as exc:
            print(f"[morphogenesis_demo] WARNING: surrogate failed ({exc}); "
                  "falling back to YAML params.")

    params = cfg.get('material', {}).get('params', {})
    G_inf  = float(params.get('G_inf', 2.0))
    tau_G  = float(params.get('tau_G', 50.0))
    print(f"[morphogenesis_demo] Using YAML params: G_inf={G_inf}, tau_G={tau_G}")
    return G_inf, tau_G


# ══════════════════════════════════════════════════════════════════════════════
# Blob mask
# ══════════════════════════════════════════════════════════════════════════════

def _blob_mask(nx: int, ny: int,
               blob_radius: float = 0.72) -> np.ndarray:
    """Boolean mask (ny, nx): True if element centre is inside the blob.

    blob_radius is a fraction of the half-diagonal of the [0,1]×[0,1] domain.
    """
    half_diag = np.sqrt(0.5**2 + 0.5**2)
    threshold = blob_radius * half_diag

    col_centres = (np.arange(nx) + 0.5) / nx      # [0,1] fractions
    row_centres = (np.arange(ny) + 0.5) / ny

    cc, rc = np.meshgrid(col_centres, row_centres)  # (ny, nx)
    dist = np.sqrt((cc - 0.5)**2 + (rc - 0.5)**2)
    return dist <= threshold


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic data generator (demo mode)
# ══════════════════════════════════════════════════════════════════════════════

def _growth_law(t: float, G_inf: float, tau_G: float) -> float:
    return 1.0 + (G_inf - 1.0) * (1.0 - np.exp(-max(t, 0.0) / max(tau_G, 1e-6)))


def _synthetic_evolution(cfg: dict,
                          G_inf: float,
                          tau_G: float) -> list[ElemFrame]:
    """Generate a list of ElemFrames using physics-motivated synthetic fields.

    Physics model:
    --------------
    Growth uniform across the domain: g(t) = 1 + (G_inf-1)*(1-exp(-t/tau_G))

    q(elem, t):
        Starts jammed (q < q*).  Interior elements unjam first — they are less
        constrained as growth pushes area outward.  Boundary ring stays jammed
        longest.  Captures the inside-out unjamming seen in proliferating Chaste
        monolayers.

        q_base(t)  = Q_JAMMED + (Q_UNJAMMED - Q_JAMMED) * f(t)
        f(t)       = (g(t) - 1) / (G_inf - 1) clipped to [0,1]
        q[r,c](t)  = q_base(t) * (1 - boundary_weight[r,c] * (1 - f(t)))
                     + noise

    vm_stress(elem, t):
        Boundary ring most stressed: constrained tissue cannot expand freely.
        σ_VM[r,c](t) = σ_max * radial_weight[r,c] * f(t)
        where radial_weight = 1 at the edge, 0 at the centre.

    M_aniso(elem, t):
        Anisotropy grows with g_t.  No orientation preference initially;
        edge elements develop circumferential bias (angle ~ azimuthal).

    M_angle(elem, t):
        Radially oriented — edge elements elongate tangentially relative to
        the domain centre, mimicking circumferential alignment seen in Chaste.
    """
    demo = cfg.get('demo', {})
    nx       = int(demo.get('nx', 6))
    ny       = int(demo.get('ny', 6))
    n_frames = int(demo.get('n_frames', 30))
    t_end    = float(demo.get('t_end', 300.0))
    seed     = demo.get('seed', 42)
    blob_r   = float(demo.get('blob_radius', 0.72))

    rng      = np.random.default_rng(seed if seed is not None else None)
    t_arr    = np.linspace(0.0, t_end, n_frames)
    mask     = _blob_mask(nx, ny, blob_r)

    # ── Element centres in [0,1]×[0,1] ───────────────────────────────────────
    col_c = (np.arange(nx) + 0.5) / nx
    row_c = (np.arange(ny) + 0.5) / ny
    cc, rc = np.meshgrid(col_c, row_c)        # (ny, nx)
    dcx = cc - 0.5
    dcy = rc - 0.5
    dist_from_centre = np.sqrt(dcx**2 + dcy**2)   # 0=centre, ~0.7=corner

    # Max distance among active (blob) elements
    max_blob_dist = dist_from_centre[mask].max() if mask.any() else 1.0

    # Normalised radial weight: 0 at centre, 1 at blob edge
    radial_w = dist_from_centre / (max_blob_dist + 1e-8)
    radial_w = np.clip(radial_w, 0.0, 1.0)

    # Azimuthal angle for M orientation [degrees]
    azimuth = np.degrees(np.arctan2(dcy, dcx))  # -180..180

    # σ_max ~ K*(J^e - A0) at max compression
    K_mod   = float(cfg.get('material', {}).get('params', {}).get('K_mod', 1.0))
    A0      = float(cfg.get('material', {}).get('params', {}).get('A0',    1.0))
    g_max_t = _growth_law(t_end, G_inf, tau_G)
    Je_min  = A0 / max(g_max_t**2, 1.0 + 1e-6)   # clamped elastic Jacobian
    sigma_max = K_mod * abs(Je_min - A0) * 1.5    # 1.5 × peak elastic pressure

    frames: list[ElemFrame] = []
    for t in t_arr:
        g_t = _growth_law(t, G_inf, tau_G)
        # Growth progress fraction, maps [t=0 → 0, t→∞ → 1]
        f   = (g_t - 1.0) / max(G_inf - 1.0, 1e-6)
        f   = float(np.clip(f, 0.0, 1.0))

        # ── q field ───────────────────────────────────────────────────────────
        # Interior: unjams early; boundary: stays jammed until late
        q_base    = Q_JAMMED + (Q_UNJAMMED - Q_JAMMED) * f
        # Boundary damping: edge elements lag by (1-f) factor
        q_spatial = q_base - (Q_UNJAMMED - Q_JAMMED) * radial_w * (1.0 - f) * 0.55
        noise_amp = 0.02 + 0.03 * f    # noise grows with unjamming
        q_mean    = q_spatial + rng.normal(0, noise_amp, q_spatial.shape)
        q_mean    = np.clip(q_mean, Q_JAMMED - 0.1, Q_UNJAMMED + 0.1)
        q_std     = (0.015 + 0.025 * f) * np.ones_like(q_mean)

        # ── Von Mises stress ──────────────────────────────────────────────────
        # Rises at the boundary ring as growth is constrained by the domain edge
        vm = sigma_max * radial_w * f * (1.0 + 0.15 * rng.standard_normal(radial_w.shape))
        vm = np.clip(vm, 0.0, sigma_max * 1.3)

        # ── M anisotropy ──────────────────────────────────────────────────────
        # Anisotropy grows with g_t; interior stays more isotropic
        aniso_max  = 0.55 * (1.0 - np.exp(-(g_t - 1.0) * 1.5))
        M_aniso    = aniso_max * radial_w + 0.04 * rng.standard_normal(radial_w.shape)
        M_aniso    = np.clip(M_aniso, 0.0, 0.85)

        # ── M orientation ─────────────────────────────────────────────────────
        # Edge elements orient tangentially (azimuth + 90°), interior is noisy
        orient_noise = 20.0 / (1.0 + 5.0 * radial_w)
        M_angle = azimuth + 90.0 + rng.normal(0, orient_noise, azimuth.shape)
        M_angle = M_angle % 180.0

        frames.append(ElemFrame(
            t=float(t),
            g_t=float(g_t),
            q_mean=q_mean,
            q_std=q_std,
            vm_stress=vm,
            M_aniso=M_aniso,
            M_angle=M_angle,
            mask=mask,
        ))

    return frames


# ══════════════════════════════════════════════════════════════════════════════
# MAPDL real-mode scaffold
# ══════════════════════════════════════════════════════════════════════════════

def _run_mapdl_growth(cfg: dict,
                      G_inf: float,
                      tau_G: float) -> list[ElemFrame]:  # pragma: no cover
    """(STUB) Run a live MAPDL growth simulation and return ElemFrames.

    This requires:
      - A compiled usermat_growth.DLL placed at build.compiled_dll in config.
      - An ANSYS 2025R2 license.

    The stub raises NotImplementedError until the DLL is compiled.  The
    synthetic demo mode is fully functional without it.
    """
    raise NotImplementedError(
        "Real MAPDL growth mode is not yet implemented in this script.\n"
        "Use --mode demo for the fully synthetic demonstration.\n"
        "See extensions/solver_extended.py for the MAPDL dispatch logic."
    )


# ══════════════════════════════════════════════════════════════════════════════
# Rendering helpers
# ══════════════════════════════════════════════════════════════════════════════

def _draw_m_ellipses(ax: plt.Axes,
                     M_aniso: np.ndarray,
                     M_angle: np.ndarray,
                     mask: np.ndarray,
                     cfg: dict) -> None:
    """Draw M-tensor anisotropy ellipses on ax, one per active element."""
    demo = cfg.get('demo', {})
    nx   = int(demo.get('nx', 6))
    ny   = int(demo.get('ny', 6))
    Lx   = float(demo.get('Lx', 1.0))
    Ly   = float(demo.get('Ly', 1.0))

    elem_w = Lx / nx
    elem_h = Ly / ny
    scale  = 0.38 * min(elem_w, elem_h)

    # Colour ellipses by orientation angle (cyclic colourmap)
    angle_norm = plt.Normalize(vmin=0, vmax=180)
    cmap_orient = plt.get_cmap('hsv')

    for row in range(ny):
        for col in range(nx):
            if not mask[row, col]:
                continue
            ecx = (col + 0.5) * elem_w
            ecy = (row + 0.5) * elem_h
            aniso = float(M_aniso[row, col])
            angle = float(M_angle[row, col])

            # Semi-axes: (1+aniso) major, (1-aniso) minor, scaled
            a_maj = scale * (1.0 + aniso)
            a_min = scale * max(1.0 - aniso, 0.12)
            colour = cmap_orient(angle_norm(angle % 180))

            ell = Ellipse(
                xy=(ecx, ecy), width=a_maj, height=a_min,
                angle=angle,
                edgecolor=colour, facecolor='none',
                linewidth=1.3, alpha=0.85, zorder=7,
            )
            ax.add_patch(ell)

            # Principal-axis indicator lines
            rad = np.radians(angle)
            v   = np.array([np.cos(rad), np.sin(rad)]) * a_maj / 2
            ax.plot([ecx - v[0], ecx + v[0]], [ecy - v[1], ecy + v[1]],
                    color=colour, lw=0.8, alpha=0.6, zorder=6)


def _render_continuum_frame(eframe: ElemFrame,
                             cfg: dict,
                             G_inf: float,
                             tau_G: float,
                             q_vmin: float = 3.55,
                             q_vmax: float = 4.10,
                             vm_vmax: float | None = None) -> plt.Figure:
    """Three-panel figure for one ElemFrame.

    Panel A — ⟨q⟩ jamming map
    Panel B — Von Mises stress
    Panel C — M anisotropy + orientation ellipses
    """
    demo = cfg.get('demo', {})
    nx   = int(demo.get('nx', 6))
    ny   = int(demo.get('ny', 6))
    Lx   = float(demo.get('Lx', 1.0))
    Ly   = float(demo.get('Ly', 1.0))
    mask = eframe['mask']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    fig.patch.set_facecolor(_DARK_BG)

    elem_w = Lx / nx
    elem_h = Ly / ny

    # ─── Shared colourmap objects ────────────────────────────────────────────
    q_norm  = plt.Normalize(vmin=q_vmin, vmax=q_vmax)
    cmap_q  = plt.get_cmap('RdBu_r')   # blue=jammed, red=unjammed

    if vm_vmax is None:
        vm_vmax = max(float(eframe['vm_stress'][mask].max()), 1e-6) if mask.any() else 1.0
    vm_norm = plt.Normalize(vmin=0.0, vmax=vm_vmax)
    cmap_vm = plt.get_cmap('plasma')

    # ─── Helper: draw element grid overlay ───────────────────────────────────
    def _draw_grid(ax_: plt.Axes) -> None:
        for ci in range(nx + 1):
            ax_.axvline(ci * elem_w, color=_GRID_C, lw=0.8, alpha=0.6, zorder=4)
        for ri in range(ny + 1):
            ax_.axhline(ri * elem_h, color=_GRID_C, lw=0.8, alpha=0.6, zorder=4)
        rect = mpatches.Rectangle(
            (0, 0), Lx, Ly,
            linewidth=1.8, edgecolor=_ELEM_C, facecolor='none', zorder=5,
        )
        ax_.add_patch(rect)

    # ─── Panel A: ⟨q⟩ jamming map ───────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)

    q_data = np.full((ny, nx), np.nan)
    q_data[mask] = eframe['q_mean'][mask]

    for row in range(ny):
        for col in range(nx):
            fc = _PANEL_BG if not mask[row, col] else cmap_q(q_norm(float(q_data[row, col])))
            rect_p = mpatches.Rectangle(
                (col * elem_w, row * elem_h), elem_w, elem_h,
                linewidth=0, facecolor=fc, zorder=2,
            )
            ax.add_patch(rect_p)

    # q* threshold contour (horizontal dashed line on colourbar, marked in title)
    _draw_grid(ax)

    # M anisotropy ellipses overlaid on q panel
    _draw_m_ellipses(ax, eframe['M_aniso'], eframe['M_angle'], mask, cfg)

    sm_q = plt.cm.ScalarMappable(cmap=cmap_q, norm=q_norm)
    sm_q.set_array([])
    cb_q = fig.colorbar(sm_q, ax=ax, fraction=0.04, pad=0.03)
    cb_q.set_label('⟨q⟩  (shape index)', color=_TEXT_C, fontsize=8)
    plt.setp(cb_q.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)
    cb_q.ax.axhline(Q_STAR, color='white', lw=1.5, linestyle='--')
    cb_q.ax.text(2.6, Q_STAR + 0.005, 'q*', color='white', fontsize=7, va='bottom')

    mean_q = float(eframe['q_mean'][mask].mean()) if mask.any() else float('nan')
    state  = 'FLUID' if mean_q > Q_STAR else 'JAMMED'
    state_c = '#ff5544' if state == 'FLUID' else '#4499ff'
    ax.set_title(
        f'⟨q⟩ jamming map  |  mean={mean_q:.3f}  ',
        color=_TEXT_C, fontsize=9, pad=5,
    )
    ax.text(0.98, 0.02, state, transform=ax.transAxes,
            color=state_c, fontsize=9, fontweight='bold', ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=_PANEL_BG, edgecolor=state_c, alpha=0.8),
            zorder=10)
    ax.set_xlabel('x', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y', color=_LABEL_C, fontsize=8)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ─── Panel B: Von Mises stress ───────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)

    for row in range(ny):
        for col in range(nx):
            fc = _PANEL_BG if not mask[row, col] else cmap_vm(vm_norm(float(eframe['vm_stress'][row, col])))
            rect_p = mpatches.Rectangle(
                (col * elem_w, row * elem_h), elem_w, elem_h,
                linewidth=0, facecolor=fc, zorder=2,
            )
            ax.add_patch(rect_p)

    _draw_grid(ax)

    sm_vm = plt.cm.ScalarMappable(cmap=cmap_vm, norm=vm_norm)
    sm_vm.set_array([])
    cb_vm = fig.colorbar(sm_vm, ax=ax, fraction=0.04, pad=0.03)
    cb_vm.set_label('Von Mises  σ_VM', color=_TEXT_C, fontsize=8)
    plt.setp(cb_vm.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    mean_vm = float(eframe['vm_stress'][mask].mean()) if mask.any() else 0.0
    ax.set_title(f'Von Mises stress  |  mean={mean_vm:.4f}', color=_TEXT_C, fontsize=9, pad=5)
    ax.set_xlabel('x', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y', color=_LABEL_C, fontsize=8)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ─── Panel C: M anisotropy orientation field ─────────────────────────────
    ax = axes[2]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)

    # Fill active elements with anisotropy intensity (grey scale)
    aniso_norm = plt.Normalize(vmin=0.0, vmax=0.85)
    cmap_aniso = plt.get_cmap('Greys_r')

    for row in range(ny):
        for col in range(nx):
            if not mask[row, col]:
                fc = _PANEL_BG
            else:
                fc = cmap_aniso(aniso_norm(float(eframe['M_aniso'][row, col])))
            rect_p = mpatches.Rectangle(
                (col * elem_w, row * elem_h), elem_w, elem_h,
                linewidth=0, facecolor=fc, zorder=2,
            )
            ax.add_patch(rect_p)

    _draw_grid(ax)
    _draw_m_ellipses(ax, eframe['M_aniso'], eframe['M_angle'], mask, cfg)

    sm_a = plt.cm.ScalarMappable(cmap=cmap_aniso, norm=aniso_norm)
    sm_a.set_array([])
    cb_a = fig.colorbar(sm_a, ax=ax, fraction=0.04, pad=0.03)
    cb_a.set_label('M anisotropy  (λ₁-λ₂)/(λ₁+λ₂)', color=_TEXT_C, fontsize=8)
    plt.setp(cb_a.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

    mean_aniso = float(eframe['M_aniso'][mask].mean()) if mask.any() else 0.0
    ax.set_title(f'M-tensor orientation  |  mean aniso={mean_aniso:.3f}',
                 color=_TEXT_C, fontsize=9, pad=5)
    ax.set_xlabel('x', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y', color=_LABEL_C, fontsize=8)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ─── Super-title ─────────────────────────────────────────────────────────
    gs_cfg = cfg.get('growth_surrogate', {})
    gs_info = (f"λ_cc={gs_cfg.get('lambda_cc','?')}  "
               f"prolif={gs_cfg.get('prolif_rate','?')}") if gs_cfg.get('enabled') else "manual params"
    fig.suptitle(
        f"Continuum morphogenesis  |  {gs_info}  |  "
        f"G_inf={G_inf:.3f}  τ_G={tau_G:.1f}\n"
        f"t = {eframe['t']:.1f}    g(t) = {eframe['g_t']:.4f}    "
        f"⟨q⟩ = {mean_q:.3f}    σ_VM = {mean_vm:.4f}",
        color='#eeeeff', fontsize=9, y=1.02,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.10, wspace=0.40)

    return fig


def _render_comparison_frame(chaste_frame: dict,
                              eframe: ElemFrame,
                              cfg: dict,
                              G_inf: float,
                              tau_G: float,
                              q_vmin: float = 3.55,
                              q_vmax: float = 4.10) -> plt.Figure:
    """Two-panel figure: Chaste VTU (left) vs continuum ⟨q⟩ (right).

    Shared colourscale and q* threshold marker.
    """
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon

    demo = cfg.get('demo', {})
    nx   = int(demo.get('nx', 6))
    ny   = int(demo.get('ny', 6))
    Lx   = float(demo.get('Lx', 1.0))
    Ly   = float(demo.get('Ly', 1.0))
    mask = eframe['mask']  # noqa: F841 — used in loops below

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    fig.patch.set_facecolor(_DARK_BG)

    q_norm = plt.Normalize(vmin=q_vmin, vmax=q_vmax)
    cmap_q = plt.get_cmap('RdBu_r')

    # ─── Panel A: Chaste VTU cells ───────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')

    cells = chaste_frame.get('cells', [])
    if cells:
        all_xy = chaste_frame['vertex_xy']
        xmin, xmax = float(all_xy[:, 0].min()), float(all_xy[:, 0].max())
        ymin, ymax = float(all_xy[:, 1].min()), float(all_xy[:, 1].max())
        pad = max(xmax - xmin, ymax - ymin) * 0.03
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)

        patch_list, face_colors = [], []
        for c in cells:
            poly = MplPolygon(c['vertices'], closed=True)
            patch_list.append(poly)
            face_colors.append(cmap_q(q_norm(c['shape_index'])))

        pc = PatchCollection(patch_list, facecolors=face_colors,
                             edgecolors='#8899aa', linewidths=0.3, zorder=2)
        ax.add_collection(pc)

        # q* contour annotation
        ax.text(0.02, 0.98,
                f'q* = {Q_STAR:.3f}  threshold',
                transform=ax.transAxes,
                color='white', fontsize=7.5, va='top',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#0a0a1a', alpha=0.7))

        ts = chaste_frame.get('timestep', '?')
        ax.set_title(f'Chaste vertex model  |  t={ts}', color=_TEXT_C, fontsize=9, pad=5)
    else:
        ax.text(0.5, 0.5, 'No Chaste data', transform=ax.transAxes,
                ha='center', va='center', color=_TEXT_C, fontsize=11)
        ax.set_title('Chaste vertex model', color=_TEXT_C, fontsize=9, pad=5)

    ax.set_xlabel('x  (Chaste units)', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y  (Chaste units)', color=_LABEL_C, fontsize=8)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ─── Panel B: continuum ⟨q⟩ ─────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)

    elem_w = Lx / nx
    elem_h = Ly / ny

    for row in range(ny):
        for col in range(nx):
            if not mask[row, col]:
                fc = _PANEL_BG
            else:
                fc = cmap_q(q_norm(float(eframe['q_mean'][row, col])))
            rect_p = mpatches.Rectangle(
                (col * elem_w, row * elem_h), elem_w, elem_h,
                linewidth=0, facecolor=fc, zorder=2,
            )
            ax.add_patch(rect_p)

    # Element grid
    for ci in range(nx + 1):
        ax.axvline(ci * elem_w, color=_GRID_C, lw=0.8, alpha=0.6, zorder=4)
    for ri in range(ny + 1):
        ax.axhline(ri * elem_h, color=_GRID_C, lw=0.8, alpha=0.6, zorder=4)
    ax.add_patch(mpatches.Rectangle(
        (0, 0), Lx, Ly, linewidth=1.8, edgecolor=_ELEM_C, facecolor='none', zorder=5))

    _draw_m_ellipses(ax, eframe['M_aniso'], eframe['M_angle'], mask, cfg)

    mean_q = float(eframe['q_mean'][mask].mean()) if mask.any() else float('nan')
    ax.set_title(f'Continuum ⟨q⟩  |  t={eframe["t"]:.1f}  g(t)={eframe["g_t"]:.3f}  '
                 f'mean⟨q⟩={mean_q:.3f}',
                 color=_TEXT_C, fontsize=9, pad=5)
    ax.set_xlabel('x  (norm.)', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y  (norm.)', color=_LABEL_C, fontsize=8)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)

    # ─── Shared colourbar ────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap_q, norm=q_norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes.tolist(), fraction=0.025, pad=0.02, aspect=35)
    cb.set_label('Shape index  q = P/√A', color=_TEXT_C, fontsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)
    cb.ax.axhline(Q_STAR, color='white', lw=1.5, linestyle='--')
    cb.ax.text(2.6, Q_STAR + 0.005, 'q*', color='white', fontsize=7, va='bottom')

    gs_cfg = cfg.get('growth_surrogate', {})
    gs_info = (f"λ_cc={gs_cfg.get('lambda_cc','?')}  "
               f"prolif={gs_cfg.get('prolif_rate','?')}") if gs_cfg.get('enabled') else ''
    fig.suptitle(
        f'Vertex model vs continuum  |  {gs_info}  '
        f'G_inf={G_inf:.3f}  τ_G={tau_G:.1f}',
        color='#eeeeff', fontsize=10, y=1.02,
    )
    fig.subplots_adjust(left=0.06, right=0.91, top=0.89, bottom=0.09, wspace=0.28)

    return fig


# ══════════════════════════════════════════════════════════════════════════════
# GIF assembly
# ══════════════════════════════════════════════════════════════════════════════

def _frames_to_gif(render_fn,
                   out_path: Path,
                   fps: int,
                   dpi: int,
                   max_frames: int) -> Path:
    """Call render_fn(i) -> Figure for each index, save as GIF.

    render_fn receives the frame index; it should return a plt.Figure.
    """
    from PIL import Image

    # We materialise frame indices lazily via render_fn; count determined externally
    # so we annotate total at call site.  Here just collect.
    gif_imgs = []
    i = 0
    while True:
        fig = render_fn(i)
        if fig is None:
            break
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                    facecolor=_DARK_BG)
        plt.close(fig)
        buf.seek(0)
        gif_imgs.append(Image.open(buf).convert('RGBA'))
        i += 1

    if not gif_imgs:
        raise RuntimeError("No frames rendered.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ms = int(1000 / max(fps, 1))
    gif_imgs[0].save(
        str(out_path),
        format='GIF',
        append_images=gif_imgs[1:],
        save_all=True,
        duration=ms,
        loop=0,
        optimize=True,
    )
    kb = out_path.stat().st_size // 1024
    print(f"[morphogenesis_demo] Saved GIF → {out_path}  ({len(gif_imgs)} frames, {kb} KB)")
    return out_path


def save_gif_continuum(elem_frames: list[ElemFrame],
                       cfg: dict,
                       G_inf: float,
                       tau_G: float,
                       out_path: Path) -> Path:
    """Build the 3-panel continuum GIF."""
    out_cfg    = cfg.get('output', {})
    fps        = int(out_cfg.get('fps', 6))
    dpi        = int(out_cfg.get('dpi', 130))
    max_frames = int(out_cfg.get('max_frames', 40))

    # Sub-sample if needed
    frames = elem_frames
    if len(frames) > max_frames:
        step   = max(1, len(frames) // max_frames)
        frames = frames[::step]
        print(f"[morphogenesis_demo] Sub-sampled continuum frames: {len(frames)}")

    # Fixed colourscale across all frames
    all_q  = np.concatenate([f['q_mean'][f['mask']].ravel() for f in frames if f['mask'].any()])
    all_vm = np.concatenate([f['vm_stress'][f['mask']].ravel() for f in frames if f['mask'].any()])
    q_vmin, q_vmax = float(all_q.min()) - 0.02, float(all_q.max()) + 0.02
    vm_vmax        = float(all_vm.max()) * 1.05 if len(all_vm) > 0 else 1.0

    n = len(frames)

    def _render(i: int):
        if i >= n:
            return None
        print(f"  Rendering continuum frame {i+1}/{n}  (t={frames[i]['t']:.1f})", end='\r', flush=True)
        return _render_continuum_frame(
            frames[i], cfg, G_inf, tau_G,
            q_vmin=q_vmin, q_vmax=q_vmax, vm_vmax=vm_vmax,
        )

    print()
    return _frames_to_gif(_render, out_path, fps, dpi, max_frames)


def save_gif_comparison(chaste_frames: list[dict],
                        elem_frames: list[ElemFrame],
                        cfg: dict,
                        G_inf: float,
                        tau_G: float,
                        out_path: Path) -> Path:
    """Build the 2-panel Chaste vs continuum GIF.

    Time-aligns by fractional position: chaste frame index / total chaste frames
    is matched to elem_frame at the same fractional t/t_end.
    """
    out_cfg    = cfg.get('output', {})
    fps        = int(out_cfg.get('fps', 6))
    dpi        = int(out_cfg.get('dpi', 130))
    max_frames = int(out_cfg.get('max_frames', 40))

    # Sub-sample chaste frames
    frames_c = chaste_frames
    if len(frames_c) > max_frames:
        step      = max(1, len(frames_c) // max_frames)
        frames_c  = frames_c[::step]
        print(f"[morphogenesis_demo] Sub-sampled Chaste frames: {len(frames_c)}")

    n_c = len(frames_c)
    n_e = len(elem_frames)

    def _render(i: int):
        if i >= n_c:
            return None
        frac   = i / max(n_c - 1, 1)
        e_idx  = min(int(round(frac * (n_e - 1))), n_e - 1)
        print(f"  Rendering comparison frame {i+1}/{n_c}  (frac={frac:.2f})", end='\r', flush=True)
        return _render_comparison_frame(
            frames_c[i], elem_frames[e_idx], cfg, G_inf, tau_G,
        )

    print()
    return _frames_to_gif(_render, out_path, fps, dpi, max_frames)


# ══════════════════════════════════════════════════════════════════════════════
# Chaste data loader (optional — wraps existing vtu_parser)
# ══════════════════════════════════════════════════════════════════════════════

def _load_chaste_frames(data_root: Path,
                        condition_id: int,
                        stride: int = 10) -> list[dict]:
    """Load Chaste VTU frames using the existing vtu_parser infrastructure."""
    try:
        from extensions.pinn.vtu_parser import load_frame, scan_condition_dir
        from extensions.pinn.dataset import (
            ADHESION_CONDITIONS, PROLIF_CONDITIONS, BASE_CONDITIONS,
            RESULTS_SUBDIR,
        )
    except ImportError as exc:
        print(f"[morphogenesis_demo] Cannot import vtu_parser: {exc}")
        return []

    all_conds = ADHESION_CONDITIONS + PROLIF_CONDITIONS + BASE_CONDITIONS
    match = [c for c in all_conds if c[0] == condition_id]
    if not match:
        print(f"[morphogenesis_demo] condition_id={condition_id} not in catalogue.")
        return []

    _, label, _, _, rel_path = match[0]
    results_dir = data_root / rel_path / RESULTS_SUBDIR

    if not results_dir.exists():
        print(f"[morphogenesis_demo] VTU dir not found: {results_dir}")
        return []

    vtu_files = scan_condition_dir(results_dir, stride=stride)
    print(f"[morphogenesis_demo] Chaste {label}: {len(vtu_files)} frames (stride={stride})")

    frames = []
    for f in vtu_files:
        try:
            frames.append(load_frame(f))
        except Exception as exc:
            print(f"  SKIP {f.name}: {exc}")
    return frames


# ══════════════════════════════════════════════════════════════════════════════
# Summary time-series figure
# ══════════════════════════════════════════════════════════════════════════════

def plot_summary_curves(
    elem_frames: list[ElemFrame],
    cfg: dict,
    G_inf: float,
    tau_G: float,
    out_path: Path,
) -> Path:
    """Static two-panel summary figure for a completed morphogenesis run.

    Panel A — ⟨q⟩(t): full-blob mean ± std, interior mean, boundary-ring mean.
              g(t) on a right twin axis.  Vertical markers at t=τ_G and at
              the first time bulk ⟨q⟩ crosses the jamming threshold q*.

    Panel B — mean σ_VM(t) on the left axis, mean M-anisotropy(t) on the
              right twin axis.  Same vertical markers as Panel A.

    Reading guide
    -------------
    * Blue curve (⟨q⟩ full) crossing the white dotted q*=3.813 line marks the
      bulk unjamming event.
    * Green dashes (interior) cross q* earlier than orange dashes (boundary),
      showing the inside-out unjamming front driven by growth.
    * Yellow curve (g(t)) on the right axis shows how fast growth proceeds;
      τ_G (magenta dotted line) is the half-life of the growth process.
    * Red curve (σ_VM) peaks at the boundary ring as constrained tissue
      stretches; it plateaus once the tissue fully unjams and stress relaxes.
    * Teal dashes (M anisotropy) grow with g(t), showing the tissue acquiring
      orientational order as growth-driven elongation accumulates.
    """
    t_arr = np.array([f['t']   for f in elem_frames])
    g_arr = np.array([f['g_t'] for f in elem_frames])

    # ── Compute radial weight from the (constant) blob mask ──────────────────
    mask = elem_frames[0]['mask']
    ny, nx = mask.shape
    col_c = (np.arange(nx) + 0.5) / nx
    row_c = (np.arange(ny) + 0.5) / ny
    cc, rc = np.meshgrid(col_c, row_c)
    dist = np.sqrt((cc - 0.5) ** 2 + (rc - 0.5) ** 2)
    max_d = dist[mask].max() if mask.any() else 1.0
    radial_w = dist / (max_d + 1e-8)

    int_mask = mask & (radial_w < 0.5)   # inner half of blob
    bnd_mask = mask & (radial_w >= 0.5)  # outer ring

    # ── Accumulate per-frame statistics ──────────────────────────────────────
    q_full_mean, q_full_std = [], []
    q_int_mean,  q_bnd_mean = [], []
    vm_mean, aniso_mean     = [], []

    for f in elem_frames:
        q  = f['q_mean']
        qs = f['q_std']
        vm = f['vm_stress']
        ma = f['M_aniso']
        q_full_mean.append(float(q[mask].mean()) if mask.any() else float('nan'))
        q_full_std.append(float(qs[mask].mean()) if mask.any() else 0.0)
        q_int_mean.append(float(q[int_mask].mean()) if int_mask.any() else float('nan'))
        q_bnd_mean.append(float(q[bnd_mask].mean()) if bnd_mask.any() else float('nan'))
        vm_mean.append(float(vm[mask].mean()) if mask.any() else 0.0)
        aniso_mean.append(float(ma[mask].mean()) if mask.any() else 0.0)

    q_full_mean = np.array(q_full_mean)
    q_full_std  = np.array(q_full_std)
    q_int_mean  = np.array(q_int_mean)
    q_bnd_mean  = np.array(q_bnd_mean)
    vm_mean     = np.array(vm_mean)
    aniso_mean  = np.array(aniso_mean)

    # ── Find bulk jamming-transition time ─────────────────────────────────────
    t_jam = None
    for i in range(1, len(t_arr)):
        if q_full_mean[i - 1] < Q_STAR <= q_full_mean[i]:
            t_jam = float(np.interp(Q_STAR,
                                    [q_full_mean[i - 1], q_full_mean[i]],
                                    [t_arr[i - 1],       t_arr[i]]))
            break

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.patch.set_facecolor(_DARK_BG)

    # ── Panel A: element region map (spatial key for Panels B+C) ─────────────
    ax = axes[0]
    ax.set_facecolor(_PANEL_BG)
    ax.set_aspect('equal')
    demo_cfg = cfg.get('demo', {})
    Lx_s = float(demo_cfg.get('Lx', 1.0))
    Ly_s = float(demo_cfg.get('Ly', 1.0))
    _ew  = Lx_s / nx
    _eh  = Ly_s / ny

    for _row in range(ny):
        for _col in range(nx):
            _x0, _y0 = _col * _ew, _row * _eh
            if not mask[_row, _col]:
                _fc = _DARK_BG
            elif int_mask[_row, _col]:
                _fc = '#1d5c33'
            else:
                _fc = '#6b2a0e'
            ax.add_patch(mpatches.Rectangle(
                (_x0, _y0), _ew, _eh,
                linewidth=0.5, facecolor=_fc, edgecolor=_GRID_C, zorder=2,
            ))

    # Blob outline
    ax.add_patch(mpatches.Rectangle(
        (0, 0), Lx_s, Ly_s, linewidth=1.8, edgecolor=_ELEM_C,
        facecolor='none', zorder=5,
    ))
    # Dashed circle = interior / boundary-ring split at normalised r = 0.5
    ax.add_patch(mpatches.Circle(
        (0.5 * Lx_s, 0.5 * Ly_s), 0.5 * max_d * Lx_s,
        fill=False, edgecolor='white', lw=1.4, ls='--', zorder=6,
    ))
    ax.text(0.5 * Lx_s, 0.5 * Ly_s, 'interior\n(r < 0.5)',
            ha='center', va='center', color='#44ff88', fontsize=7.5,
            fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#0a0a1a', alpha=0.7))
    ax.text(0.5 * Lx_s, Ly_s * 0.86, 'boundary ring\n(r ≥ 0.5)',
            ha='center', va='center', color='#ff7744', fontsize=7.5,
            fontweight='bold', zorder=7,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#0a0a1a', alpha=0.7))

    ax.set_xlim(-_ew * 0.1, Lx_s + _ew * 0.1)
    ax.set_ylim(-_eh * 0.1, Ly_s + _eh * 0.1)
    ax.set_xlabel('x', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('y', color=_LABEL_C, fontsize=8)
    ax.set_title('Element region map\n(curves in B+C split on dashed circle)',
                 color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)
    ax.legend(handles=[
        mpatches.Patch(facecolor='#1d5c33', edgecolor=_GRID_C,
                       label='interior  (r < 0.5)'),
        mpatches.Patch(facecolor='#6b2a0e', edgecolor=_GRID_C,
                       label='boundary ring  (r ≥ 0.5)'),
        mpatches.Patch(facecolor=_DARK_BG,  edgecolor=_GRID_C,
                       label='outside blob'),
    ], loc='lower right', fontsize=7, framealpha=0.5,
       facecolor='#0a0a1a', edgecolor=_GRID_C, labelcolor=_TEXT_C)

    # ── Panel B: ⟨q⟩(t) + g(t) ───────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(_PANEL_BG)

    ax.fill_between(t_arr,
                    q_full_mean - q_full_std, q_full_mean + q_full_std,
                    color='#4488ff', alpha=0.18, label='±std (full blob)')
    ax.plot(t_arr, q_full_mean, color='#4488ff', lw=2.0, label='⟨q⟩ full blob')
    ax.plot(t_arr, q_int_mean,  color='#44ff88', lw=1.5, ls='--',
            label='interior  (r < 0.5)')
    ax.plot(t_arr, q_bnd_mean,  color='#ff7744', lw=1.5, ls='--',
            label='boundary ring  (r ≥ 0.5)')

    ax.axhline(Q_STAR, color='white', lw=1.0, ls=':', alpha=0.7)
    ax.text(t_arr[-1] * 0.01, Q_STAR + 0.003,
            f'q* = {Q_STAR}  (jamming threshold)',
            color='white', fontsize=7, va='bottom')

    if t_jam is not None:
        ax.axvline(t_jam, color='#ffff44', lw=1.2, ls='--', alpha=0.8)
        ax.text(t_jam + t_arr[-1] * 0.01, Q_JAMMED + 0.01,
                f't_jam≈{t_jam:.0f}', color='#ffff44', fontsize=7.5)

    if tau_G <= t_arr[-1]:
        ax.axvline(tau_G, color='#ff44ff', lw=1.0, ls=':', alpha=0.65)
        ax.text(tau_G + t_arr[-1] * 0.01, Q_JAMMED + 0.03,
                'τ_G', color='#ff44ff', fontsize=7.5)

    ax2 = ax.twinx()
    ax2.plot(t_arr, g_arr, color='#ffcc00', lw=1.8, alpha=0.85, label='g(t)')
    ax2.axhline(G_inf, color='#ffcc00', lw=0.7, ls=':', alpha=0.4)
    ax2.set_ylabel('Growth stretch  g(t)', color='#ffcc00', fontsize=8)
    ax2.tick_params(colors='#ffcc00', labelsize=7)
    ax2.set_ylim(0.95, G_inf * 1.08)
    ax2.spines[:].set_color(_GRID_C)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2,
              loc='lower right', fontsize=7, framealpha=0.35,
              facecolor='#0a0a1a', edgecolor=_GRID_C, labelcolor=_TEXT_C)

    ax.set_xlabel('t  (physical time)', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('Shape index  ⟨q⟩', color=_LABEL_C, fontsize=8)
    ax.set_title(f'⟨q⟩ jamming evolution  |  G_inf={G_inf:.3f}  τ_G={tau_G:.1f}',
                 color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)
    ax.grid(color=_GRID_C, lw=0.4, alpha=0.4)

    # ── Panel C: σ_VM(t) and ⟨M_aniso⟩(t) ───────────────────────────────────
    ax = axes[2]
    ax.set_facecolor(_PANEL_BG)
    ax.plot(t_arr, vm_mean, color='#ff5555', lw=2.0, label='mean σ_VM')

    if t_jam is not None:
        ax.axvline(t_jam, color='#ffff44', lw=1.2, ls='--', alpha=0.8)
    if tau_G <= t_arr[-1]:
        ax.axvline(tau_G, color='#ff44ff', lw=1.0, ls=':', alpha=0.65)

    ax3 = ax.twinx()
    ax3.plot(t_arr, aniso_mean, color='#00ffcc', lw=1.8, ls='--',
             label='mean M anisotropy')
    ax3.set_ylabel('Mean M anisotropy  (λ₁−λ₂)/(λ₁+λ₂)', color='#00ffcc', fontsize=8)
    ax3.tick_params(colors='#00ffcc', labelsize=7)
    ax3.set_ylim(0.0, None)
    ax3.spines[:].set_color(_GRID_C)

    lines3, labels3 = ax.get_legend_handles_labels()
    lines4, labels4 = ax3.get_legend_handles_labels()
    ax.legend(lines3 + lines4, labels3 + labels4,
              loc='upper left', fontsize=7, framealpha=0.35,
              facecolor='#0a0a1a', edgecolor=_GRID_C, labelcolor=_TEXT_C)

    ax.set_xlabel('t  (physical time)', color=_LABEL_C, fontsize=8)
    ax.set_ylabel('Mean σ_VM', color='#ff5555', fontsize=8)
    ax.set_title('Von Mises stress  &  M-tensor anisotropy', color=_TEXT_C, fontsize=9, pad=5)
    ax.tick_params(colors=_TEXT_C, labelsize=7)
    ax.spines[:].set_color(_GRID_C)
    ax.grid(color=_GRID_C, lw=0.4, alpha=0.4)

    gs_cfg  = cfg.get('growth_surrogate', {})
    gs_info = (f"λ_cc={gs_cfg.get('lambda_cc','?')}  prolif={gs_cfg.get('prolif_rate','?')}  "
               ) if gs_cfg.get('enabled') else ''
    fig.suptitle(
        f'Morphogenesis summary  |  {gs_info}G_inf={G_inf:.3f}  τ_G={tau_G:.1f}',
        color='#eeeeff', fontsize=10, y=1.01,
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.11, wspace=0.50)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor=_DARK_BG)
    plt.close(fig)
    kb = out_path.stat().st_size // 1024
    print(f"[morphogenesis_demo] Summary figure → {out_path}  ({kb} KB)")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# Stress-overlay GIF
# ══════════════════════════════════════════════════════════════════════════════

def save_gif_stress_overlay(
    elem_frames: list[ElemFrame],
    cfg: dict,
    G_inf: float,
    tau_G: float,
    out_path: Path,
) -> Path:
    """Single-panel stress + jamming-state overlay GIF.

    Each element is rendered with:
      Fill colour   = σ_VM heatmap (plasma: dark purple = low, bright yellow = high).
      Border colour = blue  (’JAMMED’, q < q*) or amber (’FLUID’, q ≥ q*).
      Border width  = thin when jammed, thick when fluid (makes front visible).
    M-tensor orientation ellipses are overlaid in white.
    A unicode growth-progress bar is printed below the plot.

    This is the most intuitive combined view:
      * Watch the boundary ring light up in warm plasma colours as constrained
        growth accumulates stress there.
      * Watch interior element borders flip from blue to amber first, then the
        front propagates outward — the inside-out unjamming event.
      * The progress bar shows how far through the g(t) exponential we are.
    """
    out_cfg    = cfg.get('output', {})
    fps        = int(out_cfg.get('fps', 6))
    dpi        = int(out_cfg.get('dpi', 130))
    max_frames = int(out_cfg.get('max_frames', 40))

    frames = elem_frames
    if len(frames) > max_frames:
        step   = max(1, len(frames) // max_frames)
        frames = frames[::step]
        print(f"[morphogenesis_demo] Sub-sampled overlay frames: {len(frames)}")

    all_vm  = np.concatenate([f['vm_stress'][f['mask']].ravel()
                              for f in frames if f['mask'].any()])
    vm_vmax = float(all_vm.max()) * 1.05 if len(all_vm) > 0 else 1.0
    vm_norm = plt.Normalize(vmin=0.0, vmax=vm_vmax)
    cmap_vm = plt.get_cmap('plasma')

    demo   = cfg.get('demo', {})
    nx_d   = int(demo.get('nx', 6))
    ny_d   = int(demo.get('ny', 6))
    Lx_d   = float(demo.get('Lx', 1.0))
    Ly_d   = float(demo.get('Ly', 1.0))
    ew     = Lx_d / nx_d
    eh     = Ly_d / ny_d
    n      = len(frames)

    # Domain centre in reference configuration
    cx0, cy0 = 0.5 * Lx_d, 0.5 * Ly_d

    # M-ellipse colour map (orientation)
    angle_norm_ov  = plt.Normalize(vmin=0, vmax=180)
    cmap_orient_ov = plt.get_cmap('hsv')
    ell_base_scale = 0.38 * min(ew, eh)   # reference (g=1) ellipse size

    def _render_overlay(i: int):
        if i >= n:
            return None
        ef   = frames[i]
        mask = ef['mask']
        g    = float(ef['g_t'])

        # Dynamic axis limits: domain always fills the frame as tissue grows.
        # At g=1 the domain is [0,1], at g=G_inf it spans [-G_inf/2+0.5, G_inf/2+0.5].
        pad    = g * 0.08
        ax_lo  = cx0 - g * cx0 - pad     # = 0.5 - g*0.5 - pad
        ax_hi  = cx0 + g * cx0 + pad     # = 0.5 + g*0.5 + pad

        fig, ax = plt.subplots(figsize=(7.2, 6.8))
        fig.patch.set_facecolor(_DARK_BG)
        fig.subplots_adjust(left=0.09, right=0.83, top=0.84, bottom=0.15)
        ax.set_facecolor(_DARK_BG)
        ax.set_aspect('equal')
        ax.set_xlim(ax_lo, ax_hi)
        ax.set_ylim(ax_lo, ax_hi)

        # Reference domain outline (dotted) — shows original g=1 boundary
        ax.add_patch(mpatches.Rectangle(
            (0, 0), Lx_d, Ly_d, linewidth=1.0,
            edgecolor='#556677', facecolor='none', ls=':', zorder=1,
        ))

        # Deformed element size
        ew_g = g * ew
        eh_g = g * eh
        ell_scale = ell_base_scale * g

        for row in range(ny_d):
            for col in range(nx_d):
                if not mask[row, col]:
                    continue

                # Reference element centre
                cx_ref = (col + 0.5) * ew
                cy_ref = (row + 0.5) * eh

                # Deformed centre: stretch outward from domain centre
                cx_def = cx0 + g * (cx_ref - cx0)
                cy_def = cy0 + g * (cy_ref - cy0)

                vm_val   = float(ef['vm_stress'][row, col])
                q_val    = float(ef['q_mean'][row, col])
                fc       = cmap_vm(vm_norm(vm_val))
                unjammed = q_val >= Q_STAR
                ec       = '#ff8800' if unjammed else '#2266cc'
                lw       = 2.2      if unjammed else 0.7

                ax.add_patch(mpatches.Rectangle(
                    (cx_def - ew_g / 2, cy_def - eh_g / 2), ew_g, eh_g,
                    linewidth=lw, facecolor=fc, edgecolor=ec, zorder=2,
                ))

                # M-ellipse at deformed centre, scale proportional to g
                aniso  = float(ef['M_aniso'][row, col])
                angle  = float(ef['M_angle'][row, col])
                a_maj  = ell_scale * (1.0 + aniso)
                a_min  = ell_scale * max(1.0 - aniso, 0.12)
                colour = cmap_orient_ov(angle_norm_ov(angle % 180))
                ax.add_patch(Ellipse(
                    xy=(cx_def, cy_def), width=a_maj, height=a_min,
                    angle=angle, edgecolor=colour, facecolor='none',
                    linewidth=1.3, alpha=0.85, zorder=7,
                ))
                rad = np.radians(angle)
                v   = np.array([np.cos(rad), np.sin(rad)]) * a_maj / 2
                ax.plot([cx_def - v[0], cx_def + v[0]],
                        [cy_def - v[1], cy_def + v[1]],
                        color=colour, lw=0.8, alpha=0.6, zorder=6)

        # Current domain outline (solid yellow)
        ax.add_patch(mpatches.Rectangle(
            (cx0 - g * cx0, cy0 - g * cy0), g * Lx_d, g * Ly_d,
            linewidth=1.5, edgecolor=_ELEM_C, facecolor='none', zorder=5,
        ))

        ax.set_xlabel('x', color=_LABEL_C, fontsize=8)
        ax.set_ylabel('y', color=_LABEL_C, fontsize=8)
        ax.tick_params(colors=_TEXT_C, labelsize=7)
        ax.spines[:].set_color(_GRID_C)

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap_vm, norm=vm_norm)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('σ_VM', color=_TEXT_C, fontsize=8)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color=_TEXT_C, fontsize=7)

        # State legend
        ax.legend(handles=[
            mpatches.Patch(facecolor='none', edgecolor='#2266cc', lw=2.2,
                           label='JAMMED  (q < q*=3.813)'),
            mpatches.Patch(facecolor='none', edgecolor='#ff8800', lw=2.2,
                           label='FLUID   (q ≥ q*)'),
        ], loc='lower left', fontsize=7, framealpha=0.5,
           facecolor='#0a0a1a', edgecolor=_GRID_C, labelcolor=_TEXT_C)

        # Stats
        active_q = ef['q_mean'][mask]
        n_fluid  = int((active_q >= Q_STAR).sum())
        n_total  = int(mask.sum())
        pct      = 100.0 * n_fluid / max(n_total, 1)
        mean_vm  = float(ef['vm_stress'][mask].mean()) if mask.any() else 0.0
        f_prog   = float(np.clip((ef['g_t'] - 1.0) / max(G_inf - 1.0, 1e-6), 0.0, 1.0))

        # Unicode growth progress bar
        filled  = round(f_prog * 22)
        bar_str = '█' * filled + '░' * (22 - filled)
        gs_cfg  = cfg.get('growth_surrogate', {})
        gs_info = (f"λ_cc={gs_cfg.get('lambda_cc','?')}  prolif={gs_cfg.get('prolif_rate','?')}  "
                   ) if gs_cfg.get('enabled') else ''

        fig.text(0.46, 0.97,
                 f'Morphogenesis  |  {gs_info}G_inf={G_inf:.3f}  τ_G={tau_G:.1f}',
                 ha='center', color='#eeeeff', fontsize=9)
        fig.text(0.46, 0.92,
                 f't = {ef["t"]:.1f}  ·  g(t) = {ef["g_t"]:.4f}  ·  '
                 f'mean σ_VM = {mean_vm:.4f}  ·  '
                 f'unjammed: {n_fluid}/{n_total} ({pct:.0f}%)',
                 ha='center', color=_TEXT_C, fontsize=8)
        fig.text(0.46, 0.04,
                 f'growth  [{bar_str}]  {100 * f_prog:.0f}%   '
                 f'g = {ef["g_t"]:.3f} / G_inf = {G_inf:.3f}',
                 ha='center', color='#ffcc00', fontsize=8,
                 fontfamily='monospace')
        return fig

    print(f"[morphogenesis_demo] Rendering stress-overlay GIF ({n} frames)...")
    result = _frames_to_gif(_render_overlay, out_path, fps, dpi, max_frames)
    print()
    return result


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Continuum-scale morphogenesis demo.\n"
            "Produces animated GIFs showing ⟨q⟩ jamming, Von Mises stress,\n"
            "and M-tensor anisotropy evolving under Rodriguez growth g(t)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "--------\n"
            "  Fully synthetic (no data files):\n"
            "    python docs/figures/morphogenesis_demo.py --mode demo\n\n"
            "  With Chaste comparison:\n"
            "    python docs/figures/morphogenesis_demo.py --mode demo \\\n"
            "        --condition 6 \\\n"
            '        --data-root "D:/path/to/chaste/output"\n\n'
            "  Override condition parameters:\n"
            "    python docs/figures/morphogenesis_demo.py --mode demo \\\n"
            "        --lambda-cc 0.5 --prolif-rate 1.2\n"
        ),
    )
    parser.add_argument('--config', default=str(DEFAULT_CONFIG),
                        help='Path to YAML config (default: morphogenesis_demo.yaml)')
    parser.add_argument('--mode', choices=['demo', 'real'], default='demo',
                        help="'demo' = synthetic evolution; 'real' = live MAPDL solve "
                             "(requires compiled DLL)")
    parser.add_argument('--condition', type=int, default=None,
                        help='Chaste condition ID for comparison GIF (e.g. 6). '
                             'Omit to skip comparison GIF.')
    parser.add_argument('--data-root', default=None,
                        help='Root path to Chaste output data (required with --condition).')
    parser.add_argument('--stride', type=int, default=10,
                        help='VTU stride for Chaste data loading (default: 10).')
    parser.add_argument('--no-comparison', action='store_true',
                        help='Skip the comparison GIF even if --condition is given.')
    parser.add_argument('--lambda-cc', type=float, default=None, dest='lambda_cc',
                        help='Override growth_surrogate.lambda_cc.')
    parser.add_argument('--prolif-rate', type=float, default=None, dest='prolif_rate',
                        help='Override growth_surrogate.prolif_rate.')
    parser.add_argument('--t-end', type=float, default=None, dest='t_end',
                        help='Override demo.t_end.')
    parser.add_argument('--n-frames', type=int, default=None, dest='n_frames',
                        help='Override demo.n_frames.')
    parser.add_argument('--nx', type=int, default=None,
                        help='Override demo.nx.')
    parser.add_argument('--ny', type=int, default=None,
                        help='Override demo.ny.')
    args = parser.parse_args()

    # ── Load & patch config ───────────────────────────────────────────────────
    cfg = load_config(Path(args.config))
    cfg = _apply_cli_overrides(cfg, args)

    out_cfg = cfg.get('output', {})
    out_dir = ROOT / str(out_cfg.get('out_dir', 'docs/figures'))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Resolve growth parameters ─────────────────────────────────────────────
    G_inf, tau_G = _resolve_growth_params(cfg)

    # ── Generate continuum evolution ──────────────────────────────────────────
    if args.mode == 'demo':
        print("[morphogenesis_demo] Generating synthetic evolution...")
        elem_frames = _synthetic_evolution(cfg, G_inf, tau_G)
    else:
        elem_frames = _run_mapdl_growth(cfg, G_inf, tau_G)

    print(f"[morphogenesis_demo] {len(elem_frames)} elem-frames generated "
          f"(G_inf={G_inf:.4f}, tau_G={tau_G:.2f})")

    # ── Continuum GIF ─────────────────────────────────────────────────────────
    gif_cont = out_dir / str(out_cfg.get('gif_continuum', 'morphogenesis_continuum.gif'))
    save_gif_continuum(elem_frames, cfg, G_inf, tau_G, gif_cont)

    # ── Summary time-series plot ──────────────────────────────────────────────
    summary_path = out_dir / 'morphogenesis_summary.png'
    plot_summary_curves(elem_frames, cfg, G_inf, tau_G, summary_path)

    # ── Stress-overlay GIF ────────────────────────────────────────────────
    gif_overlay = out_dir / 'morphogenesis_stress_overlay.gif'
    save_gif_stress_overlay(elem_frames, cfg, G_inf, tau_G, gif_overlay)

    # ── Comparison GIF (optional) ─────────────────────────────────────────────
    if args.condition is not None and not args.no_comparison:
        if args.data_root is None:
            print("[morphogenesis_demo] WARNING: --condition given but --data-root "
                  "not specified; skipping comparison GIF.")
        else:
            data_root   = Path(args.data_root)
            chaste_frms = _load_chaste_frames(data_root, args.condition, args.stride)
            if chaste_frms:
                gif_cmp = out_dir / str(out_cfg.get('gif_comparison',
                                                     'morphogenesis_comparison.gif'))
                save_gif_comparison(chaste_frms, elem_frames, cfg, G_inf, tau_G, gif_cmp)
            else:
                print("[morphogenesis_demo] No Chaste frames loaded; "
                      "comparison GIF skipped.")
    elif args.condition is None:
        print("[morphogenesis_demo] No --condition given; "
              "continuum GIF only (use --condition N --data-root ... for comparison).")

    print("[morphogenesis_demo] Done.")


if __name__ == '__main__':
    _cli()
