"""
PINN Pipeline — Step 3: Dataset Assembly
=========================================

Teaching note — What is a "dataset" in PINN context?
------------------------------------------------------
In a standard supervised-learning pipeline the dataset is just (X, y) pairs:
    X = inputs to the model
    y = labels the model should predict

In our PINN the story is exactly the same, but the labels are *computed*
from physics rather than hand-labelled:

    X = geometry/kinematics descriptor for each (condition, frame)
          [ mean_A, mean_q, M_11, M_12, M_22,  t_norm,  cond_one_hot ... ]

    y = tissue-averaged Cauchy stress (ground truth from NH virial formula)
          [ σ_xx,  σ_yy,  σ_xy ]

One "sample" in the dataset = one simulation frame (a snapshot of ~6–200 cells).
For the adhesion dataset that gives ≈ 4 conditions × ~28 frames = ~112 samples.
For the proliferation dataset it's another ≈ 4 × 17 = ~68 samples.

Why homogenise (average) each frame?
--------------------------------------
The tissue in the adhesion sweep is nearly uniform: cells are similar in size
and shape, and the boundary conditions are periodic.  Averaging over the ~6–200
cells in a frame and treating the result as a single continuum data point is
appropriate.

For the proliferation data the tissue is spatially heterogeneous (small
daughter cells next to large mother cells) so we keep per-cell records and use
a spatially-resolved loss — but that is handled via mode='per_cell' below.

Data schema (homogeneous mode, one row per frame)
-------------------------------------------------
  condition_id   int   0–3  (adhesion) or 4–7 (proliferation)
  lambda_cc      float      Λ_cc value for this condition
  timestep       int        raw Chaste timestep
  t_phys         float      physical time = timestep × dt (dt=0.005)
  t_norm         float      t_phys / EndTime  (normalised to [0,1])
  n_cells        int
  mean_A         float      area-weighted mean cell area
  mean_q         float      area-weighted mean shape index (jamming order param)
  M_11           float      (0,0) of area-weighted mean shape tensor
  M_12           float      (0,1) = (1,0) by symmetry
  M_22           float      (1,1)
  anisotropy     float      λ_max − λ_min of M_mean   (elongation magnitude)
  J              float      mean_A / A0_NH             (areal Jacobian proxy)
  sigma_xx       float      tissue-avg Cauchy stress (xx component)
  sigma_yy       float      tissue-avg Cauchy stress (yy component)
  sigma_xy       float      tissue-avg Cauchy stress (xy component)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal

from .vtu_parser import load_frame, scan_condition_dir, frame_summary
from .vm_stress   import tissue_stress, frame_cell_stresses

# ---------------------------------------------------------------------------
# Condition catalogue
# ---------------------------------------------------------------------------

# Cell Adhesion sweep (4 conditions)
# Each entry: (condition_id, label, lambda_cc, prolif_rate, results_subpath)
ADHESION_CONDITIONS = [
    (0, '0.25_cc',    0.25, 1.0, 'Cell Adhesion Results/0.25_cell_adhesion'),
    (1, '0.70_cc',    0.70, 1.0, 'Cell Adhesion Results/0.7_cell_adhesion'),
    (2, '1.15_cc',    1.15, 1.0, 'Cell Adhesion Results/1.15_cell_adhesion'),
    (3, 'cc_removed', 0.0,  1.0, 'Cell Adhesion Results/cell_adhesion_removed'),
]

# Proliferation rate sweep (4 conditions)
# lambda_cc held at default 0.7; prolif_rate is the distinguishing feature
PROLIF_CONDITIONS = [
    (4, '0.50x_prolif',   0.7, 0.50, 'Proliferation Results/0.50x_proliferation'),
    (5, '0.75x_prolif',   0.7, 0.75, 'Proliferation Results/0.75x_proliferation'),
    (6, '2.00x_prolif',   0.7, 2.00, 'Proliferation Results/2.0x_proliferation'),
    (7, 'prolif_removed', 0.7, 0.00, 'Proliferation Results/proliferation_removed'),
]

# Base simulation (unmodified Chaste parameters — reference case)
BASE_CONDITIONS = [
    (8, 'base', 0.7, 1.0, '0_base_code'),
]

# NH simulation constants (fixed across all conditions)
K_NH     = 50.0
GAMMA_NH = 1.0
A0_NH    = 1.0
LAMBDA_B = 1.0
DT       = 0.005          # Chaste integration timestep
END_TIME = 135.0          # total simulation time

RESULTS_SUBDIR = 'EpithelialFillSimulation/results_from_time_0'


# ---------------------------------------------------------------------------
# Frame-level row builder
# ---------------------------------------------------------------------------

def _process_frame(
    vtu_path: Path,
    condition_id: int,
    lambda_cc: float,
    prolif_rate: float,
) -> dict:
    """
    Load one VTU frame and compute all training quantities.

    Returns a flat dict ready to become a pandas DataFrame row.
    """
    frame   = load_frame(vtu_path)
    summ    = frame_summary(frame)
    sigma   = tissue_stress(
        frame,
        K=K_NH, gamma=GAMMA_NH, A0=A0_NH,
        lambda_cc=lambda_cc, lambda_b=LAMBDA_B,
    )

    t_phys = frame['timestep'] * DT

    return {
        'condition_id' : condition_id,
        'lambda_cc'    : lambda_cc,
        'prolif_rate'  : prolif_rate,
        'timestep'     : frame['timestep'],
        't_phys'       : t_phys,
        't_norm'       : t_phys / END_TIME,
        'n_cells'      : summ.get('n_cells',    frame['n_cells']),
        'mean_A'       : summ.get('mean_area',  np.nan),
        'mean_q'       : summ.get('mean_q',     np.nan),
        'M_11'         : summ.get('M_11',       np.nan),
        'M_12'         : summ.get('M_12',       np.nan),
        'M_22'         : summ.get('M_22',       np.nan),
        'anisotropy'   : summ.get('anisotropy', np.nan),
        'J'            : summ.get('mean_area', A0_NH) / A0_NH,   # J ≈ <A>/A₀
        'sigma_xx'     : float(sigma[0, 0]),
        'sigma_yy'     : float(sigma[1, 1]),
        'sigma_xy'     : float(sigma[0, 1]),
    }


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_dataset(
    data_root: str | Path,
    conditions: Literal['adhesion', 'proliferation', 'both', 'all'] = 'adhesion',
    stride: int = 10,
    cache_csv: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load all VTU frames for the selected conditions and return a tidy DataFrame.

    Parameters
    ----------
    data_root   : root directory, e.g.
                  ``D:/New Downloads/a bunch of data (for chris)/
                    a bunch of data (for chris)``
    conditions  : which sweep(s) to include
                  'adhesion'      — 4 adhesion + base (5 conditions)
                  'proliferation' — 4 prolif  + base (5 conditions)
                  'both' / 'all'  — adhesion + prolif + base (9 conditions)
    stride      : sub-sampling stride for VTU files (10 → fast debug)
    cache_csv   : if given, save/load from this CSV path to avoid re-parsing
    verbose     : print progress

    Returns
    -------
    df : pd.DataFrame  with the schema described in the module docstring.
         Shape will be ≈ (n_conditions × n_frames_per_cond, 17).

    Teaching note
    -------------
    This function is the most I/O-intensive part of the pipeline.  Each VTU
    file is ~50 kB binary; parsing 271 frames × 8 conditions × 50 kB = ~110 MB
    on disk, but PyVista keeps only one frame in memory at a time.

    With stride=10 the total parse time is a few seconds on an SSD.
    With stride=1 (all frames) expect ~1–2 minutes.
    """
    if cache_csv is not None and Path(cache_csv).exists():
        if verbose:
            print(f'[dataset] Loading cached corpus: {cache_csv}')
        return pd.read_csv(cache_csv)

    root = Path(data_root)

    cond_list = []
    if conditions in ('adhesion', 'both', 'all'):
        cond_list += ADHESION_CONDITIONS
    if conditions in ('proliferation', 'both', 'all'):
        cond_list += PROLIF_CONDITIONS
    # Base simulation is always included as the reference case
    cond_list += BASE_CONDITIONS

    rows = []
    for cond_id, label, lcc, prolif_rate, rel_path in cond_list:
        results_dir = root / rel_path / RESULTS_SUBDIR
        if not results_dir.exists():
            if verbose:
                print(f'  [SKIP] Not found: {results_dir}')
            continue

        vtu_files = scan_condition_dir(results_dir, stride=stride)
        if verbose:
            print(f'  [{label:15s}]  {len(vtu_files)} frames  (λ_cc={lcc}, pr={prolif_rate})')

        for vtu_path in vtu_files:
            try:
                row = _process_frame(vtu_path, cond_id, lcc, prolif_rate)
                rows.append(row)
            except Exception as exc:
                if verbose:
                    print(f'    WARNING: {vtu_path.name}: {exc}')

    df = pd.DataFrame(rows).reset_index(drop=True)

    # Drop any rows where a feature or target is NaN (e.g. from empty/corrupt
    # VTU frames that slipped past the try/except as zero-stress rows).
    feature_cols = ['J', 'M_11', 'M_12', 'M_22', 'mean_q', 'sigma_xx', 'sigma_yy', 'sigma_xy']
    existing     = [c for c in feature_cols if c in df.columns]
    n_before     = len(df)
    df           = df.dropna(subset=existing).reset_index(drop=True)
    n_dropped    = n_before - len(df)
    if n_dropped and verbose:
        print(f'[dataset] Dropped {n_dropped} row(s) with NaN features.')

    if cache_csv is not None:
        Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
        if verbose:
            print(f'[dataset] Saved corpus ({len(df)} rows) → {cache_csv}')

    if verbose:
        print(f'[dataset] Total corpus: {len(df)} rows, '
              f'{df["condition_id"].nunique()} conditions')

    return df


# ---------------------------------------------------------------------------
# PyTorch-ready tensor extractor
# ---------------------------------------------------------------------------

def to_tensors(
    df: pd.DataFrame,
    input_cols: list[str] | None = None,
    target_cols: list[str]       = ('sigma_xx', 'sigma_yy', 'sigma_xy'),
):
    """
    Convert a corpus DataFrame to numpy arrays suitable for torch.tensor().

    Default input features
    ----------------------
    We use the following as model inputs:

      J     : areal Jacobian  (captures volumetric deformation)
      M_11  : shape tensor xx  (cell elongation, maps to USERMAT statev)
      M_12  : shape tensor xy
      M_22  : shape tensor yy
      mean_q: mean shape index  (jamming order param, direct observable)
      t_norm: normalised time   (allows the model to learn transient effects)
      lambda_cc: condition label  (float; distinguishes adhesion sweep)

    These 7 features are physics-motivated — each one has a direct
    interpretation in the continuum constitutive model.  We do NOT embed
    spatial (x, y) coordinates here because the adhesion tissue is nearly
    spatially homogeneous; position adds noise, not signal.

    Returns
    -------
    X : (N, n_features) float32 numpy array
    y : (N, 3)          float32 numpy array  [σ_xx, σ_yy, σ_xy]
    feature_names : list[str]
    """
    if input_cols is None:
        input_cols = ['J', 'M_11', 'M_12', 'M_22', 'mean_q', 't_norm', 'lambda_cc', 'prolif_rate']

    X = df[input_cols].to_numpy(dtype=np.float32)
    y = df[list(target_cols)].to_numpy(dtype=np.float32)
    return X, y, list(input_cols)


# ---------------------------------------------------------------------------
# Quick sanity-check plot (optional, requires matplotlib)
# ---------------------------------------------------------------------------

def plot_corpus_overview(df: pd.DataFrame, save_path: str | Path | None = None):
    """
    Three-panel plot:  (1) σ_xx vs time,  (2) mean_q vs time,
                       (3) J vs σ_xx scatter
    One colour per condition.  Useful for checking the stress pipeline output.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('[plot] matplotlib not available — skipping.')
        return

    conditions = sorted(df['condition_id'].unique())
    cmap = plt.cm.viridis

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for cid in conditions:
        sub = df[df['condition_id'] == cid].sort_values('t_phys')
        lbl = f"λ={sub['lambda_cc'].iloc[0]:.2f}"
        c   = cmap(cid / max(len(conditions) - 1, 1))

        axes[0].plot(sub['t_phys'], sub['sigma_xx'], color=c, label=lbl)
        axes[1].plot(sub['t_phys'], sub['mean_q'],   color=c, label=lbl)
        axes[2].scatter(sub['J'],  sub['sigma_xx'],  color=c, label=lbl, s=15)

    axes[0].set(xlabel='time', ylabel='σ_xx', title='Normal stress vs time')
    axes[1].set(xlabel='time', ylabel='mean q', title='Shape index vs time')
    axes[1].axhline(3.81, ls='--', c='k', lw=0.8, label='q* = 3.81')
    axes[2].set(xlabel='J = A/A₀', ylabel='σ_xx', title='Stress vs Jacobian')
    for ax in axes:
        ax.legend(fontsize=7)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)
