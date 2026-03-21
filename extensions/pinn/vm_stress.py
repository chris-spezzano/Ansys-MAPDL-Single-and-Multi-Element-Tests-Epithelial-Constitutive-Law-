"""
PINN Pipeline — Step 2: Nagai–Honda Virial Stress Calculator
=============================================================

Teaching note — Why do we compute stress analytically?
-------------------------------------------------------
The Nagai-Honda (NH) vertex model gives us exact vertex positions at every
timestep.  Because the energy is a closed-form function of polygon areas and
perimeters, we can compute an *exact* Cauchy stress tensor purely from
geometry — no additional simulation needed.

This stress is our **training label**.  The PINN will see (geometry → stress)
pairs and must reproduce each stress value using only the four macroscale
constitutive parameters (K_mod, γ₀, κ₀, Λ₀).  If it succeeds, those four
parameters are physically meaningful approximations to the NH tissue.

The Nagai-Honda energy
----------------------
For a 2-D tissue with cells α = 1 … N_c:

    E_NH = Σ_α [ K (A_α − A₀)²  +  Γ P_α² ]  +  Σ_edges Λ_e l_e

    K    = area elasticity                         [K_NH = 50 in these sims]
    Γ    = perimeter contractility                 [Γ_NH = 1             ]
    A₀   = target cell area                        [A₀   = 1             ]
    Λ_cc = cell-cell line tension  (sweep param)   [0.25 / 0.7 / 1.15   ]
    Λ_b  = boundary line tension                   [≈ 1.0                ]

Per-cell Cauchy stress via virtual work
----------------------------------------
Consider a uniform deformation δF applied to cell α.  The virtual work done
by the NH forces equals the stress power σ : δε × A_α.

Splitting the NH energy contributions:

  1. Area elasticity   →  isotropic pressure
         p_α = −2K(A_α − A₀)
         σ^area = p_α I₂

  2. Perimeter contractility  →  anisotropic tension along edges
         σ^peri = (1/A_α) × 2Γ P_α × Σ_e lₑ (t̂_e ⊗ t̂_e)

  3. Line tensions  →  same structure as perimeter term
         σ^lt   = (1/A_α) × Σ_e Λ_e × lₑ (t̂_e ⊗ t̂_e)

Total:
         σ^α = p_α I  +  (1/A_α) Σ_e [ 2Γ P_α_effective + Λ_e ] lₑ (t̂_e ⊗ t̂_e)

where P_α_effective = P_α + P_{α'} for an interior edge shared with cell α',
and P_α_effective = P_α for a boundary edge.

Edge tension (effective scalar):
    Interior:  T_e = 2Γ(P_α + P_{α'}) + Λ_cc
    Boundary:  T_e = 2Γ  P_α          + Λ_b

Tissue-averaged (homogenised) Cauchy stress
-------------------------------------------
    <σ> = (Σ_α A_α σ^α) / Ω       Ω = Σ_α A_α

This single 2×2 matrix per frame is our PINN training target.

References
----------
- Bi et al., "Motility-driven glass and jamming transitions in biological tissues",
  Phys. Rev. X 6, 021011 (2016)  [Eq. S1–S5 in Supplemental]
- Moshe et al., "Measuring the mechanical properties of a 2D cell layer",
  Phys. Rev. X 8, 031014 (2018)
"""

from __future__ import annotations

import numpy as np

# Default NH parameters (match Chaste results.parameters)
K_NH_DEFAULT     = 50.0
GAMMA_NH_DEFAULT =  1.0
A0_NH_DEFAULT    =  1.0
LAMBDA_B_DEFAULT =  1.0   # boundary line tension


# ---------------------------------------------------------------------------
# Per-cell stress
# ---------------------------------------------------------------------------

def cell_cauchy_stress(
    pts: np.ndarray,
    P_alpha: float,
    A_alpha: float,
    neighbor_perims: list,          # float or None per edge
    lambda_edges: list[float],      # Λ per edge (cc or boundary)
    boundary_flags: list[bool],     # True if edge touches tissue boundary
    K: float        = K_NH_DEFAULT,
    gamma: float    = GAMMA_NH_DEFAULT,
    A0: float       = A0_NH_DEFAULT,
    lambda_b: float = LAMBDA_B_DEFAULT,
) -> np.ndarray:
    """
    2×2 per-cell Cauchy stress tensor (NH virtual-work formula).

    Parameters
    ----------
    pts            : (n_v, 2) ordered vertex coordinates of this cell
    P_alpha        : perimeter of this cell
    A_alpha        : area of this cell
    neighbor_perims: list(len=n_edges) of perimeters of adjacent cells.
                     None for boundary edges.
    lambda_edges   : list(len=n_edges) of edge line tensions
    boundary_flags : list(len=n_edges)  True = tissue-boundary edge

    Returns
    -------
    sigma : (2, 2) float64
    """
    n_e     = len(pts)
    edges   = np.roll(pts, -1, axis=0) - pts       # (n_e, 2)  edge vectors
    lengths = np.linalg.norm(edges, axis=1)         # (n_e,)
    t_hat   = edges / (lengths[:, None] + 1e-12)   # unit tangents (n_e, 2)

    # --- 1. Isotropic area pressure: p = -2K(A - A₀) -----------------------
    # Positive p → tensile (cell smaller than target)
    # Negative p → compressive (cell larger than target)
    p_iso = -2.0 * K * (A_alpha - A0)
    sigma = p_iso * np.eye(2)

    # --- 2. Edge tension contributions: Σ_e Tₑ lₑ (t̂ₑ ⊗ t̂ₑ) / Aα ---------
    # Tₑ encodes both perimeter contractility (Γ) and line tension (Λ).
    # The outer product t̂ₑ ⊗ t̂ₑ selects the stress direction along the edge,
    # which is why anisotropic cell shapes → anisotropic stress.
    for e in range(n_e):
        if boundary_flags[e]:
            # Boundary edge: only cell α contributes Γ Pα; line tension = Λ_b
            T_e = 2.0 * gamma * P_alpha + lambda_b
        else:
            # Interior edge shared with neighbour α'
            P_neigh = neighbor_perims[e]
            T_e     = 2.0 * gamma * (P_alpha + P_neigh) + lambda_edges[e]

        sigma += (T_e * lengths[e] / A_alpha) * np.outer(t_hat[e], t_hat[e])

    return sigma


# ---------------------------------------------------------------------------
# Topology helper: build directed-edge → cell map
# ---------------------------------------------------------------------------

def _build_edge_map(
    frame: dict,
) -> tuple[dict[tuple[int, int], int], np.ndarray]:
    """
    Build a directed edge → cell-index lookup from a parsed VTU frame.

    Each interior edge (shared by two cells) appears twice:
        (i → j) owned by cell α
        (j → i) owned by cell α'

    The map lets us find the neighbour of any cell along a given edge in O(1).

    Returns
    -------
    edge_to_cell : dict  (global_v_start, global_v_end) → cell_idx
    vertex_xy    : (N_pts, 2) float64  (just forwarded for convenience)
    """
    edge_to_cell: dict[tuple[int, int], int] = {}
    for c_idx, cell in enumerate(frame['cells']):
        ids = cell['vertex_ids']
        n_v = len(ids)
        for v in range(n_v):
            gi = ids[v]
            gj = ids[(v + 1) % n_v]
            edge_to_cell[(gi, gj)] = c_idx
    return edge_to_cell, frame['vertex_xy']


# ---------------------------------------------------------------------------
# Tissue-averaged Cauchy stress  (main public API)
# ---------------------------------------------------------------------------

def tissue_stress(
    frame: dict,
    K: float        = K_NH_DEFAULT,
    gamma: float    = GAMMA_NH_DEFAULT,
    A0: float       = A0_NH_DEFAULT,
    lambda_cc: float = 0.7,
    lambda_b: float  = LAMBDA_B_DEFAULT,
) -> np.ndarray:
    """
    Compute the *tissue-averaged* Cauchy stress from one VTU frame.

    This is the frame-level (2×2) matrix that serves as the PINN training
    target — one matrix per (condition, timestep) pair.

    Strategy
    --------
    1. Build a directed-edge → cell-index map to identify interior vs boundary
       edges and to look up neighbour perimeters in O(1).
    2. For each cell, assemble the three stress contributions (area pressure,
       perimeter tension, line tension) using the virtual-work formula.
    3. Return the area-weighted average:
            <σ> = (Σ_α Aα σ^α) / Ω

    Parameters
    ----------
    frame      : dict from vtu_parser.load_frame()
    lambda_cc  : cell-cell line tension  (the sweep parameter; 0.25/0.7/1.15/0)
    lambda_b   : boundary line tension

    Returns
    -------
    sigma_mean : (2, 2) float64
    """
    cells = frame['cells']
    n_c   = len(cells)

    if n_c == 0:
        return np.zeros((2, 2))

    edge_to_cell, _ = _build_edge_map(frame)

    sigma_sum  = np.zeros((2, 2))
    total_area = 0.0

    for c_idx, cell in enumerate(cells):
        ids   = cell['vertex_ids']
        pts_c = cell['vertices']
        A_c   = cell['area']
        P_c   = cell['perimeter']
        n_v   = len(ids)

        neighbor_perims: list  = []
        lambda_edges:    list  = []
        boundary_flags:  list  = []

        for v in range(n_v):
            gi = ids[v]
            gj = ids[(v + 1) % n_v]
            rev = (gj, gi)    # reversed edge belongs to the neighbour

            if rev in edge_to_cell:
                neigh_idx = edge_to_cell[rev]
                neighbor_perims.append(cells[neigh_idx]['perimeter'])
                lambda_edges.append(lambda_cc)
                boundary_flags.append(False)
            else:
                neighbor_perims.append(None)
                lambda_edges.append(lambda_b)
                boundary_flags.append(True)

        sigma_c = cell_cauchy_stress(
            pts            = pts_c,
            P_alpha        = P_c,
            A_alpha        = A_c,
            neighbor_perims= neighbor_perims,
            lambda_edges   = lambda_edges,
            boundary_flags = boundary_flags,
            K              = K,
            gamma          = gamma,
            A0             = A0,
            lambda_b       = lambda_b,
        )

        sigma_sum  += A_c * sigma_c
        total_area += A_c

    return sigma_sum / max(total_area, 1e-12)


# ---------------------------------------------------------------------------
# Per-cell stress tabulation  (for spatially-resolved PINN / proliferation data)
# ---------------------------------------------------------------------------

def frame_cell_stresses(
    frame: dict,
    K: float        = K_NH_DEFAULT,
    gamma: float    = GAMMA_NH_DEFAULT,
    A0: float       = A0_NH_DEFAULT,
    lambda_cc: float = 0.7,
    lambda_b: float  = LAMBDA_B_DEFAULT,
) -> list[np.ndarray]:
    """
    Return one (2×2) Cauchy stress tensor per cell in the frame.

    Used for the spatially-resolved PINN variant (proliferation data) where
    we have stress gradients across the tissue and can apply the equilibrium
    residual loss at individual cell centroids.
    """
    cells = frame['cells']
    edge_to_cell, _ = _build_edge_map(frame)

    stresses = []
    for c_idx, cell in enumerate(cells):
        ids   = cell['vertex_ids']
        n_v   = len(ids)

        neighbor_perims, lambda_edges, boundary_flags = [], [], []
        for v in range(n_v):
            gi, gj = ids[v], ids[(v + 1) % n_v]
            rev    = (gj, gi)
            if rev in edge_to_cell:
                neighbor_perims.append(cells[edge_to_cell[rev]]['perimeter'])
                lambda_edges.append(lambda_cc)
                boundary_flags.append(False)
            else:
                neighbor_perims.append(None)
                lambda_edges.append(lambda_b)
                boundary_flags.append(True)

        sigma_c = cell_cauchy_stress(
            pts            = cell['vertices'],
            P_alpha        = cell['perimeter'],
            A_alpha        = cell['area'],
            neighbor_perims= neighbor_perims,
            lambda_edges   = lambda_edges,
            boundary_flags = boundary_flags,
            K=K, gamma=gamma, A0=A0, lambda_b=lambda_b,
        )
        stresses.append(sigma_c)

    return stresses
