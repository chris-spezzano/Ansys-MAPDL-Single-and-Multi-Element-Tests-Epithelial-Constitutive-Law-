"""Quick smoke-test for the vtu_parser geometry helpers."""
import sys, math
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[2]))

import numpy as np
from extensions.pinn.vtu_parser import _polygon_area, _polygon_perimeter, _edge_shape_tensor

# --- Test 1: regular hexagon (circumradius = 1) ----------------------------
theta   = [math.pi/6 + i * math.pi/3 for i in range(6)]
hex_pts = np.array([[math.cos(t), math.sin(t)] for t in theta])
A = _polygon_area(hex_pts)
P = _polygon_perimeter(hex_pts)
q = P / math.sqrt(A)

A_expected = 3 * math.sqrt(3) / 2
P_expected = 6.0
q_expected = 2 * 6 ** 0.25 * 3 ** (-0.25)   # = P/sqrt(A) for regular hex ~ 3.7228

assert abs(A - A_expected) < 1e-10, f"Area wrong: {A}"
assert abs(P - P_expected) < 1e-10, f"Perimeter wrong: {P}"
print(f"Hexagon  A={A:.5f}  P={P:.5f}  q={q:.5f}  ✓")

M = _edge_shape_tensor(hex_pts)
assert abs(M.trace() - 1.0) < 1e-10, f"tr(M) != 1: {M.trace()}"
aniso = abs(np.linalg.eigvalsh(M)[1] - np.linalg.eigvalsh(M)[0])
assert aniso < 1e-10, f"Hexagon should be isotropic, got aniso={aniso}"
print(f"Hexagon  M_11={M[0,0]:.5f}  M_22={M[1,1]:.5f}  anisotropy={aniso:.2e}  ✓")

# --- Test 2: 2×1 rectangle — elongated in x --------------------------------
rect_pts = np.array([[0,0],[2,0],[2,1],[0,1]], dtype=float)
A_r = _polygon_area(rect_pts)
P_r = _polygon_perimeter(rect_pts)
M_r = _edge_shape_tensor(rect_pts)

assert abs(A_r - 2.0) < 1e-10, f"Rect area wrong: {A_r}"
assert abs(P_r - 6.0) < 1e-10, f"Rect perim wrong: {P_r}"
assert M_r[0, 0] > M_r[1, 1], "M_11 should > M_22 for x-elongated cell"
print(f"Rectangle A={A_r:.5f}  P={P_r:.5f}  M_11={M_r[0,0]:.4f}  M_22={M_r[1,1]:.4f}  ✓")

# --- Test 3: vm_stress on a tiny 2-cell mock frame -------------------------
from extensions.pinn.vm_stress import tissue_stress

# Build a minimal mock frame: two hexagons side by side
# (vertices hand-crafted so they share one edge)
def hexagon_vertices(cx, cy, r=0.5):
    return [[cx + r*math.cos(math.pi/6 + i*math.pi/3),
             cy + r*math.sin(math.pi/6 + i*math.pi/3)] for i in range(6)]

v_left  = hexagon_vertices(0.0, 0.0)
v_right = hexagon_vertices(1.0, 0.0)

all_pts = np.array(v_left + v_right, dtype=float)

frame_mock = {
    'timestep' : 0,
    'n_cells'  : 2,
    'n_vertices': len(all_pts),
    'vertex_xy': all_pts,
    'cells': [
        {
            'vertex_ids'        : list(range(6)),
            'vertices'          : np.array(v_left),
            'area'              : _polygon_area(np.array(v_left)),
            'perimeter'         : _polygon_perimeter(np.array(v_left)),
            'shape_index'       : _polygon_perimeter(np.array(v_left)) / math.sqrt(_polygon_area(np.array(v_left))),
            'centroid'          : np.array(v_left).mean(axis=0),
            'edge_shape_tensor' : _edge_shape_tensor(np.array(v_left)),
            'cell_type'         : None,
            'target_area'       : None,
        },
        {
            'vertex_ids'        : list(range(6, 12)),
            'vertices'          : np.array(v_right),
            'area'              : _polygon_area(np.array(v_right)),
            'perimeter'         : _polygon_perimeter(np.array(v_right)),
            'shape_index'       : _polygon_perimeter(np.array(v_right)) / math.sqrt(_polygon_area(np.array(v_right))),
            'centroid'          : np.array(v_right).mean(axis=0),
            'edge_shape_tensor' : _edge_shape_tensor(np.array(v_right)),
            'cell_type'         : None,
            'target_area'       : None,
        },
    ],
}

sigma = tissue_stress(frame_mock, K=50.0, gamma=1.0, A0=1.0, lambda_cc=0.7, lambda_b=1.0)
assert sigma.shape == (2, 2), f"sigma shape wrong: {sigma.shape}"
# Cauchy stress should be symmetric
assert abs(sigma[0,1] - sigma[1,0]) < 1e-10, "Stress not symmetric"
print(f"Tissue stress  σ_xx={sigma[0,0]:.4f}  σ_yy={sigma[1,1]:.4f}  σ_xy={sigma[0,1]:.4f}  ✓")

print("\nAll smoke tests passed.")
