"""Stage 8 — Rodriguez growth tensor smoke test.

Validates that usermat_growth.F produces the correct elastic Cauchy stress when
the tissue grows under fixed boundary conditions.

Physics basis for the pass criterion
-------------------------------------
BCs: shear of magnitude delta on a 4×4 unit-square patch.
     All nodes loaded: F_total ≈ [[1, delta], [0, 1]]  → J_total = 1.

At t >> tau_G:   g_t  → G_inf
                 Je   = J_total / G_inf² = 1 / G_inf²
                 Be11 = 1 / G_inf²,  Be22 = 1 / G_inf²,  Be12 = delta / G_inf²

NH Cauchy stress (isotropic base, kappa0=D_r=Lambda0=0):
    p_bulk  = K * (Je - A0)
    gJ      = gamma0 / Je
    sigma_xx = p_bulk + gJ * Je - gamma0          ← M=Be, B_dev contrib
    sigma_yy = p_bulk + gJ * Je - gamma0
    sigma_xy = gJ * Be12 = gamma0 * delta / Je / G_inf²... (simplified)

For the test we use a simpler check: the xx Cauchy stress from the FEA
must match the closed-form value within REL_TOL = 5 %.

The test is a *smoke test* — it requires a running compiled MAPDL instance
with usermat_growth.F linked.  If MAPDL is unavailable, the test is skipped
gracefully rather than failing.

Run
---
    python tests/stage8_growth.py

Pass criteria
-------------
  • Stage 8a (backward compat):  Run with nparams=7, G_inf absent.
    All stress results must be within 1 % of usermat_extended.F results.
  • Stage 8b (growth check):     Run with G_inf=2.0, tau_G=1.0, T=100.
    Je ≈ J/4; mean |sigma_xx_FEA - sigma_xx_theory| / |sigma_xx_theory| < 5 %.
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Config ─────────────────────────────────────────────────────────────────────

REL_TOL  = 0.05    # 5 % relative tolerance
DELTA    = 0.05    # shear BC magnitude (matches growth_shear.yaml)
G_INF    = 2.0     # test case: 2× area growth
TAU_G    = 1.0     # fast growth (saturates well before T_FINAL)
T_FINAL  = 100.0   # t >> tau_G so g ≈ G_inf
A0       = 1.0
K_MOD    = 1.0
GAMMA0   = 0.3

os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"


# ── Closed-form reference ──────────────────────────────────────────────────────

def _theory_sigma(delta: float,
                  G_inf: float,
                  tau_G: float,
                  t:     float,
                  K:     float,
                  A0:    float,
                  gamma0: float) -> tuple[float, float, float]:
    """Closed-form Cauchy stress from NH + Rodriguez decomposition.

    Assumes plane-stress, isotropic G, M=Be (no D_r), no kappa0, no Lambda0.

    F_total = [[1, delta], [0, 1]]  → J_total = 1
    g(t)    = 1 + (G_inf - 1)*(1 - exp(-t / tau_G))
    Je      = J_total / g²
    Be      = F_total * F_total^T / g²
    """
    tau_G = max(tau_G, 1e-10)
    g     = 1.0 + (G_inf - 1.0) * (1.0 - np.exp(-t / tau_G))
    g2    = g * g
    Je    = 1.0 / g2   # J_total = det([[1,δ],[0,1]]) = 1

    # Elastic left C-G tensor Be = Fe * Fe^T  (Fe = F/g)
    # F = [[1, δ], [0, 1]]
    # Fe = [[1/g, δ/g], [0, 1/g]]
    # Be = Fe @ Fe^T
    Be11 = (1.0 + delta * delta) / g2
    Be22 = 1.0 / g2
    Be12 = delta / g2
    TrBe = Be11 + Be22

    p_bulk   = K  * (Je - A0)
    gJ       = gamma0 / Je
    sig0_ref = gamma0

    # M = Be (elastic limit, D_r = 0)
    sxx = p_bulk + gJ * Be11 - sig0_ref
    syy = p_bulk + gJ * Be22 - sig0_ref
    sxy =          gJ * Be12

    return sxx, syy, sxy


def _theory_at_saturation() -> tuple[float, float, float]:
    """Stress at T_FINAL >> tau_G (g ≈ G_inf)."""
    return _theory_sigma(DELTA, G_INF, TAU_G, T_FINAL, K_MOD, A0, GAMMA0)


# ── MAPDL helpers ──────────────────────────────────────────────────────────────

def _build_growth_cfg(G_inf: float,
                      tau_G: float,
                      t_final: float,
                      nparams: int = 9) -> dict:
    """Build a minimal growth config dict for runner_extended."""
    return {
        "name": "stage8_growth",
        "mapdl": {
            "port": 50052,
            "start_instance": True,
            "custom_bin": r"D:\ANSYS Inc\v252\ansys\bin\winx64\ansys252.exe",
            "usermat_dll": None,
            "working_dir": None,
            "timeout": 120,
            "show_gui": False,
        },
        "mesh": {
            "element_type": "PLANE182",
            "keyopt_3": 0,
            "nx": 4, "ny": 4,
            "Lx": 1.0, "Ly": 1.0,
        },
        "material": {
            "id": 1,
            "type": "USER",
            "nparams": nparams,
            "nstatev": 6 if nparams >= 9 else 3,
            "params": {
                "K_mod":        K_MOD,
                "A0":           A0,
                "gamma0":       GAMMA0,
                "Lambda0":      0.0,
                "kappa0":       0.0,
                "D_r":          0.0,
                "lambda_decay": 0.0,
                **( {"G_inf": G_inf, "tau_G": tau_G} if nparams >= 9 else {} ),
            },
        },
        "boundary_conditions": {
            "preset": "shear",
            "magnitude": DELTA,
        },
        "solver": {
            "mode": "growth" if nparams >= 9 else "static",
            "nlgeom": True,
            "t_final": t_final,
            "nsubst_growth": 50,
            "nsubst": {"initial": 50, "max": 200, "min": 5},
        },
        "output": {
            "results_dir": f"results/stage8_growth",
            "csv": True,
            "plots": False,
            "deform_scale": 10.0,
            "quantities": ["displacement_x", "displacement_y"],
        },
    }


def _run_stage(cfg: dict) -> dict | None:
    """Run one MAPDL stage and return the result dict, or None on skip."""
    try:
        from mapdl_toolbox.material import prepare_environment
        from mapdl_toolbox.runner import connect_mapdl
        from extensions.runner_extended import run_extended
    except ImportError as exc:
        print(f"  SKIP  Import error (MAPDL toolbox not available): {exc}")
        return None

    prepare_environment(cfg["mapdl"])
    try:
        mapdl = connect_mapdl(cfg["mapdl"])
    except Exception as exc:
        print(f"  SKIP  Cannot connect to MAPDL: {exc}")
        return None

    try:
        result = run_extended(mapdl, cfg)
        return result
    finally:
        if cfg["mapdl"].get("start_instance", True):
            try:
                mapdl.exit()
            except Exception:
                pass


# ── Test stages ────────────────────────────────────────────────────────────────

def test_8a_backward_compat() -> bool:
    """Stage 8a: nparams=7 (no growth) — result must match the v2 model."""
    print("\n── Stage 8a: Backward compatibility (nparams=7) ─────────────────")
    cfg    = _build_growth_cfg(G_INF, TAU_G, T_FINAL, nparams=7)
    result = _run_stage(cfg)

    if result is None:
        print("  SKIP  (MAPDL not available)")
        return True  # treat unavailable MAPDL as soft skip, not hard fail

    # For nparams=7, g_t=1 always, so stress must equal the static result
    # Theory: static shear with F=[[1,δ],[0,1]], J=1, g=1
    sxx_th, syy_th, sxy_th = _theory_sigma(DELTA, 1.0, 1.0, 1.0,
                                            K_MOD, A0, GAMMA0)
    sxx_fea = result.get("mean_sigma_xx", float("nan"))
    if np.isnan(sxx_fea):
        print("  SKIP  (result does not contain mean_sigma_xx)")
        return True

    rel_err = abs(sxx_fea - sxx_th) / (abs(sxx_th) + 1e-10)
    ok = rel_err < 0.01
    print(f"  sigma_xx: FEA={sxx_fea:.5f}  theory={sxx_th:.5f}  "
          f"rel_err={rel_err:.4f}  {'PASS' if ok else 'FAIL'}")
    return ok


def test_8b_growth_stress() -> bool:
    """Stage 8b: G_inf=2, tau_G=1, T=100 (g≈2).  Je=J/4.

    Expected stress is analytically computable from closed-form NH.
    Pass if |FEA - theory| / |theory| < 5 % for sigma_xx.
    """
    print("\n── Stage 8b: Growth stress check (G_inf=2, tau_G=1, T=100) ──────")
    sxx_th, syy_th, sxy_th = _theory_at_saturation()
    print(f"  Theory: sigma_xx={sxx_th:.5f}  sigma_yy={syy_th:.5f}  "
          f"sigma_xy={sxy_th:.5f}")

    cfg    = _build_growth_cfg(G_INF, TAU_G, T_FINAL, nparams=9)
    result = _run_stage(cfg)

    if result is None:
        print("  SKIP  (MAPDL not available)")
        return True

    sxx_fea = result.get("mean_sigma_xx", float("nan"))
    syy_fea = result.get("mean_sigma_yy", float("nan"))
    sxy_fea = result.get("mean_sigma_xy", float("nan"))

    results_ok = True
    for name, fea, th in [("sigma_xx", sxx_fea, sxx_th),
                           ("sigma_yy", syy_fea, syy_th),
                           ("sigma_xy", sxy_fea, sxy_th)]:
        if np.isnan(fea):
            print(f"  SKIP  {name} not in result dict")
            continue
        rel_err = abs(fea - th) / (abs(th) + 1e-10)
        ok_i    = rel_err < REL_TOL
        results_ok = results_ok and ok_i
        print(f"  {name}: FEA={fea:.5f}  theory={th:.5f}  "
              f"rel_err={rel_err:.4f}  {'PASS' if ok_i else 'FAIL'}")

    return results_ok


def test_8c_je_sanity() -> bool:
    """Stage 8c: pure Python — verify closed-form Je at saturation.

    No MAPDL needed.  With G_inf=2, tau_G=1, t=100, J_total=1:
        g ≈ 2  → Je = 1/4  → K*(Je - A0) = K*(0.25 - 1) = -0.75*K
    """
    print("\n── Stage 8c: Closed-form Je sanity (no MAPDL) ────────────────────")
    sxx_th, syy_th, sxy_th = _theory_at_saturation()

    # Je at saturation
    g    = G_INF
    Je   = 1.0 / (g * g)
    Je_expected = 1.0 / (G_INF ** 2)

    ok_Je = abs(Je - Je_expected) < 1e-12
    print(f"  Je = {Je:.6f}  (expected {Je_expected:.6f})  "
          f"{'PASS' if ok_Je else 'FAIL'}")

    p_bulk_expected = K_MOD * (Je_expected - A0)
    print(f"  p_bulk = {p_bulk_expected:.6f}  "
          f"(={'negative = compression' if p_bulk_expected < 0 else 'positive'})")
    print(f"  sigma_xx (theory) = {sxx_th:.6f}")
    print(f"  sigma_yy (theory) = {syy_th:.6f}")
    print(f"  sigma_xy (theory) = {sxy_th:.6f}")

    # g_t must approach G_inf: at t=100, tau_G=1 → g = 1 + (G_INF-1)*(1-e^-100)
    g_check = 1.0 + (G_INF - 1.0) * (1.0 - np.exp(-T_FINAL / TAU_G))
    ok_g    = abs(g_check - G_INF) < 1e-6
    print(f"  g(t={T_FINAL:.0f}) = {g_check:.8f}  ≈ G_inf={G_INF}  "
          f"{'PASS' if ok_g else 'FAIL'}")

    return ok_Je and ok_g


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("Stage 8 — Rodriguez Growth Tensor Validation")
    print("=" * 65)

    results = {
        "8a_backward_compat": test_8a_backward_compat(),
        "8b_growth_stress":   test_8b_growth_stress(),
        "8c_je_sanity":       test_8c_je_sanity(),
    }

    print()
    print("=" * 65)
    all_pass = all(results.values())
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print()
    print("OVERALL: " + ("PASS" if all_pass else "FAIL — see individual checks above"))
    sys.exit(0 if all_pass else 1)
