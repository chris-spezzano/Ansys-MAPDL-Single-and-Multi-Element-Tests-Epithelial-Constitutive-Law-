"""Direct minimal clone of run_directional_growth_test.py setup — no imports from it."""
import logging, os, sys, yaml
from pathlib import Path
# Set ANS_USER_PATH BEFORE launching MAPDL so the custom DLL is properly linked
os.environ["ANS_USER_PATH"] = r"D:\ANSYS Inc\v252\ansys\custom\user\winx64"
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

from mapdl_toolbox.config import _deep_merge
from mapdl_toolbox.material import prepare_environment
from mapdl_toolbox.runner import connect_mapdl
from mapdl_toolbox import mesh as _mesh_toolbox
from extensions.boundary_extended import apply_boundary_conditions
from extensions.solver_extended import dispatch_solution

ROOT = Path(__file__).parent
_EXTENDED_DEFAULTS = ROOT / "extensions" / "configs" / "defaults_extended.yaml"
_DEFAULT_CFG       = ROOT / "extensions" / "configs" / "directional_growth.yaml"

with open(_EXTENDED_DEFAULTS) as fh:
    defaults = yaml.safe_load(fh)
with open(_DEFAULT_CFG) as fh:
    overrides = yaml.safe_load(fh) or {}
cfg = _deep_merge(defaults, overrides)
cfg["output"]["results_dir"] = cfg["output"]["results_dir"].replace("{name}", cfg.get("name", "test"))

mapdl_cfg = cfg["mapdl"]
mesh_cfg  = cfg["mesh"]
sol_cfg   = cfg["solver"]

# === Inline _apply_material_aniso ===
def _apply_material_aniso(mapdl, mat_cfg):
    nstatev = int(mat_cfg.get("nstatev", 0))
    nparams = int(mat_cfg["nparams"])
    mat_id  = int(mat_cfg["id"])
    if nstatev > 0:
        mapdl.tb("STATE", mat_id, "", nstatev)
    mapdl.tb("USER", mat_id, "", nparams)
    param_keys = ["K_mod","A0","gamma0","Lambda0","kappa0","D_r","lambda_decay","G_inf","tau_G","G_inf_y"]
    params_dict = mat_cfg.get("params", {})
    values = [float(params_dict.get(k, 0.0)) for k in param_keys[:nparams]]
    for start in range(0, nparams, 6):
        chunk = values[start:start + 6]
        mapdl.tbdata(start + 1, *chunk)
    log.info("Material %d: nparams=%d, nstatev=%d", mat_id, nparams, nstatev)

prepare_environment(mapdl_cfg)
mapdl = connect_mapdl(mapdl_cfg)

print(f"solver mode={sol_cfg.get('mode','static')!r}  nsubst={sol_cfg.get('nsubst')}")
print("=== Direct inline test (no imports from run_directional_growth_test) ===")
try:
    mapdl.clear()
    mapdl.prep7()
    _mesh_toolbox.build_mesh(mapdl, mesh_cfg)
    _apply_material_aniso(mapdl, cfg["material"])
    apply_boundary_conditions(mapdl, mesh_cfg, cfg["boundary_conditions"])
    mapdl.finish()
    sol_cfg_exec = dict(sol_cfg)
    sol_cfg_exec["_mesh_Ly"] = float(mesh_cfg.get("Ly", 1.0))
    print(f"dispatch mode={sol_cfg_exec.get('mode')!r}")
    dispatch_solution(mapdl, sol_cfg_exec)
    print("PASS: solve completed")
except Exception as e:
    print("FAIL:", type(e).__name__, str(e)[:200])
finally:
    try:
        mapdl.exit()
    except Exception:
        pass
