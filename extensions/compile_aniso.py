"""Compile the anisotropic-growth USERMAT (usermat_growth_aniso.F).

Mirrors compile_extended.py but patches the *deck,usermatps section with
extensions/usermat_growth_aniso.F instead of usermat_extended.F.

The original usermat.F in the ANSYS custom directory is left untouched
until the moment of writing; the backup lives at extensions/usermat_base_backup.F
(same location used by compile_extended.py).

Usage
-----
    python extensions/compile_aniso.py
    python extensions/compile_aniso.py --src "path/to/usermat.F"
    python extensions/compile_aniso.py --restore    # revert to original
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapdl_toolbox.config import load_config      # noqa: E402
from mapdl_toolbox.compiler import compile_usermat  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────

_ORIGINAL_F  = Path(r"D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F")
_ANISO_PS    = Path(__file__).parent / "usermat_growth_aniso.F"
_BACKUP_F    = Path(__file__).parent / "usermat_base_backup.F"

_MARKER_PS   = "*deck,usermatps"
_MARKER_HARM = "*deck,usermat_harm"


def patch_source(original_path: Path, aniso_ps_path: Path) -> str:
    """Return combined Fortran source with the aniso usermatps deck spliced in."""
    orig = original_path.read_text(encoding="latin-1")
    ext  = aniso_ps_path.read_text(encoding="latin-1")

    idx_ps   = orig.find(_MARKER_PS)
    idx_harm = orig.find(_MARKER_HARM)

    if idx_ps < 0:
        raise RuntimeError(
            f"Could not find '{_MARKER_PS}' in {original_path}. "
            "Has the original usermat.F been modified?"
        )
    if idx_harm < 0:
        raise RuntimeError(
            f"Could not find '{_MARKER_HARM}' in {original_path}."
        )

    ext_section = ext.rstrip() + "\n\n"
    patched = orig[:idx_ps] + ext_section + orig[idx_harm:]
    log.info(
        "Patched: replaced usermatps section (%d chars) with aniso version (%d chars)",
        idx_harm - idx_ps, len(ext_section),
    )
    return patched


def compile_aniso(src_override: Path | None = None) -> Path:
    """Patch + compile and return path to the produced DLL."""
    original = src_override or _ORIGINAL_F

    if not original.exists():
        raise FileNotFoundError(f"Original usermat.F not found: {original}")
    if not _ANISO_PS.exists():
        raise FileNotFoundError(f"Aniso deck not found: {_ANISO_PS}")

    patched_source = patch_source(original, _ANISO_PS)

    dest_dir = original.parent
    dest_f   = dest_dir / "usermat.F"

    # Back up original outside the ANSYS dir (shared with compile_extended.py)
    if not _BACKUP_F.exists():
        _BACKUP_F.write_text(original.read_text(encoding="latin-1"), encoding="latin-1")
        log.info("Original backed up to: %s", _BACKUP_F)

    # Remove stale backup artifacts from the ANSYS dir
    for stale_name in ("usermat_base_backup.F", "usermat_base_backup.obj"):
        stale = dest_dir / stale_name
        if stale.exists():
            stale.unlink()
            log.info("Removed stale artifact: %s", stale)

    dest_f.write_text(patched_source, encoding="latin-1")
    log.info("Patched source written to: %s", dest_f)

    cfg = load_config(ROOT / "configs" / "defaults.yaml")
    dll = compile_usermat(dest_f, cfg["build"])

    log.info("Anisotropic-growth DLL ready: %s", dll)
    return dll


def restore_original() -> None:
    """Restore the original (un-patched) usermat.F from backup."""
    backup = _BACKUP_F
    if not backup.exists():
        legacy = _ORIGINAL_F.parent / "usermat_base_backup.F"
        if legacy.exists():
            backup = legacy
        else:
            raise FileNotFoundError(
                f"No backup found at {_BACKUP_F}. Cannot restore."
            )
    _ORIGINAL_F.write_text(backup.read_text(encoding="latin-1"), encoding="latin-1")
    log.info("Restored original usermat.F from: %s", backup)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile anisotropic-growth USERMAT (usermat_growth_aniso.F)."
    )
    parser.add_argument("--src", metavar="PATH",
                        help="Path to the original usermat.F (default: ANSYS custom dir)")
    parser.add_argument("--restore", action="store_true",
                        help="Restore the original usermat.F from backup.")
    args = parser.parse_args()

    if args.restore:
        restore_original()
    else:
        src = Path(args.src) if args.src else None
        compile_aniso(src)


if __name__ == "__main__":
    main()
