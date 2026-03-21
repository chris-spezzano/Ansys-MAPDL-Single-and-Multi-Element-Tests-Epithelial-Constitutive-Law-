"""Patch the original usermat.F with the extended usermatps deck, then compile.

Strategy
--------
The original usermat.F contains six decks (usermat router, usermat1d, usermat3d,
usermatbm, usermatps, usermat_harm).  Rather than duplicating all six, this
script splices the extended usermatps section from extensions/usermat_extended.F
into a temporary combined file and compiles that — leaving the original untouched.

Usage
-----
    python extensions/compile_extended.py
    python extensions/compile_extended.py --src "path/to/usermat.F"  (alternate src)
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Project root is one level up from extensions/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mapdl_toolbox.config import load_config  # noqa: E402
from mapdl_toolbox.compiler import compile_usermat  # noqa: E402

# ── Paths ──────────────────────────────────────────────────────────────────────

_ORIGINAL_F    = Path(r"D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F")
_EXTENDED_PS   = Path(__file__).parent / "usermat_extended.F"

# Backup stored OUTSIDE the ANSYS winx64 dir so ANSUSERSHARED.BAT does not
# compile it alongside usermat.F (which would produce duplicate symbols).
_BACKUP_F = Path(__file__).parent / "usermat_base_backup.F"

# Deck markers used to locate the section to replace
_MARKER_PS   = "*deck,usermatps"
_MARKER_HARM = "*deck,usermat_harm"


def patch_source(original_path: Path, extended_ps_path: Path) -> str:
    """Return the full combined Fortran source with the extended usermatps spliced in.

    Replaces everything from ``*deck,usermatps`` up to (but not including)
    ``*deck,usermat_harm`` with the contents of *extended_ps_path*.
    """
    orig = original_path.read_text(encoding="latin-1")
    ext  = extended_ps_path.read_text(encoding="latin-1")

    idx_ps   = orig.find(_MARKER_PS)
    idx_harm = orig.find(_MARKER_HARM)

    if idx_ps < 0:
        raise RuntimeError(
            f"Could not find '{_MARKER_PS}' in {original_path}. "
            "Has the original usermat.F been modified?"
        )
    if idx_harm < 0:
        raise RuntimeError(
            f"Could not find '{_MARKER_HARM}' in {original_path}. "
            "Unexpected file structure."
        )

    # Ensure the extended section ends with a newline before appending usermat_harm
    ext_section = ext.rstrip() + "\n\n"

    patched = orig[:idx_ps] + ext_section + orig[idx_harm:]
    log.info(
        "Patched: replaced usermatps section (%d chars) with extended version (%d chars)",
        idx_harm - idx_ps,
        len(ext_section),
    )
    return patched


def compile_extended(src_override: Path | None = None) -> Path:
    """Patch + compile and return the path to the produced DLL.

    Parameters
    ----------
    src_override:
        If given, use this path as the *original* usermat.F instead of the
        default ANSYS custom directory.
    """
    original = src_override or _ORIGINAL_F

    if not original.exists():
        raise FileNotFoundError(f"Original usermat.F not found: {original}")
    if not _EXTENDED_PS.exists():
        raise FileNotFoundError(f"Extended PS deck not found: {_EXTENDED_PS}")

    patched_source = patch_source(original, _EXTENDED_PS)

    # Write patched source to a temp file alongside the original so that
    # ANSUSERSHARED.BAT can pick it up as usermat.F
    dest_dir = original.parent
    dest_f   = dest_dir / "usermat.F"

    # Back up the original OUTSIDE dest_dir so ANSUSERSHARED.BAT does not
    # also compile the backup and cause duplicate-symbol link errors.
    backup = _BACKUP_F
    if not backup.exists():
        backup.write_text(original.read_text(encoding="latin-1"), encoding="latin-1")
        log.info("Original backed up to: %s", backup)

    # If a stale backup .F was left in the ANSYS dir from a previous run,
    # remove it (and its compiled .obj) now so the linker sees only one copy.
    for stale_name in ("usermat_base_backup.F", "usermat_base_backup.obj"):
        stale = dest_dir / stale_name
        if stale.exists():
            stale.unlink()
            log.info("Removed stale artifact: %s", stale)

    dest_f.write_text(patched_source, encoding="latin-1")
    log.info("Patched source written to: %s", dest_f)

    # Use the standard compiler pipeline
    cfg = load_config(ROOT / "configs" / "defaults.yaml")
    dll = compile_usermat(dest_f, cfg["build"])

    log.info("Extended DLL ready: %s", dll)
    return dll


def restore_original() -> None:
    """Overwrite the patched usermat.F with the original backup.

    Call this to revert to the baseline USERMAT before running earlier scripts
    that were compiled against the original DLL.

    After restoring, re-run the standard compile step (or
    ``run_batch.py --compile``) to rebuild the unextended DLL.
    """
    dest_f = _ORIGINAL_F
    backup = _BACKUP_F

    # Also check legacy location (backup stored inside winx64 by old code)
    if not backup.exists():
        legacy = dest_f.parent / "usermat_base_backup.F"
        if legacy.exists():
            backup = legacy
        else:
            raise FileNotFoundError(
                f"No backup found at {_BACKUP_F} (or legacy {legacy}). "
                "Cannot restore — original may never have been backed up."
            )

    dest_f.write_text(backup.read_text(encoding="latin-1"), encoding="latin-1")
    log.info("Restored original usermat.F from backup: %s", backup)
    log.info("Re-compile the base DLL: python -m mapdl_toolbox.compiler  (or run_batch.py --compile)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile extended epithelial USERMAT (kappa0 + M_ij + wound healing)."
    )
    parser.add_argument(
        "--src",
        metavar="PATH",
        help="Path to the original usermat.F (default: ANSYS custom dir)",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Restore the original (unextended) usermat.F from backup instead of compiling.",
    )
    args = parser.parse_args()
    if args.restore:
        restore_original()
    else:
        src = Path(args.src) if args.src else None
        compile_extended(src)


if __name__ == "__main__":
    main()
