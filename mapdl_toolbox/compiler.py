"""Compile a Fortran USERMAT source file into a shared DLL using ANSUSERSHARED.BAT.

Workflow
--------
1. Ensure ``usermat.F`` is in the Ansys custom-user directory (copy if needed).
2. Run ``ANSUSERSHARED.BAT`` which:
   a. Activates Intel oneAPI (ifx) environment via IFX_COMPILER env var
   b. Compiles all .F files in the custom dir with ``ifx``
   c. Prompts for the base filename → we pipe ``usermat`` to answer it
   d. Links ``usermatLib.dll``
3. Return the path to ``usermatLib.dll`` so the runner can set ANS_USER_PATH.

This approach uses the *shared DLL* method, not the custom-exe method (ANSCUST.BAT).
The standard ansys252.exe loads usermatLib.dll at runtime via the ANS_USER_PATH
environment variable — no custom executable needed.

Usage
-----
    from mapdl_toolbox.compiler import compile_usermat
    dll = compile_usermat(src_path, build_cfg)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def compile_usermat(src_path: str | Path, build_cfg: dict) -> Path:
    """Compile *src_path* and return the path to the produced ``usermatLib.dll``.

    Parameters
    ----------
    src_path:
        Path to your ``usermat.F`` source file.
    build_cfg:
        The ``build:`` block from the merged YAML config.  Expected keys:

        ``ansys_custom_dir`` — Ansys custom-user winx64 directory
                               (contains ``ANSUSERSHARED.BAT``)
        ``compiled_dll``     — (optional) explicit path for the output DLL;
                               if null, defaults to
                               ``{ansys_custom_dir}/usermatLib.dll``
    """
    src_path = Path(src_path).resolve()
    ansys_custom_dir = Path(build_cfg["ansys_custom_dir"]).resolve()
    compiled_dll = build_cfg.get("compiled_dll") or None

    # ── Pre-flight checks ────────────────────────────────────────────────────
    if not src_path.exists():
        raise FileNotFoundError(f"USERMAT source not found: {src_path}")

    if not ansys_custom_dir.exists():
        raise FileNotFoundError(
            f"Ansys custom-user directory not found: {ansys_custom_dir}"
        )

    ansusershared = ansys_custom_dir / "ANSUSERSHARED.bat"
    if not ansusershared.exists():
        raise FileNotFoundError(
            f"ANSUSERSHARED.bat not found in {ansys_custom_dir}. "
            "Verify build.ansys_custom_dir in defaults.yaml."
        )

    # ── Ensure source is in the custom dir (already there = skip copy) ───────
    dest = ansys_custom_dir / "usermat.F"
    if src_path.resolve() != dest.resolve():
        shutil.copy2(src_path, dest)
        log.info("Copied %s -> %s", src_path, dest)
    else:
        log.info("Source already in custom dir -- skipping copy: %s", dest)

    # ── Delete stale DLL so a compile failure is never masked ────────────────
    stale_dll = ansys_custom_dir / "usermatLib.dll"
    if stale_dll.exists():
        stale_dll.unlink()
        log.debug("Removed stale usermatLib.dll before recompile.")

    # ── Patch ANSUSERSHARED.BAT for installed oneAPI version ─────────────────    # The shipped script hard-codes IFX_COMPILER23 but oneAPI 2025 only sets
    # IFX_COMPILER25.  Additionally the vars.bat path uses "\.." which reaches
    # the compiler root, but in oneAPI 2025 vars.bat lives directly inside the
    # version folder (IFX_HOME\env\vars.bat, not IFX_HOME\..\env\vars.bat).
    bat_src = ansusershared.read_text(encoding="utf-8", errors="replace")
    bat_patched = (
        bat_src
        .replace('set "IFX_HOME=%IFX_COMPILER23%"', 'set "IFX_HOME=%IFX_COMPILER25%"')
        .replace('%IFX_HOME%\\..\env\vars.bat', '%IFX_HOME%\\env\\vars.bat')
        .replace('%IFX_HOME%\\..\\env\\vars.bat', '%IFX_HOME%\\env\\vars.bat')
    )
    patched_bat = ansys_custom_dir / "_ansusershared_patched.bat"
    patched_bat.write_text(bat_patched, encoding="utf-8")
    log.debug("Patched ANSUSERSHARED.BAT written to %s", patched_bat)

    # ── Run ANSUSERSHARED.BAT non-interactively ───────────────────────────────
    # The script compiles all .F files first (no prompt), then enters an
    # interactive loop asking for a base filename to link.  We pipe "usermat"
    # + a blank line to answer the prompt once and then exit the loop.
    log.info("Compiling USERMAT via ANSUSERSHARED.BAT …")

    result = subprocess.run(
        ["cmd", "/c", str(patched_bat)],
        input="usermat\n\n",          # answer the filename prompt, then blank to exit loop
        capture_output=True,
        text=True,
        cwd=str(ansys_custom_dir),    # run from the custom dir (script expects this)
    )

    # Log all output so the user can see compiler/linker messages
    if result.stdout:
        for line in result.stdout.splitlines():
            log.debug("[ansusershared] %s", line)
    if result.stderr:
        for line in result.stderr.splitlines():
            log.warning("[ansusershared stderr] %s", line)

    # ── Locate output DLL ─────────────────────────────────────────────────────
    if compiled_dll:
        dll_path = Path(compiled_dll)
    else:
        dll_path = ansys_custom_dir / "usermatLib.dll"

    if not dll_path.exists():
        raise RuntimeError(
            f"ANSUSERSHARED.BAT finished but DLL not found: {dll_path}\n"
            "Check the compile/link logs above for errors.\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    log.info("usermatLib.dll ready: %s", dll_path)
    return dll_path
