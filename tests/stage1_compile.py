"""Stage 1 — Compilation test.

Patches the original usermat.F with the extended usermatps deck and
compiles.  Checks the DLL exists and prints its size as a sanity check.

Run:
    python tests/stage1_compile.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "extensions"))

from extensions.compile_extended import compile_extended

dll = compile_extended()

assert dll.exists(), f"FAIL: DLL not found at {dll}"
size_kb = dll.stat().st_size // 1024
print(f"PASS  DLL exists: {dll}  ({size_kb} KB)")
