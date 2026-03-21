"""CLI entry-point — run a single MAPDL USERMAT patch test.

Usage
-----
    python run_patch_test.py configs/1x1_tension.yaml
    python run_patch_test.py configs/4x4_shear.yaml --verbose
"""

import argparse
import logging
import sys

from mapdl_toolbox.runner import run_test


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a single MAPDL USERMAT patch test from a YAML config.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="Path to the test config YAML file.")
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-8s  %(name)s — %(message)s",
        stream=sys.stdout,
    )

    summary = run_test(args.config)

    print("\n── Test summary " + "─" * 45)
    for key, val in summary.items():
        if isinstance(val, float):
            print(f"  {key:<30s}  {val:+.6g}")
        else:
            print(f"  {key:<30s}  {val}")
    print("─" * 61)

    return 0


if __name__ == "__main__":
    sys.exit(main())
