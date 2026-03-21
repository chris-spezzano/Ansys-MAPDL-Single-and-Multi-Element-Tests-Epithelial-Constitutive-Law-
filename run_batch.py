"""CLI entry-point — batch-run all MAPDL USERMAT patch tests in a directory.

All *.yaml files in the target directory are run in sorted order; defaults.yaml
is always skipped.  When all tests use ``start_instance: false`` (the default),
a single shared MAPDL connection is established upfront — one gRPC reconnect
per test is avoided and the MAPDL process is never killed between tests.

Usage
-----
    python run_batch.py                              # uses configs/ directory
    python run_batch.py configs/ -o results/
    python run_batch.py configs/ --verbose
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

from mapdl_toolbox.compiler import compile_usermat
from mapdl_toolbox.config import load_config
from mapdl_toolbox.runner import connect_mapdl, run_test

log = logging.getLogger("run_batch")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch-run all MAPDL USERMAT patch tests in a config directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "configs_dir",
        nargs="?",
        default="configs",
        help="Directory containing test YAML files (default: configs/).",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="results",
        help="Directory for the batch summary CSV (default: results/).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    parser.add_argument(
        "--compile",
        metavar="USERMAT_F",
        default=None,
        help="Path to usermat.f to compile before running batch. "
             "Requires Intel oneAPI and build settings in defaults.yaml.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-8s  %(name)s — %(message)s",
        stream=sys.stdout,
    )

    configs_dir = Path(args.configs_dir)
    yaml_files = sorted(
        p for p in configs_dir.glob("*.yaml") if p.name != "defaults.yaml"
    )

    if not yaml_files:
        log.error("No test YAML files found in '%s'.", configs_dir)
        return 1

    log.info("Found %d test config(s) in '%s'.", len(yaml_files), configs_dir)

    # ── Optional compile step ─────────────────────────────────────────────────
    compiled_dll: Path | None = None
    if args.compile:
        build_cfg = load_config(configs_dir / "defaults.yaml").get("build", {})
        log.info("Compiling USERMAT from %s …", args.compile)
        try:
            compiled_dll = compile_usermat(args.compile, build_cfg)
            log.info("Compilation succeeded: %s", compiled_dll)
            # Set ANS_USER_PATH to the DLL directory so MAPDL instances
            # launched later find our custom DLL instead of the default stub.
            # ANS_USER_PATH must be the DIRECTORY, not the full file path.
            os.environ["ANS_USER_PATH"] = str(compiled_dll.parent)
            log.info("ANS_USER_PATH set to: %s", compiled_dll.parent)
        except Exception as exc:
            log.error("Compilation failed: %s", exc)
            return 1

    # ── Shared MAPDL connection for start_instance=false tests ───────────────
    # Read the mapdl section from the first config (all batch tests are expected
    # to share the same connection settings when reusing a running MAPDL server).
    first_cfg = load_config(yaml_files[0])
    mapdl_cfg = first_cfg["mapdl"]

    shared_mapdl = None
    if not mapdl_cfg.get("start_instance", False):
        shared_mapdl = connect_mapdl(mapdl_cfg)
        log.info(
            "Shared MAPDL connection opened on port %s.", mapdl_cfg.get("port")
        )

    summaries: list[dict] = []
    failed: list[str] = []
    skipped: list[str] = []

    for yaml_path in yaml_files:
        log.info("═" * 60)

        # ── Auto-skip USER material configs when no DLL is configured ─────────
        cfg = load_config(yaml_path)
        # If we just compiled a new exe, inject it into this config's mapdl block
        if compiled_dll:
            cfg.setdefault("mapdl", {})["usermat_dll"] = str(compiled_dll)
        mat_type = cfg.get("material", {}).get("type", "USER").upper()
        has_dll = bool(cfg.get("mapdl", {}).get("usermat_dll"))
        if mat_type == "USER" and not has_dll:
            log.warning(
                "⊘ SKIPPED %s — material type USER but no usermat_dll configured. "
                "Compile your Fortran USERMAT and set mapdl.usermat_dll in the config.",
                yaml_path.name,
            )
            skipped.append(yaml_path.name)
            continue

        # ── Manual skip flag ──────────────────────────────────────────────────
        if cfg.get("skip", False):
            reason = cfg.get("skip_reason", "skip: true in config")
            log.warning("⊘ SKIPPED %s — %s", yaml_path.name, reason)
            skipped.append(yaml_path.name)
            continue

        log.info("▶ Starting: %s", yaml_path.name)
        try:
            summary = run_test(yaml_path, mapdl=shared_mapdl)
            summaries.append(summary)
            log.info("✓ Finished: %s", yaml_path.name)
        except Exception as exc:
            log.error(
                "✗ FAILED %s: %s", yaml_path.name, exc,
                exc_info=args.verbose,
            )
            failed.append(yaml_path.name)

    # ── Batch summary CSV ─────────────────────────────────────────────────────
    if summaries:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "summary.csv"

        all_keys = list(summaries[0].keys())
        with open(summary_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(summaries)

        log.info("Batch summary written → %s", summary_path)

    log.info("═" * 60)
    log.info(
        "Batch complete: %d passed, %d skipped, %d failed.",
        len(summaries), len(skipped), len(failed),
    )
    if skipped:
        log.info("Skipped configs: %s", ", ".join(skipped))
    if failed:
        log.warning("Failed configs: %s", ", ".join(failed))

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
