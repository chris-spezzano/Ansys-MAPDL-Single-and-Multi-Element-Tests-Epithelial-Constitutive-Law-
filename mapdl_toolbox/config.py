"""Config loader: deep-merges a per-test YAML with configs/defaults.yaml."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_DEFAULTS_PATH = Path(__file__).parent.parent / "configs" / "defaults.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict that is *override* recursively merged into *base*."""
    result = copy.deepcopy(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a test YAML config, deep-merged on top of defaults.yaml.

    The placeholder ``{name}`` in ``output.results_dir`` is substituted
    with the resolved test name after merging.
    """
    with open(_DEFAULTS_PATH) as fh:
        defaults: dict = yaml.safe_load(fh)
    with open(config_path) as fh:
        overrides: dict = yaml.safe_load(fh) or {}

    merged = _deep_merge(defaults, overrides)

    # Interpolate {name} in the results output path.
    name: str = merged.get("name", "unnamed")
    merged["output"]["results_dir"] = (
        merged["output"]["results_dir"].replace("{name}", name)
    )
    return merged
