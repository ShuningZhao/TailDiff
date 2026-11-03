"""
Centralized configuration loader for TailDiff.

Loads defaults from config.yaml, flattens model-specific sections,
and lets CLI arguments override any value.

Usage in a script:
    from utils.config import load_config
    opt = load_config(model='diffusion')      # merges diffusion section
    opt = load_config(model='tailgan')        # merges tailgan section
    opt = load_config()                       # no model-specific merge
"""

import argparse
import os
import copy
from pathlib import Path

import yaml


# Resolve the project root (one level up from utils/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _PROJECT_ROOT / "config.yaml"


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _flatten(cfg: dict, model: str | None) -> dict:
    """Return a flat dict: shared keys + model-specific keys (overriding shared)."""
    flat = {}
    model_sections = {"diffusion", "tailgan", "wgan", "gom"}
    for k, v in cfg.items():
        if k in model_sections:
            continue
        flat[k] = v
    if model and model in cfg and isinstance(cfg[model], dict):
        flat.update(cfg[model])
    return flat


def load_config(
    model: str | None = None,
    parser: argparse.ArgumentParser | None = None,
    args: list[str] | None = None,
) -> argparse.Namespace:
    """
    Build a namespace by layering:  config.yaml defaults → model section → CLI overrides.

    Parameters
    ----------
    model : str or None
        Model-specific section to merge (e.g. 'diffusion', 'tailgan', 'wgan', 'gom').
    parser : argparse.ArgumentParser or None
        If provided, its defined arguments are used for CLI parsing.
        Any argument whose default is still the parser default will be
        overridden by config.yaml.  If a user supplies it on the CLI it wins.
    args : list[str] or None
        Passed to parser.parse_args(args).  None means sys.argv.

    Returns
    -------
    argparse.Namespace
    """
    # 1. Parse CLI first (to detect --config and user-supplied values)
    if parser is None:
        parser = argparse.ArgumentParser()
    # Inject --config flag if not already present
    if not any(a.option_strings and "--config" in a.option_strings for a in parser._actions):
        parser.add_argument(
            "--config",
            type=str,
            default=str(_DEFAULT_CONFIG),
            help="Path to YAML config file",
        )

    cli_ns, _unknown = parser.parse_known_args(args)

    # 2. Load YAML
    yaml_cfg = _load_yaml(cli_ns.config)
    defaults = _flatten(yaml_cfg, model)

    # 3. Determine which CLI args the user explicitly provided
    #    (i.e. not just the parser default).
    #    We re-parse with all defaults set to None to detect this.
    sentinel_parser = copy.deepcopy(parser)
    for action in sentinel_parser._actions:
        if action.option_strings:
            action.default = None
    sentinel_ns, _ = sentinel_parser.parse_known_args(args)
    user_set = {k for k, v in vars(sentinel_ns).items() if v is not None}

    # 4. Merge:  start with YAML defaults, then layer CLI overrides
    merged = dict(defaults)  # start with all YAML keys
    for key in vars(cli_ns):
        if key in user_set:
            merged[key] = getattr(cli_ns, key)
        elif key in defaults:
            merged[key] = defaults[key]
        else:
            merged[key] = getattr(cli_ns, key)

    return argparse.Namespace(**merged)
