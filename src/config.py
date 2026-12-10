"""Load pipeline configuration from params.yaml.

All modules read parameters from here; nothing is hardcoded in stage scripts.
"""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params(path: Path | None = None) -> dict:
    with open(path or PARAMS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Resolve a repo-relative path robustly, from any working directory."""
    return (PROJECT_ROOT / relative).resolve()
