"""Reads params.yaml. All paths and settings come from there."""
import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    return ROOT / rel


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
