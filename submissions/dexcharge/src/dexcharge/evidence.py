from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT


OUTPUTS = PROJECT_ROOT / "outputs"
MEDIA = PROJECT_ROOT / "media"


def ensure_artifact_dirs() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)


def artifact(path: str) -> Path:
    ensure_artifact_dirs()
    if path.startswith("media/"):
        return PROJECT_ROOT / path
    if path.startswith("outputs/"):
        return PROJECT_ROOT / path
    raise ValueError(f"artifact path must start with media/ or outputs/: {path}")
