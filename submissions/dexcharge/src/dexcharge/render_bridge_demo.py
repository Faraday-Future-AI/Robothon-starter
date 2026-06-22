from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT


OUTPUT_DIR = PROJECT_ROOT / "outputs"
MEDIA_DIR = PROJECT_ROOT / "media"


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def render_bridge_demo() -> dict[str, Any]:
    nominal = _load_json(OUTPUT_DIR / "phase2b_nominal_metrics.json")
    pilot = _load_json(OUTPUT_DIR / "phase2b_pilot_metrics.json")
    can_render_success = bool(nominal.get("passed") and pilot.get("passed"))
    manifest = {
        "phase": "phase2b_bridge_demo",
        "selected_seed": None,
        "status": "not-run" if not can_render_success else "ready",
        "video_validation": "not-run",
        "reason": None if can_render_success else "nominal and pilot bridge gates have not both passed; no success-claim video generated",
        "required_label": "PHASE 2B-A HAND-HELD INSERTION BRIDGE - LATCH AND FULL PERTURBATION NEXT",
        "nominal_metrics_sha256": _sha256(OUTPUT_DIR / "phase2b_nominal_metrics.json"),
        "pilot_metrics_sha256": _sha256(OUTPUT_DIR / "phase2b_pilot_metrics.json"),
        "video_path": "media/phase2b_bridge_demo.mp4",
        "keyframes_path": "media/phase2b_bridge_keyframes.png",
        "video_sha256": _sha256(MEDIA_DIR / "phase2b_bridge_demo.mp4"),
        "keyframes_sha256": _sha256(MEDIA_DIR / "phase2b_bridge_keyframes.png"),
        "passed": False,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "phase2b_demo_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase2b_demo_records.json").write_text(json.dumps([], indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main() -> int:
    render_bridge_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
