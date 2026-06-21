#!/usr/bin/env python3
"""Verify the submitted MuJoCo scene and generated evidence files."""
import json
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main():
    model_path = ROOT / "scene_leap_full.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    evidence = {
        "loaded": True,
        "scene": model_path.name,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "demo_exists": (OUT / "demo.mp4").exists(),
        "metrics_exists": (OUT / "metrics.json").exists(),
        "poster_exists": (OUT / "poster.png").exists(),
    }
    (OUT / "mujoco_check.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
