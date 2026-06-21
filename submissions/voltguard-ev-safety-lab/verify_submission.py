#!/usr/bin/env python3
"""Verify scene loadability and generated evidence files."""
import json
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    evidence = {
        "loaded": True,
        "scene": "scene.xml",
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "demo_exists": (OUT / "demo.mp4").exists(),
        "metrics_exists": (OUT / "metrics.json").exists(),
        "poster_exists": (OUT / "poster.png").exists(),
        "dataset_exists": (OUT / "dataset.json").exists(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "mujoco_check.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
