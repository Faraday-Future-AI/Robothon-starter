from __future__ import annotations

from pathlib import Path
from typing import Tuple

import mujoco
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def build_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model_path = PACKAGE_ROOT / "scenes" / "shadow_hand_assembly.xml"
    data_path = PACKAGE_ROOT / "scenes" / "shadow_hand_assembly.xml"
    if model_path.exists():
        model = mujoco.MjModel.from_xml_path(str(model_path))
    elif data_path.exists():
        xml_text = data_path.read_text(encoding="utf-8")
        model = mujoco.MjModel.from_xml_string(xml_text)
    else:
        raise FileNotFoundError("scene xml not found")
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    return model, data


def test_smoke() -> None:
    model, _ = build_scene()
    assert model.nu >= 1
    assert model.nbody >= 1
