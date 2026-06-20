from pathlib import Path

import mujoco
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def build_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    from sessions.dex_edge_pick_place_v1.manifest.build import build_scene as build
    return build(PACKAGE_ROOT)


def test_shadow_hand_loads() -> None:
    model, _ = build_scene()
    assert model.nu >= 4
    assert any(b"hand" in name for name in model.names.split(b"\x00"))