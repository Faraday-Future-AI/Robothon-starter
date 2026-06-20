from pathlib import Path

import mujoco


class AssetResolver:
    def __init__(self, package: Path) -> None:
        self.package = package

    def resolve(self, relative: str) -> str:
        path = (self.package / relative).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return str(path)


def build_scene(package: Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    resolver = AssetResolver(package)
    hand_path = resolver.resolve("robots/shadow_hand/mjcf/shadow_hand.xml")
    scene_mjcf = (package / "scenes/shadow_hand_assembly.xml").read_text()
    # Replace the placeholder @ROBOT_MJCF@ before parsing as either XML or text.
    if "@ROBOT_MJCF@" in scene_mjcf:
        scene_mjcf = scene_mjcf.replace("@ROBOT_MJCF@", hand_path)
    if scene_mjcf.strip().startswith("<mujoco"):
        model = mujoco.MjModel.from_xml_string(scene_mjcf)
    else:
        model = mujoco.MjModel.from_xml_path(scene_mjcf)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data