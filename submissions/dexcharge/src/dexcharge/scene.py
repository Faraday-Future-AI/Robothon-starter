from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from .config import PROJECT_ROOT, PerturbationEnvelope
from . import names


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_phase1.xml"
SOCKET_ROOT_PATTERN = re.compile(
    r'<body name="socket_root" pos="0\.085 0 0\.100" euler="0 0 0">'
)
CONNECTOR_BODY_PATTERN = re.compile(r'<body name="connector" pos="0\.010 0 0">')
@dataclass(frozen=True)
class Perturbation:
    seed: int
    socket_y_m: float
    socket_z_m: float
    socket_yaw_rad: float
    socket_pitch_rad: float

    @property
    def socket_yaw_deg(self) -> float:
        return math.degrees(self.socket_yaw_rad)

    @property
    def socket_pitch_deg(self) -> float:
        return math.degrees(self.socket_pitch_rad)

    def to_record(self) -> dict[str, float | int]:
        record = asdict(self)
        record["socket_yaw_deg"] = self.socket_yaw_deg
        record["socket_pitch_deg"] = self.socket_pitch_deg
        return record


@dataclass(frozen=True)
class SceneVariant:
    """Diagnostic-only compile-time scene changes; never passed to controllers."""

    wrong_key: bool = False

    @property
    def name(self) -> str:
        return "wrong_key" if self.wrong_key else "normal"


NORMAL_SCENE = SceneVariant()
WRONG_KEY_SCENE = SceneVariant(wrong_key=True)


def perturbation_from_seed(seed: int, envelope: PerturbationEnvelope) -> Perturbation:
    rng = np.random.default_rng(seed)
    y = float(rng.uniform(*envelope.socket_y_m))
    z = float(rng.uniform(*envelope.socket_z_m))
    yaw = math.radians(float(rng.uniform(*envelope.socket_yaw_deg)))
    pitch = math.radians(float(rng.uniform(*envelope.socket_pitch_deg)))
    return Perturbation(seed=seed, socket_y_m=y, socket_z_m=z, socket_yaw_rad=yaw, socket_pitch_rad=pitch)


def nominal_xml() -> str:
    return MODEL_PATH.read_text(encoding="utf-8")


def _apply_scene_variant(xml: str, variant: SceneVariant | None) -> str:
    scene_variant = variant or NORMAL_SCENE
    if not scene_variant.wrong_key:
        return xml
    replacement = '<body name="connector" pos="0.010 0 0" euler="3.141592654 0 0">'
    xml, count = CONNECTOR_BODY_PATTERN.subn(replacement, xml, count=1)
    if count != 1:
        raise ValueError("connector diagnostic wrong-key replacement failed; model template changed")
    return xml


def xml_for_perturbation(perturbation: Perturbation | None, variant: SceneVariant | None = None) -> str:
    xml = nominal_xml()
    if perturbation is None:
        return _apply_scene_variant(xml, variant)
    replacement = (
        f'<body name="socket_root" pos="0.085 {perturbation.socket_y_m:.9f} '
        f'{0.100 + perturbation.socket_z_m:.9f}" '
        f'euler="0 {perturbation.socket_pitch_rad:.9f} {perturbation.socket_yaw_rad:.9f}">'
    )
    xml, count = SOCKET_ROOT_PATTERN.subn(replacement, xml, count=1)
    if count != 1:
        raise ValueError("socket_root replacement failed; model template changed")
    return _apply_scene_variant(xml, variant)


def load_model(perturbation: Perturbation | None = None, variant: SceneVariant | None = None) -> mujoco.MjModel:
    xml = xml_for_perturbation(perturbation, variant)
    return mujoco.MjModel.from_xml_string(xml)


def new_data(model: mujoco.MjModel) -> mujoco.MjData:
    return mujoco.MjData(model)


def id_for(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise KeyError(f"missing MuJoCo object {obj_type.name}: {name}")
    return int(obj_id)


def validate_required_objects(model: mujoco.MjModel) -> list[str]:
    missing: list[str] = []
    for body in names.REQUIRED_BODIES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) < 0:
            missing.append(f"body:{body}")
    for joint in names.STAGE_JOINTS + names.COMPLIANCE_JOINTS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) < 0:
            missing.append(f"joint:{joint}")
    for actuator in names.ACTUATORS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator) < 0:
            missing.append(f"actuator:{actuator}")
    for site in names.REQUIRED_SITES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site) < 0:
            missing.append(f"site:{site}")
    for camera in names.REQUIRED_CAMERAS:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            missing.append(f"camera:{camera}")
    for sensor in names.SENSOR_NAMES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor) < 0:
            missing.append(f"sensor:{sensor}")
    return missing


def model_counts(model: mujoco.MjModel) -> dict[str, int]:
    return {
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
    }


def write_variant(path: str | Path, perturbation: Perturbation, variant: SceneVariant | None = None) -> None:
    Path(path).write_text(xml_for_perturbation(perturbation, variant), encoding="utf-8")
