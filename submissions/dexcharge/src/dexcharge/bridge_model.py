from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import math
from typing import Any

import mujoco

from . import bridge_names
from .config import PROJECT_ROOT
from .hand_sensors import id_for


MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_phase2b_bridge.xml"
PHASE1_MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_phase1.xml"
PHASE2A_MODEL_PATH = PROJECT_ROOT / "models" / "dexcharge_phase2a_hand.xml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _perturbation_value(perturbation: Any, key: str, default: float = 0.0) -> float:
    if perturbation is None:
        return default
    if isinstance(perturbation, dict):
        return float(perturbation.get(key, default))
    return float(getattr(perturbation, key, default))


def load_bridge_model(perturbation: Any | None = None) -> mujoco.MjModel:
    if perturbation is None:
        return mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    socket_y = _perturbation_value(perturbation, "socket_y_m")
    socket_z = _perturbation_value(perturbation, "socket_z_m")
    roll = math.radians(_perturbation_value(perturbation, "socket_roll_deg"))
    pitch = math.radians(_perturbation_value(perturbation, "socket_pitch_deg"))
    yaw = math.radians(_perturbation_value(perturbation, "socket_yaw_deg"))
    if max(abs(socket_y), abs(socket_z), abs(roll), abs(pitch), abs(yaw)) < 1e-14:
        return mujoco.MjModel.from_xml_path(str(MODEL_PATH))

    tree = ET.parse(MODEL_PATH)
    root = tree.getroot()
    socket = root.find(".//body[@name='socket_root']")
    if socket is None:
        raise ValueError("socket_root body not found in Phase 2B bridge MJCF")
    pos = [float(value) for value in socket.attrib.get("pos", "0 0 0").split()]
    while len(pos) < 3:
        pos.append(0.0)
    pos[1] += socket_y
    pos[2] += socket_z
    euler = [float(value) for value in socket.attrib.get("euler", "0 0 0").split()]
    while len(euler) < 3:
        euler.append(0.0)
    euler[0] += roll
    euler[1] += pitch
    euler[2] += yaw
    socket.set("pos", " ".join(f"{value:.12g}" for value in pos))
    socket.set("euler", " ".join(f"{value:.12g}" for value in euler))
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml)


def model_counts(model: mujoco.MjModel | None = None) -> dict[str, int]:
    model = model or load_bridge_model()
    return {
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "ngeom": int(model.ngeom),
        "nu": int(model.nu),
        "nsensor": int(model.nsensor),
        "neq": int(model.neq),
    }


def _name_exists(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> bool:
    return mujoco.mj_name2id(model, obj_type, name) >= 0


def validate_bridge_objects(model: mujoco.MjModel | None = None) -> list[str]:
    model = model or load_bridge_model()
    missing: list[str] = []
    for geom in bridge_names.REQUIRED_SOCKET_GEOMS + bridge_names.REQUIRED_CONNECTOR_GEOMS:
        if not _name_exists(model, mujoco.mjtObj.mjOBJ_GEOM, geom):
            missing.append(f"geom:{geom}")
    for site in bridge_names.REQUIRED_BRIDGE_SITES:
        if not _name_exists(model, mujoco.mjtObj.mjOBJ_SITE, site):
            missing.append(f"site:{site}")
    for sensor in bridge_names.NOSE_TOUCH_SENSORS:
        if not _name_exists(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor):
            missing.append(f"sensor:{sensor}")
    try:
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE):
            missing.append("joint:connector_free_not_free")
    except KeyError:
        missing.append("joint:connector_free")
    return missing


def geom_names(model: mujoco.MjModel | None = None) -> list[str]:
    model = model or load_bridge_model()
    names: list[str] = []
    for geom_id in range(int(model.ngeom)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        names.append(name or f"geom_{geom_id}")
    return names


def connector_hand_equality_count(model: mujoco.MjModel | None = None) -> int:
    model = model or load_bridge_model()
    if int(model.neq) == 0:
        return 0
    # The bridge model is expected to have no equality constraints. If future
    # constraints are added, force a conservative review by counting all of them.
    return int(model.neq)


def _elements_by_name(path: Path, tag: str) -> dict[str, dict[str, str]]:
    root = ET.parse(path).getroot()
    out: dict[str, dict[str, str]] = {}
    for element in root.iter(tag):
        name = element.attrib.get("name")
        if name:
            out[name] = dict(element.attrib)
    return out


def _geom_signature(attrs: dict[str, str], *, include_collision: bool = True) -> dict[str, str]:
    keys = ("type", "pos", "size", "fromto", "euler", "contype", "conaffinity")
    if not include_collision:
        keys = ("type", "pos", "size", "fromto", "euler")
    return {
        key: attrs[key]
        for key in keys
        if key in attrs
    }


def _floats(value: str | None) -> list[float] | None:
    if value is None:
        return None
    return [float(item) for item in value.split()]


def _same_connector_under_x_offset(reference: dict[str, str], bridge: dict[str, str], offset_x: float) -> bool:
    if reference.get("type") != bridge.get("type") or reference.get("size") != bridge.get("size"):
        return False
    if reference.get("euler") != bridge.get("euler"):
        return False
    ref_pos = _floats(reference.get("pos"))
    bridge_pos = _floats(bridge.get("pos"))
    if ref_pos is not None or bridge_pos is not None:
        if ref_pos is None or bridge_pos is None or len(ref_pos) != len(bridge_pos):
            return False
        expected = [ref_pos[0] + offset_x, *ref_pos[1:]]
        return all(abs(a - b) < 1e-9 for a, b in zip(expected, bridge_pos))
    ref_fromto = _floats(reference.get("fromto"))
    bridge_fromto = _floats(bridge.get("fromto"))
    if ref_fromto is not None or bridge_fromto is not None:
        if ref_fromto is None or bridge_fromto is None or len(ref_fromto) != len(bridge_fromto):
            return False
        expected = list(ref_fromto)
        expected[0] += offset_x
        expected[3] += offset_x
        return all(abs(a - b) < 1e-9 for a, b in zip(expected, bridge_fromto))
    return True


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_parity_report() -> dict[str, Any]:
    model = load_bridge_model()
    phase1_geoms = _elements_by_name(PHASE1_MODEL_PATH, "geom")
    bridge_geoms = _elements_by_name(MODEL_PATH, "geom")
    phase2a_geoms = _elements_by_name(PHASE2A_MODEL_PATH, "geom")
    socket_rows: dict[str, Any] = {}
    socket_matches = True
    for name in bridge_names.REQUIRED_SOCKET_GEOMS:
        p1 = phase1_geoms.get(name)
        p2 = bridge_geoms.get(name)
        match = p1 is not None and p2 is not None and _geom_signature(p1) == _geom_signature(p2)
        socket_rows[name] = {
            "phase1": _geom_signature(p1 or {}),
            "bridge": _geom_signature(p2 or {}),
            "match": match,
        }
        socket_matches = socket_matches and match
    connector_rows: dict[str, Any] = {}
    connector_matches = True
    connector_frame_offset_x_m = 0.003
    for name in bridge_names.REQUIRED_CONNECTOR_GEOMS:
        p1 = phase1_geoms.get(name)
        p2 = bridge_geoms.get(name)
        if name == "connector_handle":
            p1 = phase2a_geoms.get(name)
            match = p1 is not None and p2 is not None and _geom_signature(p1, include_collision=False) == _geom_signature(p2, include_collision=False)
        else:
            match = p1 is not None and p2 is not None and _same_connector_under_x_offset(p1, p2, connector_frame_offset_x_m)
        connector_rows[name] = {
            "reference": _geom_signature(p1 or {}, include_collision=False),
            "bridge": _geom_signature(p2 or {}, include_collision=False),
            "match": match,
        }
        connector_matches = connector_matches and match
    sensor_count = sum(1 for name in bridge_names.NOSE_TOUCH_SENSORS if _name_exists(model, mujoco.mjtObj.mjOBJ_SENSOR, name))
    report = {
        "phase": "phase2b_model_parity",
        "model_path": "models/dexcharge_phase2b_bridge.xml",
        "phase1_model_path": "models/dexcharge_phase1.xml",
        "phase2a_model_path": "models/dexcharge_phase2a_hand.xml",
        "model_counts": model_counts(model),
        "missing_required_objects": validate_bridge_objects(model),
        "complete_phase1e_socket_parity": "PASS" if socket_matches else "FAIL",
        "connector_geometry_parity": "PASS" if connector_matches else "FAIL",
        "anti_rotation_rib_present": _name_exists(model, mujoco.mjtObj.mjOBJ_GEOM, "socket_anti_rotation_rib"),
        "seating_stops_present": all(
            _name_exists(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("socket_seating_stop_top", "socket_seating_stop_bottom")
        ),
        "connector_free_joint": "PASS" if "joint:connector_free" not in validate_bridge_objects(model) else "FAIL",
        "connector_hand_equality_count": connector_hand_equality_count(model),
        "nose_touch_sensor_count": sensor_count,
        "socket_geom_rows": socket_rows,
        "connector_geom_rows": connector_rows,
        "connector_rigid_frame_offset_m": [connector_frame_offset_x_m, 0.0, 0.0],
        "bridge_model_sha256": _sha256_path(MODEL_PATH),
        "phase2a_model_sha256": _sha256_path(PHASE2A_MODEL_PATH),
        "passed": (
            not validate_bridge_objects(model)
            and socket_matches
            and connector_matches
            and connector_hand_equality_count(model) == 0
            and sensor_count == 4
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "phase2b_model_parity.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main() -> int:
    report = build_parity_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
