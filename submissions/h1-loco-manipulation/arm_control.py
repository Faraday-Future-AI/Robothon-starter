"""
Arm manipulation controller: analytical IK for H1's 4-DOF arm chain.
Handles reach, grasp detection, carry, and place phases.
"""
import numpy as np
from loco_control import ACTUATOR


# Arm link lengths (metres, matching h1_model.xml geometry)
L_UPPER = 0.28   # shoulder to elbow (shoulder_yaw offset)
L_LOWER = 0.26   # elbow to hand

# Shoulder mount offsets from torso (approx)
LEFT_SHOULDER_OFFSET  = np.array([0.0,  0.25, 0.37])
RIGHT_SHOULDER_OFFSET = np.array([0.0, -0.25, 0.37])

# Grasp distance threshold (hand site to bottle centre)
GRASP_DIST = 0.06   # metres
PLACE_DIST = 0.08   # metres


def arm_ik_right(target_pos: np.ndarray, shoulder_world: np.ndarray) -> dict:
    """
    Analytical IK for the right arm (4-DOF simplified, planar+shoulder yaw).
    Returns dict of joint name → target angle.
    Returns None if unreachable.
    """
    rel = target_pos - shoulder_world
    dist = np.linalg.norm(rel)
    dist = np.clip(dist, 0.01, L_UPPER + L_LOWER - 0.01)

    # Shoulder pitch: elevation angle in sagittal plane
    sp = np.arctan2(-rel[2], np.sqrt(rel[0]**2 + rel[1]**2))

    # Shoulder yaw: azimuth in transverse plane (right side: negative Y)
    sy = np.arctan2(-rel[0], -rel[1])

    # Elbow angle via law of cosines
    cos_e = (dist**2 - L_UPPER**2 - L_LOWER**2) / (2 * L_UPPER * L_LOWER)
    cos_e = np.clip(cos_e, -1.0, 1.0)
    elbow = -np.arccos(cos_e)   # negative = bend

    # Shoulder roll: keep arm roughly in reach plane
    sr = 0.2

    return {
        "right_shoulder_pitch": float(np.clip(sp, -3.14, 3.14)),
        "right_shoulder_roll":  float(np.clip(sr, -3.14, 1.57)),
        "right_shoulder_yaw":   float(np.clip(sy, -1.57, 1.57)),
        "right_elbow":          float(np.clip(elbow, -1.57, 0.0)),
    }


def arm_ik_left(target_pos: np.ndarray, shoulder_world: np.ndarray) -> dict:
    """Same as above for left arm."""
    rel = target_pos - shoulder_world
    dist = np.linalg.norm(rel)
    dist = np.clip(dist, 0.01, L_UPPER + L_LOWER - 0.01)

    sp = np.arctan2(-rel[2], np.sqrt(rel[0]**2 + rel[1]**2))
    sy = np.arctan2(-rel[0],  rel[1])   # positive Y for left side
    cos_e = (dist**2 - L_UPPER**2 - L_LOWER**2) / (2 * L_UPPER * L_LOWER)
    cos_e = np.clip(cos_e, -1.0, 1.0)
    elbow = -np.arccos(cos_e)
    sr = -0.2

    return {
        "left_shoulder_pitch": float(np.clip(sp, -3.14, 3.14)),
        "left_shoulder_roll":  float(np.clip(sr, -1.57, 3.14)),
        "left_shoulder_yaw":   float(np.clip(sy, -1.57, 1.57)),
        "left_elbow":          float(np.clip(elbow, -1.57, 0.0)),
    }


def apply_arm_targets(ctrl: np.ndarray, targets: dict) -> np.ndarray:
    """Write IK solution into ctrl array."""
    for name, val in targets.items():
        if name in ACTUATOR:
            ctrl[ACTUATOR[name]] = val
    return ctrl


def get_hand_pos(data, side: str = "right") -> np.ndarray:
    """Get world position of hand site from MuJoCo data."""
    site_name = f"{side}_hand_site"
    sid = data.site(site_name).id if hasattr(data, "site") else None
    if sid is None:
        return data.qpos[:3].copy()
    return data.site_xpos[sid].copy()


def get_bottle_pos(data) -> np.ndarray:
    """Get bottle centre world position."""
    try:
        sid = data.site("bottle_center").id
        return data.site_xpos[sid].copy()
    except Exception:
        # Fallback: freejoint position (bottle is second freejoint body)
        return data.qpos[7:10].copy()


def get_shoulder_world(data, side: str = "right") -> np.ndarray:
    """Approximate shoulder position in world frame from pelvis pose + offset."""
    pelvis_pos = data.qpos[:3].copy()
    offset = RIGHT_SHOULDER_OFFSET if side == "right" else LEFT_SHOULDER_OFFSET
    # Simple: ignore pelvis rotation for reach planning (good enough for demo)
    return pelvis_pos + offset


def is_grasping(data, side: str = "right") -> bool:
    """Check if hand is close enough to bottle to be considered grasping."""
    hand = get_hand_pos(data, side)
    bottle = get_bottle_pos(data)
    return float(np.linalg.norm(hand - bottle)) < GRASP_DIST


def reach_toward(ctrl: np.ndarray, data, target: np.ndarray,
                 side: str = "right") -> np.ndarray:
    """Compute IK and write arm targets into ctrl."""
    shoulder = get_shoulder_world(data, side)
    if side == "right":
        ik = arm_ik_right(target, shoulder)
    else:
        ik = arm_ik_left(target, shoulder)
    return apply_arm_targets(ctrl, ik)


def retract_arm(ctrl: np.ndarray, side: str = "right") -> np.ndarray:
    """Return arm to rest carry pose."""
    if side == "right":
        ctrl[ACTUATOR["right_shoulder_pitch"]] =  0.3
        ctrl[ACTUATOR["right_shoulder_roll"]]  = -0.3
        ctrl[ACTUATOR["right_shoulder_yaw"]]   =  0.0
        ctrl[ACTUATOR["right_elbow"]]          = -0.8
    else:
        ctrl[ACTUATOR["left_shoulder_pitch"]] =  0.3
        ctrl[ACTUATOR["left_shoulder_roll"]]  =  0.3
        ctrl[ACTUATOR["left_shoulder_yaw"]]   =  0.0
        ctrl[ACTUATOR["left_elbow"]]          = -0.8
    return ctrl
