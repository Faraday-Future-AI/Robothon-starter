"""Aegis New-Year Dance — a quadruped robot rears up onto its hind legs and
performs a Chinese New-Year *bai-nian* (拜年) greeting: it cups its front paws
together and bows rhythmically while the hind legs bounce and sway.

The motion is authored kinematically (each frame sets joint angles directly and
calls ``mj_forward``), which keeps the choreography deterministic and exactly
reproducible. A per-frame ground clamp keeps the supporting hind feet on the
floor regardless of the pose.

Run:
    python submissions/aegis_newyear_dance/run_dance.py

Outputs (written next to this script, under ``output/``):
    aegis_newyear_dance.mp4      the showcase video
    aegis_newyear_trajectory.json  per-frame base pose + joint trace
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

try:
    import imageio.v3 as iio
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE_URDF = ROOT / "assets" / "Aegis" / "urdf" / "Aegis.urdf"
MUJOCO_URDF = ROOT / "assets" / "Aegis" / "urdf" / "Aegis_mujoco.urdf"

FRONT_LEGS = ("FL", "FR")
REAR_LEGS = ("RR", "RL")
LEFT_LEGS = ("FL", "RL")          # +Y side
RIGHT_LEGS = ("FR", "RR")         # -Y side


# --------------------------------------------------------------------------- #
# Small math helpers
# --------------------------------------------------------------------------- #
def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def ramp(start: float, end: float, t: float) -> float:
    """A 0->1 smoothstep over the window [start, end]."""
    return smoothstep(start, end, t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def quat_pitch(theta: float) -> list[float]:
    """Quaternion for rotation of ``theta`` about +Y (pitch). Negative theta
    rears the front of the robot up."""
    return [math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quat_pitch_yaw(pitch: float, yaw: float) -> list[float]:
    """Pitch about +Y then a small yaw about +Z (body sway)."""
    qz = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
    return quat_mul(qz, quat_pitch(pitch))


# --------------------------------------------------------------------------- #
# Model / scene construction
# --------------------------------------------------------------------------- #
def ensure_mujoco_urdf(source_urdf: Path, output_urdf: Path) -> Path:
    """Rewrite the SolidWorks URDF so MuJoCo can find the meshes (mirrors the
    helper shipped with the starter examples)."""
    if output_urdf.exists():
        return output_urdf
    text = source_urdf.read_text(encoding="utf-8")
    text = re.sub(r'filename="\.\./meshes/([^"]+)"', r'filename="\1"', text)
    if "<mujoco>" not in text:
        text = text.replace(
            '<robot\n  name="Aegis">',
            '<robot\n  name="Aegis">\n  <mujoco>\n'
            '    <compiler meshdir="../meshes" discardvisual="false"/>\n'
            "  </mujoco>\n",
        )
    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    output_urdf.write_text(text, encoding="utf-8")
    return output_urdf


def add_lantern(world, name: str, x: float, y: float, z: float) -> None:
    """A simple red lantern: a red sphere with gold caps and a tassel."""
    world.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                   pos=[x, y, z], size=[0.085, 0.085, 0.10],
                   rgba=[0.85, 0.05, 0.05, 1.0])
    world.add_geom(name=f"{name}_cap_top", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[x, y, z + 0.10], size=[0.045, 0.012, 0],
                   rgba=[1.0, 0.84, 0.0, 1.0])
    world.add_geom(name=f"{name}_cap_bot", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[x, y, z - 0.10], size=[0.045, 0.012, 0],
                   rgba=[1.0, 0.84, 0.0, 1.0])
    world.add_geom(name=f"{name}_tassel", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                   pos=[x, y, z - 0.16], size=[0.012, 0.045, 0],
                   rgba=[1.0, 0.78, 0.0, 1.0])


def build_model(urdf_path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]

    base = spec.body("BASE_LINK")
    if base is None:
        raise ValueError("Missing BASE_LINK body in Aegis URDF")
    base.add_freejoint(name="floating_base_joint")

    world = spec.worldbody
    # Dark stage floor
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=[0, 0, 0.05], rgba=[0.05, 0.05, 0.07, 1])
    # Festive red round carpet (a wide, thin cylinder)
    world.add_geom(name="carpet", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[0.0, 0.0, 0.004], size=[0.75, 0.004, 0],
                   rgba=[0.70, 0.06, 0.06, 1.0])
    world.add_geom(name="carpet_ring", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[0.0, 0.0, 0.0055], size=[0.55, 0.004, 0],
                   rgba=[0.95, 0.80, 0.25, 1.0])
    world.add_geom(name="carpet_center", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                   pos=[0.0, 0.0, 0.007], size=[0.50, 0.004, 0],
                   rgba=[0.74, 0.07, 0.07, 1.0])
    # Hanging lanterns flanking the stage
    add_lantern(world, "lantern_l", -0.15, 0.62, 0.62)
    add_lantern(world, "lantern_r", -0.15, -0.62, 0.62)

    world.add_light(pos=[0.4, -1.1, 2.3], dir=[-0.1, 0.4, -1],
                    diffuse=[1.0, 0.96, 0.9])
    world.add_light(pos=[-1.0, 0.9, 1.6], dir=[0.4, -0.3, -1],
                    diffuse=[0.55, 0.5, 0.5])
    return spec.compile()


def style_model_for_video(model: mujoco.MjModel) -> None:
    """Recolour the robot with a festive red/gold scheme and hide the duplicate
    collision meshes so the silhouette stays clean."""
    body_shell = np.array([0.93, 0.18, 0.16, 1.0], dtype=np.float32)   # red body
    hip_shell = np.array([1.00, 0.82, 0.20, 1.0], dtype=np.float32)    # gold hips
    leg_shell = np.array([0.16, 0.17, 0.20, 1.0], dtype=np.float32)    # dark legs
    foot_shell = np.array([0.95, 0.80, 0.22, 1.0], dtype=np.float32)   # gold feet
    keep = {"floor", "carpet", "carpet_ring", "carpet_center"}

    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name in keep or name.startswith("lantern_"):
            continue
        if model.geom_group[geom_id] == 0:        # collision duplicate -> hide
            model.geom_rgba[geom_id] = [0.0, 0.0, 0.0, 0.0]
            continue
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])) or ""
        if body_name == "BASE_LINK":
            model.geom_rgba[geom_id] = body_shell
        elif "ABAD" in body_name or "HIP" in body_name:
            model.geom_rgba[geom_id] = hip_shell
        elif "FOOT" in body_name:
            model.geom_rgba[geom_id] = foot_shell
        else:
            model.geom_rgba[geom_id] = leg_shell


# --------------------------------------------------------------------------- #
# Joint utilities
# --------------------------------------------------------------------------- #
def set_joint(model, data, joint_name: str, value: float) -> None:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        return
    if model.jnt_limited[jid]:
        low, high = model.jnt_range[jid]
        value = float(np.clip(value, low, high))
    data.qpos[int(model.jnt_qposadr[jid])] = value


def lowest_visual_z(model, data) -> float:
    return min(data.geom_xpos[g][2] for g in range(model.ngeom)
               if model.geom_group[g] != 0)


def clamp_to_ground(model, data, clearance: float = 0.012) -> None:
    """Shift the free base in Z so the lowest visual point rests on the floor."""
    mujoco.mj_forward(model, data)
    z = lowest_visual_z(model, data)
    data.qpos[2] += (clearance - z)
    mujoco.mj_forward(model, data)


# --------------------------------------------------------------------------- #
# Choreography
# --------------------------------------------------------------------------- #
# Timeline (seconds)
T_STAND = 2.5     # rise from quadruped stance onto hind legs
T_BOW_1 = 9.0     # bai-nian bowing while hind legs bounce
T_DANCE = 11.5    # bigger hind-leg dance + paw waving
T_END = 13.0      # settle back down

# Reference angles
REST_HIP, REST_KNEE = 0.58, -1.08          # neutral quadruped leg
STAND_PITCH = -1.12                         # rear-up body pitch (rad about +Y)


def apply_pose(model, data, t: float, duration: float) -> dict:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0

    rise = ramp(0.0, T_STAND, t)                       # 0..1 standing up
    settle = smoothstep(0.0, 0.6, t)

    # ----- base pose -----------------------------------------------------
    pitch = STAND_PITCH * rise
    # gentle left-right body sway once standing
    sway_amp = 0.16 * rise
    yaw = sway_amp * math.sin(2.0 * math.pi * 0.55 * t)
    base_x = -0.02 * rise
    base_z = lerp(0.33, 0.50, rise)
    # vertical bob: hind-leg "bounce" — stronger in the dance segment
    bounce_freq = 1.7
    bounce_amp = 0.018 * rise + 0.020 * ramp(T_BOW_1, T_DANCE, t)
    base_z += bounce_amp * math.sin(2.0 * math.pi * bounce_freq * t)

    data.qpos[0] = base_x
    data.qpos[2] = base_z
    data.qpos[3:7] = quat_pitch_yaw(pitch, yaw)

    # ----- hind legs: supporting + bouncing dance ------------------------
    bounce = math.sin(2.0 * math.pi * bounce_freq * t)
    dance_gain = ramp(T_BOW_1, T_DANCE, t)
    for leg in REAR_LEGS:
        side = 1.0 if leg in LEFT_LEGS else -1.0
        hip = lerp(REST_HIP, 1.45, rise) + (0.10 + 0.18 * dance_gain) * bounce
        knee = lerp(REST_KNEE, -1.65, rise) - (0.10 + 0.16 * dance_gain) * bounce
        abad = settle * side * (0.10 + 0.10 * dance_gain) * math.sin(
            2.0 * math.pi * 0.55 * t)
        set_joint(model, data, f"{leg}_ABAD_JOINT", abad)
        set_joint(model, data, f"{leg}_HIP_JOINT", hip)
        set_joint(model, data, f"{leg}_KNEE_JOINT", knee)

    # ----- front legs: bai-nian (cupped-paw bow) + wave ------------------
    # During the bow segment both front paws come together at the centerline
    # and bob up/down in unison (抱拳作揖). During the dance segment they wave.
    bow_phase = ramp(T_STAND, T_STAND + 1.0, t)
    bow_osc = 0.5 - 0.5 * math.cos(2.0 * math.pi * 0.9 * (t - T_STAND))  # 0..1
    bow_active = bow_phase * (1.0 - dance_gain)
    wave = math.sin(2.0 * math.pi * 1.6 * t)

    for leg in FRONT_LEGS:
        side = 1.0 if leg in LEFT_LEGS else -1.0
        # lift paws up toward the chest as it stands
        hip = lerp(REST_HIP, -0.55, rise)
        knee = lerp(REST_KNEE, -2.25, rise)
        # bow motion: dip the paws down-and-up together
        hip += bow_active * (0.45 * bow_osc)
        knee += bow_active * (-0.25 * bow_osc)
        # bring both paws toward the centerline (cup the fists together)
        abad = -side * (0.30 * bow_phase)
        # waving during the dance finale
        hip += dance_gain * (0.40 * wave)
        abad += dance_gain * side * 0.18 * wave
        set_joint(model, data, f"{leg}_ABAD_JOINT", abad)
        set_joint(model, data, f"{leg}_HIP_JOINT", hip)
        set_joint(model, data, f"{leg}_KNEE_JOINT", knee)

    # settle back down to a quadruped bow at the very end
    drop = ramp(T_DANCE, T_END, t)
    if drop > 0.0:
        for leg in FRONT_LEGS + REAR_LEGS:
            jid_h = f"{leg}_HIP_JOINT"
            jid_k = f"{leg}_KNEE_JOINT"
            cur_h = data.qpos[int(model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jid_h)])]
            cur_k = data.qpos[int(model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jid_k)])]
            set_joint(model, data, jid_h, lerp(cur_h, REST_HIP, drop))
            set_joint(model, data, jid_k, lerp(cur_k, REST_KNEE, drop))
        data.qpos[3:7] = quat_pitch_yaw(STAND_PITCH * rise * (1.0 - drop), yaw)
        data.qpos[2] = lerp(base_z, 0.33, drop)

    clamp_to_ground(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "BASE_LINK")
    return {
        "time_s": round(t, 3),
        "base_pos": data.xpos[base_id].round(4).tolist(),
        "base_pitch_deg": round(math.degrees(pitch), 1),
    }


# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
def update_camera(cam, t: float) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.34]
    cam.distance = 2.05 - 0.12 * smoothstep(0.0, T_STAND, t)
    # slow orbit so the standing pose is read from multiple angles
    cam.azimuth = 90.0 + 32.0 * math.sin(2.0 * math.pi * 0.05 * t)
    cam.elevation = -14.0


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(duration: float, fps: int, width: int, height: int,
        video_path: Path, trajectory_path: Path) -> dict:
    urdf = ensure_mujoco_urdf(SOURCE_URDF, MUJOCO_URDF)
    model = build_model(urdf)
    style_model_for_video(model)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, width=width, height=height)
    cam = mujoco.MjvCamera()

    video_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[np.ndarray] = []
    trace: list[dict] = []
    total = int(duration * fps)

    for i in range(total):
        t = i / fps
        sample = apply_pose(model, data, t, duration)
        update_camera(cam, t)
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render().copy())
        if i % max(1, fps // 10) == 0:
            trace.append(sample)

    summary = {
        "project": "Aegis New-Year Dance",
        "task": "A quadruped rears onto its hind legs and performs a Chinese "
                "New-Year bai-nian greeting: cupped-paw bows while the hind "
                "legs bounce and sway, then a paw-waving finale.",
        "model": str(MUJOCO_URDF.relative_to(ROOT)),
        "duration_s": duration,
        "fps": fps,
        "frames": total,
        "video": str(video_path.relative_to(HERE)),
        "trajectory_samples": trace,
    }

    try:
        iio.imwrite(video_path, np.asarray(frames), fps=fps, codec="libx264")
    except Exception as exc:  # pragma: no cover
        fallback = video_path.with_suffix(".gif")
        iio.imwrite(fallback, np.asarray(frames), fps=fps)
        summary["video"] = str(fallback.relative_to(HERE))
        summary["video_fallback_reason"] = str(exc)

    trajectory_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aegis New-Year hind-leg dance demo.")
    p.add_argument("--duration", type=float, default=T_END)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--output", type=Path,
                   default=HERE / "output" / "aegis_newyear_dance.mp4")
    p.add_argument("--trajectory", type=Path,
                   default=HERE / "output" / "aegis_newyear_trajectory.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = run(args.duration, args.fps, args.width, args.height,
                  args.output, args.trajectory)
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "trajectory_samples"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
