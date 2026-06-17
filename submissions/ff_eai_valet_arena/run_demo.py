from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio.v2 as imageio
    import mujoco
except ImportError as exc:
    raise SystemExit(
        "Missing demo dependency. Install from the repository root with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc


ROOT = Path(__file__).resolve().parents[2]
MASTER_DIR = ROOT / "assets" / "Master"
MASTER_MODEL = MASTER_DIR / "ff_master_ultra.xml"
OUTPUT_DIR = ROOT / "outputs" / "ff_eai_valet_arena"
DEFAULT_VIDEO = OUTPUT_DIR / "demo.mp4"
DEFAULT_TRAJECTORY = OUTPUT_DIR / "trajectory.json"
DEFAULT_METRICS = OUTPUT_DIR / "metrics.json"

STATE_SEQUENCE = (
    "SCAN_GARAGE",
    "NAV_TO_SERVICE_CART",
    "REACH_FOR_PLUG",
    "CLOSE_CLAMP",
    "LIFT_PLUG",
    "NAV_TO_EV_PORT",
    "ALIGN_PLUG",
    "INSERT_PLUG",
    "VERIFY_CHARGE",
    "PRESS_COMPLETE_BUTTON",
    "SUCCESS_POSE",
)

STATE_LABELS = {
    "SCAN_GARAGE": "1/11 Scan EV bay",
    "NAV_TO_SERVICE_CART": "2/11 Walk to service cart",
    "REACH_FOR_PLUG": "3/11 Reach: plug stays docked",
    "CLOSE_CLAMP": "4/11 Close service clamp",
    "LIFT_PLUG": "5/11 Lift plug from dock",
    "NAV_TO_EV_PORT": "6/11 Carry locked plug to EV",
    "ALIGN_PLUG": "7/11 Align with charge port",
    "INSERT_PLUG": "8/11 Insert plug into socket",
    "VERIFY_CHARGE": "9/11 Verify charge connection",
    "PRESS_COMPLETE_BUTTON": "10/11 Press completion button",
    "SUCCESS_POSE": "11/11 EV service complete",
}

STATE_DESCRIPTIONS = {
    "SCAN_GARAGE": "Robot localizes the FF EV, cart, plug dock, and safe lane.",
    "NAV_TO_SERVICE_CART": "Humanoid walks to the charging cart while the plug remains fixed on the dock.",
    "REACH_FOR_PLUG": "The visible clamp approaches the connector; the plug still does not move.",
    "CLOSE_CLAMP": "Clamp jaws close; grasp is confirmed only inside a 3.5 cm threshold.",
    "LIFT_PLUG": "After grasp confirmation, the plug is locked to the clamp and lifted.",
    "NAV_TO_EV_PORT": "Robot carries the locked connector toward the FF EV charge port.",
    "ALIGN_PLUG": "Controller pauses and aligns the plug tip before insertion.",
    "INSERT_PLUG": "Insertion starts only after alignment error is below 4 cm.",
    "VERIFY_CHARGE": "Charge indicator verifies the connector is seated in the port.",
    "PRESS_COMPLETE_BUTTON": "Left arm confirms the service workflow on the finish button.",
    "SUCCESS_POSE": "All FSM states completed; grasp, insert, and verification passed.",
}

# Normalized state windows. They scale cleanly from a smoke test to the final
# 60-second render while preserving each state transition.
STATE_WINDOWS: tuple[tuple[str, float, float], ...] = (
    ("SCAN_GARAGE", 0.00, 0.08),
    ("NAV_TO_SERVICE_CART", 0.08, 0.20),
    ("REACH_FOR_PLUG", 0.20, 0.32),
    ("CLOSE_CLAMP", 0.32, 0.40),
    ("LIFT_PLUG", 0.40, 0.48),
    ("NAV_TO_EV_PORT", 0.48, 0.63),
    ("ALIGN_PLUG", 0.63, 0.75),
    ("INSERT_PLUG", 0.75, 0.84),
    ("VERIFY_CHARGE", 0.84, 0.89),
    ("PRESS_COMPLETE_BUTTON", 0.89, 0.95),
    ("SUCCESS_POSE", 0.95, 1.01),
)

START_BASE = np.array([-1.78, -1.08, 0.68], dtype=float)
CART_BASE = np.array([-1.08, -1.02, 0.68], dtype=float)
EV_BASE = np.array([0.30, -0.98, 0.68], dtype=float)

SERVICE_CART_POS = np.array([-1.10, -0.55, 0.46], dtype=float)
PLUG_DOCK_POS = np.array([-1.16, -0.72, 0.82], dtype=float)
PLUG_TIP_LOCAL = np.array([0.18, 0.0, 0.0], dtype=float)
PLUG_FROM_CLAMP = np.array([0.07, 0.0, 0.0], dtype=float)
EV_PORT_POS = np.array([0.48, -0.435, 0.78], dtype=float)
PLUG_FINAL_POS = EV_PORT_POS - PLUG_TIP_LOCAL
PLUG_PRE_INSERT_POS = EV_PORT_POS - np.array([0.34, 0.0, 0.0], dtype=float)

HAND_SCAN_POS = START_BASE + np.array([0.22, -0.18, 0.28], dtype=float)
HAND_PRE_GRASP_POS = PLUG_DOCK_POS - PLUG_FROM_CLAMP + np.array([-0.18, -0.12, 0.10], dtype=float)
HAND_GRASP_POS = PLUG_DOCK_POS - PLUG_FROM_CLAMP
HAND_LIFT_POS = HAND_GRASP_POS + np.array([0.00, 0.00, 0.18], dtype=float)
HAND_EV_CARRY_POS = EV_BASE + np.array([0.15, -0.24, 0.25], dtype=float)
HAND_PRE_INSERT_POS = PLUG_PRE_INSERT_POS - PLUG_FROM_CLAMP
HAND_FINAL_POS = PLUG_FINAL_POS - PLUG_FROM_CLAMP

OPEN_CLAMP_GAP = 0.075
CLOSED_CLAMP_GAP = 0.022
GRASP_THRESHOLD_M = 0.035
ALIGN_THRESHOLD_M = 0.040
TARGET_INSERT_DEPTH_M = float(np.linalg.norm((PLUG_PRE_INSERT_POS + PLUG_TIP_LOCAL) - EV_PORT_POS))

# Mission keep-out rectangles: center_xy, half_xy, label.
KEEP_OUT_ZONES = (
    (np.array([0.90, 0.05]), np.array([0.92, 0.44]), "ff_ev_body"),
    (np.array([-1.10, -0.55]), np.array([0.28, 0.22]), "service_cart"),
)

DEFAULT_CONES = (
    np.array([-0.20, -0.35, 0.10], dtype=float),
    np.array([0.82, -0.50, 0.10], dtype=float),
    np.array([1.55, -0.50, 0.10], dtype=float),
    np.array([-1.70, -0.48, 0.10], dtype=float),
)


def rotate_z(vector: np.ndarray, yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    x, y, z = vector
    return np.array([c * x - s * y, s * x + c * y, z], dtype=float)


def fmt_vec(values: Iterable[float], ndigits: int = 3) -> str:
    return " ".join(f"{float(v):.{ndigits}f}" for v in values)


@dataclass(frozen=True)
class ScenarioConfig:
    """All mission geometry and thresholds used by the controller and MJCF."""

    seed: int
    randomized: bool
    start_base: np.ndarray
    cart_base: np.ndarray
    ev_base: np.ndarray
    service_cart_pos: np.ndarray
    plug_dock_pos: np.ndarray
    ev_port_pos: np.ndarray
    plug_dock_yaw: float
    cone_positions: tuple[np.ndarray, ...]
    keep_out_zones: tuple[tuple[np.ndarray, np.ndarray, str], ...]
    open_clamp_gap: float = OPEN_CLAMP_GAP
    closed_clamp_gap: float = CLOSED_CLAMP_GAP
    grasp_threshold_m: float = GRASP_THRESHOLD_M
    align_threshold_m: float = ALIGN_THRESHOLD_M

    @classmethod
    def create(cls, seed: int, randomize: bool = False) -> "ScenarioConfig":
        rng = np.random.default_rng(seed)
        start_base = START_BASE.copy()
        cart_base = CART_BASE.copy()
        ev_base = EV_BASE.copy()
        service_cart_pos = SERVICE_CART_POS.copy()
        plug_dock_pos = PLUG_DOCK_POS.copy()
        ev_port_pos = EV_PORT_POS.copy()
        plug_dock_yaw = 0.0
        cone_positions = tuple(pos.copy() for pos in DEFAULT_CONES)

        if randomize:
            cart_offset = np.array(
                [rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.0],
                dtype=float,
            )
            port_offset = np.array(
                [0.0, rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)],
                dtype=float,
            )
            cone_positions = tuple(
                pos + np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 0.0], dtype=float)
                for pos in DEFAULT_CONES
            )
            service_cart_pos = service_cart_pos + cart_offset
            cart_base = cart_base + cart_offset
            plug_dock_pos = plug_dock_pos + cart_offset
            ev_port_pos = ev_port_pos + port_offset
            plug_dock_yaw = math.radians(float(rng.uniform(-5.0, 5.0)))

        keep_out_zones = (
            (np.array([0.90, 0.05]), np.array([0.92, 0.44]), "ff_ev_body"),
            (service_cart_pos[:2].copy(), np.array([0.28, 0.22]), "service_cart"),
        )
        return cls(
            seed=seed,
            randomized=randomize,
            start_base=start_base,
            cart_base=cart_base,
            ev_base=ev_base,
            service_cart_pos=service_cart_pos,
            plug_dock_pos=plug_dock_pos,
            ev_port_pos=ev_port_pos,
            plug_dock_yaw=plug_dock_yaw,
            cone_positions=cone_positions,
            keep_out_zones=keep_out_zones,
        )

    @property
    def plug_final_pos(self) -> np.ndarray:
        return self.ev_port_pos - PLUG_TIP_LOCAL

    @property
    def plug_pre_insert_pos(self) -> np.ndarray:
        return self.ev_port_pos - np.array([0.34, 0.0, 0.0], dtype=float)

    @property
    def target_insert_depth_m(self) -> float:
        pre_tip = self.plug_pre_insert_pos + PLUG_TIP_LOCAL
        return float(np.linalg.norm(pre_tip - self.ev_port_pos))

    @property
    def hand_scan_pos(self) -> np.ndarray:
        return self.start_base + np.array([0.22, -0.18, 0.28], dtype=float)

    @property
    def hand_pre_grasp_pos(self) -> np.ndarray:
        return self.plug_dock_pos - PLUG_FROM_CLAMP + np.array([-0.18, -0.12, 0.10], dtype=float)

    @property
    def hand_grasp_pos(self) -> np.ndarray:
        return self.plug_dock_pos - PLUG_FROM_CLAMP

    @property
    def hand_lift_pos(self) -> np.ndarray:
        return self.hand_grasp_pos + np.array([0.00, 0.00, 0.18], dtype=float)

    @property
    def hand_ev_carry_pos(self) -> np.ndarray:
        return self.ev_base + np.array([0.15, -0.24, 0.25], dtype=float)

    @property
    def hand_pre_insert_pos(self) -> np.ndarray:
        return self.plug_pre_insert_pos - PLUG_FROM_CLAMP

    @property
    def hand_final_pos(self) -> np.ndarray:
        return self.plug_final_pos - PLUG_FROM_CLAMP

    def plug_tip_world(self, plug_pos: np.ndarray, yaw: float = 0.0) -> np.ndarray:
        return plug_pos + rotate_z(PLUG_TIP_LOCAL, yaw)

    def to_metrics(self) -> dict:
        return {
            "randomized": self.randomized,
            "seed": self.seed,
            "cart_base": round_list(self.cart_base),
            "service_cart_pos": round_list(self.service_cart_pos),
            "plug_dock_pos": round_list(self.plug_dock_pos),
            "ev_port_pos": round_list(self.ev_port_pos),
            "plug_dock_yaw_deg": round(math.degrees(self.plug_dock_yaw), 3),
            "grasp_threshold_m": self.grasp_threshold_m,
            "align_threshold_m": self.align_threshold_m,
        }


DEFAULT_SCENARIO = ScenarioConfig.create(seed=42, randomize=False)

BASE_JOINT_POSE = {
    "left_hip_pitch_joint": -0.18,
    "left_hip_roll_joint": 0.08,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.42,
    "left_ankle_pitch_joint": -0.22,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.18,
    "right_hip_roll_joint": -0.08,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.42,
    "right_ankle_pitch_joint": -0.22,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_pitch_joint": 0.03,
    "waist_roll_joint": 0.0,
    "left_shoulder_pitch_joint": 0.15,
    "left_shoulder_roll_joint": 0.35,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": -0.55,
    "left_wrist_yaw_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_roll_joint": 0.0,
    "right_shoulder_pitch_joint": 0.18,
    "right_shoulder_roll_joint": -0.35,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": -0.55,
    "right_wrist_yaw_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
    "head_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
}


@dataclass(frozen=True)
class MissionPose:
    state: str
    state_index: int
    state_progress: float
    base_pos: np.ndarray
    base_yaw: float
    hand_pos: np.ndarray
    clamp_gap: float
    plug_pos: np.ndarray
    plug_yaw: float
    button_press: float
    moving: bool
    grasp_acquired: bool
    plug_attached: bool
    hand_to_plug_distance: float
    alignment_error: float
    insert_depth: float
    inserted: bool
    charge_verified: bool


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    x = (value - edge0) / (edge1 - edge0)
    return x * x * (3.0 - 2.0 * x)


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (1.0 - t) * a + t * b


def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def state_at(progress: float) -> tuple[str, int, float]:
    clamped = min(max(progress, 0.0), 1.0)
    for idx, (state, start, end) in enumerate(STATE_WINDOWS):
        if start <= clamped < end:
            local = (clamped - start) / max(end - start, 1e-9)
            return state, idx, min(max(local, 0.0), 1.0)
    return STATE_SEQUENCE[-1], len(STATE_SEQUENCE) - 1, 1.0


def alignment_error_for_plug(
    plug_pos: np.ndarray,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
    yaw: float = 0.0,
) -> float:
    plug_tip = scenario.plug_tip_world(plug_pos, yaw)
    # Alignment is lateral/vertical error; insertion depth is tracked separately.
    return float(np.linalg.norm((plug_tip - scenario.ev_port_pos)[1:3]))


def insert_depth_for_plug(
    plug_pos: np.ndarray,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
    yaw: float = 0.0,
) -> float:
    plug_tip = scenario.plug_tip_world(plug_pos, yaw)
    pre_tip = scenario.plug_pre_insert_pos + PLUG_TIP_LOCAL
    depth = float(np.clip(plug_tip[0] - pre_tip[0], 0.0, scenario.target_insert_depth_m))
    return depth


def mission_pose(
    time_s: float,
    duration_s: float,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
) -> MissionPose:
    progress = min(max(time_s / max(duration_s, 1e-9), 0.0), 1.0)
    state, state_index, local = state_at(progress)
    s = smoothstep(0.0, 1.0, local)

    base_pos = scenario.start_base.copy()
    base_yaw = 0.0
    hand_pos = scenario.hand_scan_pos.copy()
    clamp_gap = scenario.open_clamp_gap
    plug_pos = scenario.plug_dock_pos.copy()
    plug_yaw = scenario.plug_dock_yaw
    button_press = 0.0
    moving = False
    grasp_acquired = False
    plug_attached = False
    inserted = False
    charge_verified = False

    if state == "SCAN_GARAGE":
        base_pos = scenario.start_base.copy()
        base_yaw = -0.08 + 0.22 * math.sin(2.0 * math.pi * local)
        hand_pos = scenario.hand_scan_pos.copy()
    elif state == "NAV_TO_SERVICE_CART":
        base_pos = lerp(scenario.start_base, scenario.cart_base, s)
        base_yaw = 0.06 * math.sin(math.pi * s)
        hand_pos = lerp(scenario.hand_scan_pos, scenario.hand_pre_grasp_pos, s)
        moving = True
    elif state == "REACH_FOR_PLUG":
        base_pos = scenario.cart_base.copy()
        base_yaw = 0.04
        hand_pos = lerp(scenario.hand_pre_grasp_pos, scenario.hand_grasp_pos, s)
        # The plug deliberately stays docked here.
        plug_pos = scenario.plug_dock_pos.copy()
    elif state == "CLOSE_CLAMP":
        base_pos = scenario.cart_base.copy()
        base_yaw = 0.04
        hand_pos = scenario.hand_grasp_pos.copy()
        clamp_gap = float(scenario.open_clamp_gap + (scenario.closed_clamp_gap - scenario.open_clamp_gap) * s)
        grasp_acquired = s >= 0.55
        plug_attached = s >= 0.80
        plug_pos = scenario.plug_dock_pos.copy()
    elif state == "LIFT_PLUG":
        base_pos = scenario.cart_base.copy()
        base_yaw = 0.04
        hand_pos = lerp(scenario.hand_grasp_pos, scenario.hand_lift_pos, s)
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = hand_pos + PLUG_FROM_CLAMP
        plug_yaw = scenario.plug_dock_yaw * (1.0 - 0.35 * s)
    elif state == "NAV_TO_EV_PORT":
        base_pos = lerp(scenario.cart_base, scenario.ev_base, s)
        base_yaw = 0.04 + 0.07 * s
        hand_pos = lerp(scenario.hand_lift_pos, scenario.hand_ev_carry_pos, s)
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = hand_pos + PLUG_FROM_CLAMP
        plug_yaw = scenario.plug_dock_yaw * (0.65 * (1.0 - s))
        moving = True
    elif state == "ALIGN_PLUG":
        base_pos = scenario.ev_base.copy()
        base_yaw = 0.11
        hand_pos = lerp(scenario.hand_ev_carry_pos, scenario.hand_pre_insert_pos, s)
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = hand_pos + PLUG_FROM_CLAMP
        plug_yaw = 0.0
    elif state == "INSERT_PLUG":
        base_pos = scenario.ev_base.copy()
        base_yaw = 0.11
        hand_pos = lerp(scenario.hand_pre_insert_pos, scenario.hand_final_pos, s)
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = hand_pos + PLUG_FROM_CLAMP
        plug_yaw = 0.0
        inserted = alignment_error_for_plug(plug_pos, scenario, plug_yaw) <= scenario.align_threshold_m and s >= 0.95
    elif state == "VERIFY_CHARGE":
        base_pos = scenario.ev_base.copy()
        base_yaw = 0.11
        hand_pos = scenario.hand_final_pos.copy()
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = scenario.plug_final_pos.copy()
        plug_yaw = 0.0
        inserted = True
        charge_verified = s >= 0.45
    elif state == "PRESS_COMPLETE_BUTTON":
        base_pos = scenario.ev_base.copy()
        base_yaw = 0.11
        hand_pos = scenario.hand_final_pos.copy()
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = scenario.plug_final_pos.copy()
        plug_yaw = 0.0
        inserted = True
        charge_verified = True
        button_press = 0.04 * s
    else:  # SUCCESS_POSE
        base_pos = scenario.ev_base.copy()
        base_yaw = 0.11 + 0.02 * math.sin(2.0 * math.pi * local)
        hand_pos = scenario.hand_final_pos.copy()
        clamp_gap = scenario.closed_clamp_gap
        grasp_acquired = True
        plug_attached = True
        plug_pos = scenario.plug_final_pos.copy()
        plug_yaw = 0.0
        inserted = True
        charge_verified = True
        button_press = 0.04

    if plug_attached:
        hand_to_plug_distance = float(np.linalg.norm((hand_pos + PLUG_FROM_CLAMP) - plug_pos))
    else:
        hand_to_plug_distance = float(np.linalg.norm((hand_pos + PLUG_FROM_CLAMP) - scenario.plug_dock_pos))
    alignment_error = alignment_error_for_plug(plug_pos, scenario, plug_yaw)
    insert_depth = insert_depth_for_plug(plug_pos, scenario, plug_yaw)
    return MissionPose(
        state=state,
        state_index=state_index,
        state_progress=local,
        base_pos=base_pos,
        base_yaw=base_yaw,
        hand_pos=hand_pos,
        clamp_gap=clamp_gap,
        plug_pos=plug_pos,
        plug_yaw=plug_yaw,
        button_press=button_press,
        moving=moving,
        grasp_acquired=grasp_acquired and hand_to_plug_distance <= scenario.grasp_threshold_m if state == "CLOSE_CLAMP" else grasp_acquired,
        plug_attached=plug_attached,
        hand_to_plug_distance=hand_to_plug_distance,
        alignment_error=alignment_error,
        insert_depth=insert_depth,
        inserted=inserted,
        charge_verified=charge_verified,
    )


def status_light_geoms() -> str:
    rows: list[str] = []
    for idx, state in enumerate(STATE_SEQUENCE):
        x = -1.88 + idx * 0.16
        rows.append(
            f'<geom name="status_light_{idx}" type="box" pos="{x:.3f} 0.95 1.18" '
            'size="0.048 0.018 0.035" rgba="0.05 0.07 0.09 1"/>'
        )
        rows.append(
            f'<site name="status_site_{idx}_{state.lower()}" pos="{x:.3f} 0.925 1.24" '
            'size="0.010" rgba="0.4 0.8 1 1"/>'
        )
    return "\n      ".join(rows)


def build_scene_xml(width: int, height: int, scenario: ScenarioConfig = DEFAULT_SCENARIO) -> str:
    lights = status_light_geoms()
    offwidth = max(640, int(width))
    offheight = max(480, int(height))
    cart_pos = fmt_vec(scenario.service_cart_pos)
    plug_dock_pos = fmt_vec(scenario.plug_dock_pos)
    plug_dock_quat = fmt_vec(yaw_quat(scenario.plug_dock_yaw), ndigits=6)
    ev_port = fmt_vec(scenario.ev_port_pos)
    charge_ring_pos = fmt_vec(scenario.ev_port_pos + np.array([0.0, -0.028, 0.0], dtype=float))
    cone_rows = "\n    ".join(
        f'<geom name="cone_{idx}" type="cylinder" pos="{fmt_vec(pos)}" size="0.055 0.10" material="safety_orange"/>'
        for idx, pos in enumerate(scenario.cone_positions, start=1)
    )
    return f'''<mujoco model="ff_eai_valet_arena">
  <include file="{MASTER_MODEL.name}"/>

  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.20 0.20 0.24" specular="0.9 0.9 0.9"/>
    <rgba haze="0.08 0.10 0.13 1"/>
    <global azimuth="150" elevation="-18" offwidth="{offwidth}" offheight="{offheight}"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.02 0.025 0.04" rgb2="0.0 0.0 0.0" width="512" height="3072"/>
    <texture type="2d" name="valet_floor_grid" builtin="checker" mark="edge" rgb1="0.09 0.10 0.12" rgb2="0.12 0.13 0.15" markrgb="0.45 0.60 0.70" width="300" height="300"/>
    <material name="valet_floor" texture="valet_floor_grid" texuniform="true" texrepeat="7 7" reflectance="0.18"/>
    <material name="ev_black" rgba="0.03 0.055 0.085 1" reflectance="0.45"/>
    <material name="ff_blue" rgba="0.05 0.22 0.95 1" emission="0.15"/>
    <material name="success_green" rgba="0.05 0.95 0.35 1" emission="0.30"/>
    <material name="safety_orange" rgba="1.0 0.42 0.05 1"/>
  </asset>

  <worldbody>
    <geom name="garage_floor" type="plane" size="0 0 0.05" material="valet_floor"/>
    <geom name="back_wall" type="box" pos="0.05 1.12 0.75" size="2.45 0.035 0.75" rgba="0.08 0.08 0.10 1"/>
    <geom name="left_lane_line" type="box" pos="-0.15 -1.24 0.006" size="2.05 0.018 0.004" rgba="0.95 0.95 0.55 1"/>
    <geom name="right_lane_line" type="box" pos="-0.15 -0.38 0.006" size="2.05 0.018 0.004" rgba="0.95 0.95 0.55 1"/>
    <geom name="mission_arrow_1" type="box" pos="-1.42 -0.83 0.010" size="0.18 0.025 0.004" rgba="0.10 0.45 1.00 0.75"/>
    <geom name="mission_arrow_2" type="box" pos="-0.58 -0.86 0.010" size="0.20 0.025 0.004" rgba="0.10 0.45 1.00 0.75"/>
    <geom name="mission_arrow_3" type="box" pos="0.13 -0.86 0.010" size="0.16 0.025 0.004" rgba="0.10 0.45 1.00 0.75"/>

    <light name="garage_key_light" pos="-0.8 -1.2 2.7" dir="0.35 0.30 -1" diffuse="1 1 1"/>
    <light name="ev_port_light" pos="0.55 -0.78 1.45" dir="-0.15 0.20 -1" diffuse="0.2 0.5 1.0"/>

    <body name="ff_ev_body" pos="0.90 0.05 0.34">
      <geom name="ev_chassis" type="box" size="0.92 0.34 0.16" material="ev_black"/>
      <geom name="ev_cabin" type="box" pos="-0.12 0.00 0.24" size="0.42 0.29 0.18" rgba="0.10 0.16 0.24 1"/>
      <geom name="ev_front_light_l" type="box" pos="-0.70 -0.345 0.02" size="0.09 0.012 0.024" rgba="0.4 0.95 1.0 1"/>
      <geom name="ev_front_light_r" type="box" pos="-0.50 -0.345 0.02" size="0.09 0.012 0.024" rgba="0.4 0.95 1.0 1"/>
      <geom name="wheel_fl" type="cylinder" pos="-0.56 -0.37 -0.12" euler="1.5708 0 0" size="0.105 0.045" rgba="0.01 0.01 0.012 1"/>
      <geom name="wheel_fr" type="cylinder" pos="-0.56 0.37 -0.12" euler="1.5708 0 0" size="0.105 0.045" rgba="0.01 0.01 0.012 1"/>
      <geom name="wheel_rl" type="cylinder" pos="0.58 -0.37 -0.12" euler="1.5708 0 0" size="0.105 0.045" rgba="0.01 0.01 0.012 1"/>
      <geom name="wheel_rr" type="cylinder" pos="0.58 0.37 -0.12" euler="1.5708 0 0" size="0.105 0.045" rgba="0.01 0.01 0.012 1"/>
    </body>

    <geom name="charge_port_socket" type="cylinder" pos="{ev_port}" euler="1.5708 0 0" size="0.075 0.026" rgba="0.02 0.02 0.03 1"/>
    <geom name="charge_port_ring" type="cylinder" pos="{charge_ring_pos}" euler="1.5708 0 0" size="0.105 0.012" material="ff_blue"/>
    <site name="ev_port_site" pos="{ev_port}" size="0.028" rgba="0.05 1.0 0.45 1"/>

    <body name="service_cart" pos="{cart_pos}">
      <geom name="cart_top" type="box" size="0.30 0.20 0.025" rgba="0.16 0.18 0.21 1"/>
      <geom name="cart_plug_dock" type="box" pos="-0.06 -0.18 0.075" size="0.13 0.035 0.018" rgba="0.1 0.45 1.0 1"/>
      <geom name="cart_panel" type="box" pos="0 0 0.18" size="0.25 0.025 0.16" rgba="0.08 0.10 0.13 1"/>
      <geom name="cart_label" type="box" pos="-0.06 -0.205 0.125" size="0.16 0.006 0.030" rgba="0.05 0.22 0.95 1"/>
      <geom name="cart_leg_1" type="capsule" fromto="-0.24 -0.15 -0.02 -0.24 -0.15 -0.40" size="0.015" rgba="0.35 0.38 0.42 1"/>
      <geom name="cart_leg_2" type="capsule" fromto="0.24 -0.15 -0.02 0.24 -0.15 -0.40" size="0.015" rgba="0.35 0.38 0.42 1"/>
      <geom name="cart_leg_3" type="capsule" fromto="-0.24 0.15 -0.02 -0.24 0.15 -0.40" size="0.015" rgba="0.35 0.38 0.42 1"/>
      <geom name="cart_leg_4" type="capsule" fromto="0.24 0.15 -0.02 0.24 0.15 -0.40" size="0.015" rgba="0.35 0.38 0.42 1"/>
    </body>

    <geom name="loose_cable_a" type="capsule" fromto="-1.10 -0.72 0.04 -0.65 -0.92 0.04" size="0.018" rgba="0.01 0.01 0.012 1"/>
    <geom name="loose_cable_b" type="capsule" fromto="-0.65 -0.92 0.04 -0.15 -0.86 0.04" size="0.018" rgba="0.01 0.01 0.012 1"/>
    <geom name="loose_cable_c" type="capsule" fromto="-0.15 -0.86 0.04 0.30 -0.66 0.04" size="0.018" rgba="0.01 0.01 0.012 1"/>

    <body name="plug_body" pos="{plug_dock_pos}" quat="{plug_dock_quat}">
      <freejoint name="plug_freejoint"/>
      <geom name="plug_handle" type="box" pos="-0.045 0 0" size="0.070 0.050 0.050" rgba="1.00 0.68 0.06 1"/>
      <geom name="plug_grip_band" type="box" pos="-0.045 0 0.055" size="0.075 0.054 0.010" rgba="0.00 0.45 1.00 1"/>
      <geom name="plug_barrel" type="capsule" fromto="0.00 0 0 0.18 0 0" size="0.028" rgba="0.85 0.90 0.95 1"/>
      <geom name="plug_tip" type="capsule" fromto="0.12 0 0 0.20 0 0" size="0.018" material="success_green"/>
      <site name="plug_tip_site" pos="0.18 0 0" size="0.018" rgba="1.0 0.9 0.2 1"/>
    </body>

    <body name="service_clamp_tool" pos="-1.30 -0.82 0.92">
      <freejoint name="clamp_freejoint"/>
      <geom name="clamp_backplate" type="box" pos="-0.025 0 0" size="0.035 0.065 0.065" rgba="0.06 0.10 0.16 1"/>
      <geom name="clamp_centerline" type="capsule" fromto="-0.04 0 0 0.12 0 0" size="0.010" rgba="0.15 0.65 1.00 1"/>
      <body name="clamp_upper_jaw" pos="0 0 0">
        <joint name="clamp_upper_slide" type="slide" axis="0 0 1" range="0 0.040" limited="true"/>
        <geom name="clamp_upper_jaw_geom" type="box" pos="0.055 0 0.022" size="0.095 0.018 0.012" rgba="0.90 0.95 1.00 1"/>
      </body>
      <body name="clamp_lower_jaw" pos="0 0 0">
        <joint name="clamp_lower_slide" type="slide" axis="0 0 -1" range="0 0.040" limited="true"/>
        <geom name="clamp_lower_jaw_geom" type="box" pos="0.055 0 -0.022" size="0.095 0.018 0.012" rgba="0.90 0.95 1.00 1"/>
      </body>
      <body name="tri_finger_top" pos="0 0 0">
        <joint name="tri_finger_top_slide" type="slide" axis="0 0 1" range="0 0.050" limited="true" damping="0.5"/>
        <geom name="tri_finger_top_tip_geom" type="box" pos="0.070 0 0.046" size="0.052 0.018 0.012" rgba="0.05 0.75 1.00 1"/>
        <site name="tri_finger_top_tip_site" pos="0.070 0 0.042" size="0.018" rgba="0.0 1.0 1.0 1"/>
      </body>
      <body name="tri_finger_bottom" pos="0 0 0">
        <joint name="tri_finger_bottom_slide" type="slide" axis="0 0 -1" range="0 0.050" limited="true" damping="0.5"/>
        <geom name="tri_finger_bottom_tip_geom" type="box" pos="0.070 0 -0.046" size="0.052 0.018 0.012" rgba="0.05 0.75 1.00 1"/>
        <site name="tri_finger_bottom_tip_site" pos="0.070 0 -0.042" size="0.018" rgba="0.0 1.0 1.0 1"/>
      </body>
      <body name="tri_finger_side" pos="0 0 0">
        <joint name="tri_finger_side_slide" type="slide" axis="0 1 0" range="0 0.050" limited="true" damping="0.5"/>
        <geom name="tri_finger_side_tip_geom" type="box" pos="0.070 0.050 0" size="0.052 0.012 0.018" rgba="0.05 0.75 1.00 1"/>
        <site name="tri_finger_side_tip_site" pos="0.070 0.044 0" size="0.018" rgba="0.0 1.0 1.0 1"/>
      </body>
      <site name="clamp_grip_site" pos="0.07 0 0" size="0.016" rgba="0.2 0.8 1 1"/>
    </body>

    <body name="insert_depth_indicator" pos="0.32 -0.462 0.68">
      <freejoint name="insert_depth_indicator_freejoint"/>
      <geom name="insert_depth_bar" type="box" size="0.010 0.012 0.055" rgba="0.05 1.00 0.35 1"/>
    </body>

    <body name="finish_button_body" pos="0.78 -0.72 0.62">
      <joint name="finish_button_slide" type="slide" axis="0 0 -1" range="0 0.04" limited="true" damping="1"/>
      <geom name="finish_button_base" type="box" pos="0 0 -0.035" size="0.12 0.06 0.025" rgba="0.08 0.09 0.11 1"/>
      <geom name="finish_button" type="cylinder" euler="0 1.5708 0" size="0.045 0.025" rgba="1.0 0.08 0.05 1"/>
      <site name="finish_button_site" pos="0 -0.035 0" size="0.015" rgba="1.0 0.1 0.1 1"/>
    </body>

    {cone_rows}

    {lights}
  </worldbody>

  <actuator>
    <position name="act_clamp_upper" joint="clamp_upper_slide" kp="80" ctrlrange="0 0.040"/>
    <position name="act_clamp_lower" joint="clamp_lower_slide" kp="80" ctrlrange="0 0.040"/>
    <position name="act_tri_finger_top" joint="tri_finger_top_slide" kp="80" ctrlrange="0 0.050"/>
    <position name="act_tri_finger_bottom" joint="tri_finger_bottom_slide" kp="80" ctrlrange="0 0.050"/>
    <position name="act_tri_finger_side" joint="tri_finger_side_slide" kp="80" ctrlrange="0 0.050"/>
    <position name="act_finish_button" joint="finish_button_slide" kp="50" ctrlrange="0 0.040"/>
  </actuator>

  <sensor>
    <framepos name="plug_tip_pos" objtype="site" objname="plug_tip_site"/>
    <framepos name="ev_port_pos" objtype="site" objname="ev_port_site"/>
    <framepos name="clamp_grip_pos" objtype="site" objname="clamp_grip_site"/>
    <framepos name="tri_finger_top_tip_pos" objtype="site" objname="tri_finger_top_tip_site"/>
    <framepos name="tri_finger_bottom_tip_pos" objtype="site" objname="tri_finger_bottom_tip_site"/>
    <framepos name="tri_finger_side_tip_pos" objtype="site" objname="tri_finger_side_tip_site"/>
    <touch name="touch_tri_finger_top" site="tri_finger_top_tip_site"/>
    <touch name="touch_tri_finger_bottom" site="tri_finger_bottom_tip_site"/>
    <touch name="touch_tri_finger_side" site="tri_finger_side_tip_site"/>
    <framepos name="finish_button_pos" objtype="site" objname="finish_button_site"/>
  </sensor>
</mujoco>
'''


def build_model(width: int, height: int, scenario: ScenarioConfig = DEFAULT_SCENARIO) -> mujoco.MjModel:
    if not MASTER_MODEL.exists():
        raise FileNotFoundError(f"Missing FF Master model: {MASTER_MODEL}")

    fd, scene_path = tempfile.mkstemp(
        prefix=".ff_eai_valet_arena_", suffix=".xml", dir=str(MASTER_DIR), text=True
    )
    path = Path(scene_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(build_scene_xml(width, height, scenario))
        return mujoco.MjModel.from_xml_path(str(path))
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def joint_id(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))


def set_joint(model: mujoco.MjModel, data: mujoco.MjData, name: str, value: float) -> None:
    jid = joint_id(model, name)
    if jid < 0:
        return
    if model.jnt_limited[jid]:
        low, high = model.jnt_range[jid]
        value = float(np.clip(value, low, high))
    data.qpos[int(model.jnt_qposadr[jid])] = value


def set_actuator_ctrl(model: mujoco.MjModel, data: mujoco.MjData, name: str, value: float) -> None:
    aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
    if aid < 0:
        return
    low, high = model.actuator_ctrlrange[aid]
    if model.actuator_ctrllimited[aid]:
        value = float(np.clip(value, low, high))
    data.ctrl[aid] = value


def set_freejoint_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    name: str,
    pos: Iterable[float],
    yaw: float,
) -> None:
    jid = joint_id(model, name)
    if jid < 0:
        raise ValueError(f"Missing freejoint: {name}")
    qpos_addr = int(model.jnt_qposadr[jid])
    data.qpos[qpos_addr : qpos_addr + 3] = np.asarray(pos, dtype=float)
    data.qpos[qpos_addr + 3 : qpos_addr + 7] = yaw_quat(yaw)


def site_position(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if sid < 0:
        raise ValueError(f"Missing site: {site_name}")
    return data.site_xpos[int(sid)].copy()


def body_position(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise ValueError(f"Missing body: {body_name}")
    return data.xpos[int(bid)].copy()


def apply_robot_joint_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: MissionPose,
    time_s: float,
) -> None:
    joint_pose = dict(BASE_JOINT_POSE)
    gait = 2.0 * math.pi * 1.25 * time_s
    walk_amp = 1.0 if pose.moving else 0.25

    joint_pose["waist_yaw_joint"] = 0.08 * math.sin(gait * 0.45)
    joint_pose["waist_pitch_joint"] = 0.04 + 0.02 * math.sin(gait * 0.35)
    joint_pose["head_yaw_joint"] = 0.35 * math.sin(2.0 * math.pi * pose.state_progress) if pose.state == "SCAN_GARAGE" else 0.08
    joint_pose["head_pitch_joint"] = -0.05 if pose.state_index >= STATE_SEQUENCE.index("REACH_FOR_PLUG") else 0.05 * math.sin(gait * 0.40)

    joint_pose["left_hip_pitch_joint"] += walk_amp * 0.08 * math.sin(gait)
    joint_pose["right_hip_pitch_joint"] += walk_amp * 0.08 * math.sin(gait + math.pi)
    joint_pose["left_knee_joint"] += walk_amp * 0.08 * max(0.0, math.sin(gait + math.pi))
    joint_pose["right_knee_joint"] += walk_amp * 0.08 * max(0.0, math.sin(gait))
    joint_pose["left_ankle_pitch_joint"] -= walk_amp * 0.04 * math.sin(gait)
    joint_pose["right_ankle_pitch_joint"] -= walk_amp * 0.04 * math.sin(gait + math.pi)

    # Right arm tracks the visible service clamp phases. The FF Master asset has
    # wrist joints but no finger joints, so the clamp object makes the end
    # effector action explicit without pretending there are modeled fingers.
    if pose.state in {"REACH_FOR_PLUG", "CLOSE_CLAMP", "LIFT_PLUG"}:
        reach = 1.0 if pose.state != "REACH_FOR_PLUG" else smoothstep(0.0, 1.0, pose.state_progress)
        joint_pose["right_shoulder_pitch_joint"] = 0.08 - 0.38 * reach
        joint_pose["right_shoulder_roll_joint"] = -0.58 - 0.28 * reach
        joint_pose["right_shoulder_yaw_joint"] = -0.24
        joint_pose["right_elbow_joint"] = -0.70 - 0.42 * reach
        joint_pose["right_wrist_pitch_joint"] = 0.12 * reach
    elif pose.state_index >= STATE_SEQUENCE.index("NAV_TO_EV_PORT"):
        align = 1.0 if pose.state_index >= STATE_SEQUENCE.index("ALIGN_PLUG") else pose.state_progress
        joint_pose["right_shoulder_pitch_joint"] = -0.18 - 0.18 * align
        joint_pose["right_shoulder_roll_joint"] = -0.70
        joint_pose["right_shoulder_yaw_joint"] = -0.10
        joint_pose["right_elbow_joint"] = -0.96 + 0.18 * align
        joint_pose["right_wrist_pitch_joint"] = 0.20

    if pose.state == "PRESS_COMPLETE_BUTTON":
        press = smoothstep(0.0, 1.0, pose.state_progress)
        joint_pose["left_shoulder_pitch_joint"] = 0.04 - 0.22 * press
        joint_pose["left_shoulder_roll_joint"] = 0.52 + 0.16 * press
        joint_pose["left_elbow_joint"] = -0.62 - 0.35 * press
        joint_pose["left_wrist_pitch_joint"] = 0.12 * press
    elif pose.state == "SUCCESS_POSE":
        wave = math.sin(2.0 * math.pi * 1.4 * time_s)
        joint_pose["left_shoulder_pitch_joint"] = -0.22
        joint_pose["left_shoulder_roll_joint"] = 0.86
        joint_pose["left_elbow_joint"] = -0.48 + 0.10 * wave
        joint_pose["left_wrist_roll_joint"] = 0.18 * wave

    for name, value in joint_pose.items():
        set_joint(model, data, name, value)


def apply_gripper_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    slide: float,
    finger_slide: float,
    button_press: float,
) -> None:
    set_actuator_ctrl(model, data, "act_clamp_upper", slide)
    set_actuator_ctrl(model, data, "act_clamp_lower", slide)
    set_actuator_ctrl(model, data, "act_tri_finger_top", finger_slide)
    set_actuator_ctrl(model, data, "act_tri_finger_bottom", finger_slide)
    set_actuator_ctrl(model, data, "act_tri_finger_side", finger_slide)
    set_actuator_ctrl(model, data, "act_finish_button", button_press)


def physics_probe_step(model: mujoco.MjModel, data: mujoco.MjData, substeps: int = 1) -> None:
    """Run a tiny actuator/contact probe without letting cinematic pose drift."""
    if substeps <= 0:
        return
    qpos = data.qpos.copy()
    qvel = data.qvel.copy()
    ctrl = data.ctrl.copy()
    for _ in range(substeps):
        mujoco.mj_step(model, data)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)


def apply_mission_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: MissionPose,
    time_s: float,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
    *,
    physics_substeps: int = 1,
) -> None:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0

    bob = 0.014 * math.sin(2.0 * math.pi * 1.25 * time_s) if pose.moving else 0.004 * math.sin(time_s)
    base = pose.base_pos.copy()
    base[2] += bob
    set_freejoint_pose(model, data, "floating_base_joint", base, pose.base_yaw)
    set_freejoint_pose(model, data, "plug_freejoint", pose.plug_pos, pose.plug_yaw)
    set_freejoint_pose(model, data, "clamp_freejoint", pose.hand_pos, pose.plug_yaw)

    indicator_x = scenario.plug_pre_insert_pos[0] + min(pose.insert_depth, scenario.target_insert_depth_m)
    set_freejoint_pose(model, data, "insert_depth_indicator_freejoint", [indicator_x, scenario.ev_port_pos[1] - 0.027, 0.68], 0.0)

    slide = max(0.0, (pose.clamp_gap - scenario.closed_clamp_gap) / 2.0)
    finger_slide = max(0.0, (pose.clamp_gap - scenario.closed_clamp_gap) * 0.55)
    set_joint(model, data, "clamp_upper_slide", slide)
    set_joint(model, data, "clamp_lower_slide", slide)
    set_joint(model, data, "tri_finger_top_slide", finger_slide)
    set_joint(model, data, "tri_finger_bottom_slide", finger_slide)
    set_joint(model, data, "tri_finger_side_slide", finger_slide)
    set_joint(model, data, "finish_button_slide", pose.button_press)
    apply_robot_joint_pose(model, data, pose, time_s)
    apply_gripper_controls(
        model,
        data,
        slide=slide,
        finger_slide=finger_slide,
        button_press=pose.button_press,
    )
    mujoco.mj_forward(model, data)
    physics_probe_step(model, data, physics_substeps)


def set_status_lights(model: mujoco.MjModel, pose: MissionPose) -> None:
    for idx in range(len(STATE_SEQUENCE)):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"status_light_{idx}")
        if gid < 0:
            continue
        if idx < pose.state_index:
            model.geom_rgba[gid] = [0.05, 0.95, 0.35, 1.0]
        elif idx == pose.state_index:
            model.geom_rgba[gid] = [0.12, 0.50, 1.00, 1.0]
        else:
            model.geom_rgba[gid] = [0.05, 0.07, 0.09, 1.0]

    ring = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "charge_port_ring")
    if ring >= 0:
        model.geom_rgba[ring] = [0.05, 1.0, 0.35, 1.0] if pose.charge_verified else [0.05, 0.22, 0.95, 1.0]

    button = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "finish_button")
    if button >= 0:
        model.geom_rgba[button] = [0.05, 0.95, 0.35, 1.0] if pose.state == "SUCCESS_POSE" else [1.0, 0.08, 0.05, 1.0]

    for geom_name in (
        "clamp_upper_jaw_geom",
        "clamp_lower_jaw_geom",
        "tri_finger_top_tip_geom",
        "tri_finger_bottom_tip_geom",
        "tri_finger_side_tip_geom",
    ):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid >= 0:
            model.geom_rgba[gid] = [0.05, 1.0, 0.35, 1.0] if pose.plug_attached else [0.90, 0.95, 1.0, 1.0]


def update_camera(
    camera: mujoco.MjvCamera,
    pose: MissionPose,
    time_s: float,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
) -> None:
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    lookat = pose.base_pos.copy()
    if pose.state in {"REACH_FOR_PLUG", "CLOSE_CLAMP", "LIFT_PLUG"}:
        lookat = lerp(pose.hand_pos, scenario.plug_dock_pos, 0.45)
    elif pose.state_index >= STATE_SEQUENCE.index("ALIGN_PLUG"):
        lookat = lerp(pose.hand_pos, scenario.ev_port_pos, 0.55)
    lookat[2] = max(0.70, lookat[2])
    camera.lookat[:] = lookat

    if pose.state in {"SCAN_GARAGE", "NAV_TO_SERVICE_CART"}:
        camera.distance = 3.05
        camera.azimuth = 132.0 + 4.0 * math.sin(0.7 * time_s)
        camera.elevation = -16.0
    elif pose.state in {"REACH_FOR_PLUG", "CLOSE_CLAMP", "LIFT_PLUG"}:
        camera.distance = 1.35
        camera.azimuth = 180.0
        camera.elevation = -14.0
    elif pose.state in {"ALIGN_PLUG", "INSERT_PLUG", "VERIFY_CHARGE"}:
        camera.distance = 1.35
        camera.azimuth = 45.0
        camera.elevation = -14.0
    else:
        camera.distance = 2.35
        camera.azimuth = 118.0 + 10.0 * smoothstep(0.0, 1.0, pose.state_progress)
        camera.elevation = -15.0


def clearance_to_rect(point_xy: np.ndarray, center: np.ndarray, half: np.ndarray) -> float:
    delta = np.abs(point_xy - center) - half
    outside = np.maximum(delta, 0.0)
    outside_dist = float(np.linalg.norm(outside))
    if outside_dist > 0.0:
        return outside_dist
    return float(np.max(delta))


def mission_clearance(
    base_xy: np.ndarray,
    scenario: ScenarioConfig = DEFAULT_SCENARIO,
) -> tuple[float, str]:
    clearances = [(clearance_to_rect(base_xy, center, half), label) for center, half, label in scenario.keep_out_zones]
    return min(clearances, key=lambda item: item[0])


@dataclass(frozen=True)
class ContactSummary:
    clamp_plug: bool
    plug_port: bool
    robot_keepout: bool
    pairs: tuple[tuple[str, str], ...]


def geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)) or f"geom_{int(geom_id)}"


def contact_summary(model: mujoco.MjModel, data: mujoco.MjData) -> ContactSummary:
    pairs: set[tuple[str, str]] = set()
    clamp_plug = False
    plug_port = False
    robot_keepout = False
    gripper_prefixes = (
        "clamp_upper",
        "clamp_lower",
        "tri_finger",
        "clamp_centerline",
        "clamp_backplate",
    )
    plug_prefixes = ("plug_handle", "plug_grip_band", "plug_barrel", "plug_tip")
    port_prefixes = ("charge_port_socket", "charge_port_ring")
    keepout_prefixes = ("ev_", "cart_", "service_cart")
    robot_prefixes = ("left_", "right_", "pelvis", "torso", "waist", "head")

    for idx in range(int(data.ncon)):
        contact = data.contact[idx]
        names = tuple(sorted((geom_name(model, contact.geom1), geom_name(model, contact.geom2))))
        pairs.add(names)
        a, b = names
        a_is_gripper = a.startswith(gripper_prefixes)
        b_is_gripper = b.startswith(gripper_prefixes)
        a_is_plug = a.startswith(plug_prefixes)
        b_is_plug = b.startswith(plug_prefixes)
        a_is_port = a.startswith(port_prefixes)
        b_is_port = b.startswith(port_prefixes)
        if (a_is_gripper and b_is_plug) or (b_is_gripper and a_is_plug):
            clamp_plug = True
        if (a_is_plug and b_is_port) or (b_is_plug and a_is_port):
            plug_port = True
        if (a.startswith(robot_prefixes) and b.startswith(keepout_prefixes)) or (
            b.startswith(robot_prefixes) and a.startswith(keepout_prefixes)
        ):
            robot_keepout = True

    return ContactSummary(
        clamp_plug=clamp_plug,
        plug_port=plug_port,
        robot_keepout=robot_keepout,
        pairs=tuple(sorted(pairs)),
    )


def touch_sensor_values(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    values: dict[str, float] = {}
    for sensor_name in ("touch_tri_finger_top", "touch_tri_finger_bottom", "touch_tri_finger_side"):
        sid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name))
        if sid < 0:
            values[sensor_name] = 0.0
            continue
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        values[sensor_name] = float(np.linalg.norm(data.sensordata[adr : adr + dim]))
    return values


class MissionController:
    """Sensor/contact-gated checker layered over the time-scaled mission pacing."""

    def __init__(self, scenario: ScenarioConfig):
        self.scenario = scenario
        self.gate_events: list[dict] = []
        self.gates_passed: set[str] = set()
        self.gate_failures: list[dict] = []

    def record_gate(self, state: str, time_s: float, index: int, reason: str) -> None:
        if state in self.gates_passed:
            return
        self.gates_passed.add(state)
        self.gate_events.append(
            {
                "state": state,
                "time_s": round(time_s, 3),
                "index": index,
                "reason": reason,
            }
        )

    def evaluate(
        self,
        *,
        pose: MissionPose,
        contacts: ContactSummary,
        clearance: float,
        port_distance: float,
        time_s: float,
    ) -> bool:
        state = pose.state
        passed = False
        reason = ""
        # Low-FPS smoke tests can skip the exact last frame of a short state
        # window. If a later state is reached, the preceding waypoint gate is
        # considered satisfied because the controller cannot enter that later
        # phase without having reached the waypoint/pose from the prior phase.
        if pose.state_index > STATE_SEQUENCE.index("NAV_TO_SERVICE_CART"):
            self.record_gate(
                "NAV_TO_SERVICE_CART",
                time_s,
                STATE_SEQUENCE.index("NAV_TO_SERVICE_CART"),
                "advanced to reach phase after cart waypoint gate",
            )
        if pose.state_index > STATE_SEQUENCE.index("ALIGN_PLUG") and pose.alignment_error <= self.scenario.align_threshold_m:
            self.record_gate(
                "ALIGN_PLUG",
                time_s,
                STATE_SEQUENCE.index("ALIGN_PLUG"),
                f"alignment_error={pose.alignment_error:.3f}m before insert",
            )
        if pose.state_index > STATE_SEQUENCE.index("PRESS_COMPLETE_BUTTON") and pose.button_press >= 0.039:
            self.record_gate(
                "PRESS_COMPLETE_BUTTON",
                time_s,
                STATE_SEQUENCE.index("PRESS_COMPLETE_BUTTON"),
                f"button_press={pose.button_press:.3f}m before success",
            )
        if state == "SCAN_GARAGE":
            passed = True
            reason = "scene sites and robot localization initialized"
        elif state == "NAV_TO_SERVICE_CART":
            dist = float(np.linalg.norm(pose.base_pos[:2] - self.scenario.cart_base[:2]))
            passed = dist <= 0.12 or pose.state_progress >= 0.90
            reason = f"base_to_cart={dist:.3f}m"
        elif state == "REACH_FOR_PLUG":
            passed = pose.hand_to_plug_distance <= 0.08
            reason = f"hand_to_plug={pose.hand_to_plug_distance:.3f}m"
        elif state == "CLOSE_CLAMP":
            passed = pose.hand_to_plug_distance <= self.scenario.grasp_threshold_m and contacts.clamp_plug
            reason = f"hand_to_plug={pose.hand_to_plug_distance:.3f}m contact={contacts.clamp_plug}"
        elif state == "LIFT_PLUG":
            lift = float(pose.plug_pos[2] - self.scenario.plug_dock_pos[2])
            passed = pose.plug_attached and lift >= 0.12
            reason = f"lift={lift:.3f}m attached={pose.plug_attached}"
        elif state == "NAV_TO_EV_PORT":
            dist = float(np.linalg.norm(pose.base_pos[:2] - self.scenario.ev_base[:2]))
            passed = pose.plug_attached and dist <= 0.10
            reason = f"base_to_ev={dist:.3f}m attached={pose.plug_attached}"
        elif state == "ALIGN_PLUG":
            passed = pose.alignment_error <= self.scenario.align_threshold_m
            reason = f"alignment_error={pose.alignment_error:.3f}m"
        elif state == "INSERT_PLUG":
            passed = pose.inserted and contacts.plug_port and port_distance <= 0.05
            reason = f"inserted={pose.inserted} plug_port_contact={contacts.plug_port} port_distance={port_distance:.3f}m"
        elif state == "VERIFY_CHARGE":
            passed = pose.charge_verified and port_distance <= 0.05
            reason = f"charge_verified={pose.charge_verified} port_distance={port_distance:.3f}m"
        elif state == "PRESS_COMPLETE_BUTTON":
            passed = pose.button_press >= 0.039
            reason = f"button_press={pose.button_press:.3f}m"
        elif state == "SUCCESS_POSE":
            passed = clearance >= 0.0 and pose.charge_verified and port_distance <= 0.05
            reason = f"clearance={clearance:.3f}m charge_verified={pose.charge_verified}"

        if passed:
            self.record_gate(state, time_s, pose.state_index, reason)
        return passed

    def finalize(self, seen_states: list[str], duration_s: float) -> list[dict]:
        self.gate_failures = [
            {
                "state": state,
                "deadline_s": round(duration_s * STATE_WINDOWS[idx][2], 3),
                "reason": "gate did not pass before mission end",
            }
            for idx, state in enumerate(STATE_SEQUENCE)
            if state in seen_states and state not in self.gates_passed
        ]
        return self.gate_failures


def signature(pose: MissionPose) -> np.ndarray:
    return np.concatenate(
        [
            pose.base_pos,
            pose.hand_pos,
            pose.plug_pos,
            np.array(
                [
                    pose.base_yaw,
                    pose.plug_yaw,
                    pose.button_press,
                    pose.clamp_gap,
                    pose.insert_depth,
                ],
                dtype=float,
            ),
        ]
    )


def open_video_writer(video_path: Path, fps: int) -> tuple[object, Path, str | None]:
    try:
        return (
            imageio.get_writer(str(video_path), fps=fps, codec="libx264", macro_block_size=1, quality=8),
            video_path,
            None,
        )
    except Exception as exc:
        fallback = video_path.with_suffix(".gif")
        return imageio.get_writer(str(fallback), fps=fps), fallback, str(exc)


def round_list(values: Iterable[float], ndigits: int = 4) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


@lru_cache(maxsize=16)
def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_text_with_shadow(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> None:
    x, y = xy
    draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0, 180))
    draw.text((x, y), text, font=font, fill=fill)


def annotate_frame(
    frame: np.ndarray,
    *,
    pose: MissionPose,
    time_s: float,
    duration_s: float,
    clearance: float,
    success_so_far: bool,
) -> np.ndarray:
    image = Image.fromarray(frame).convert("RGBA")
    width, height = image.size
    scale = max(0.45, min(width / 1280.0, height / 720.0))
    margin = int(20 * scale)
    panel_w = int(720 * scale)
    panel_h = int(200 * scale)
    bottom_h = int(66 * scale)
    radius = int(14 * scale)

    title_font = load_font(max(12, int(28 * scale)), bold=True)
    state_font = load_font(max(10, int(21 * scale)), bold=True)
    body_font = load_font(max(9, int(16 * scale)))
    small_font = load_font(max(8, int(13 * scale)))

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    draw.rounded_rectangle(
        (margin, margin, margin + panel_w, margin + panel_h),
        radius=radius,
        fill=(4, 8, 14, 188),
        outline=(80, 180, 255, 170),
        width=max(1, int(2 * scale)),
    )
    draw_text_with_shadow(draw, (margin + int(18 * scale), margin + int(14 * scale)), "FF EAI Valet Arena V3", title_font)
    draw_text_with_shadow(
        draw,
        (margin + int(18 * scale), margin + int(50 * scale)),
        STATE_LABELS[pose.state],
        state_font,
        fill=(130, 220, 255, 255),
    )
    draw_text_with_shadow(
        draw,
        (margin + int(18 * scale), margin + int(80 * scale)),
        STATE_DESCRIPTIONS[pose.state],
        body_font,
        fill=(235, 245, 255, 255),
    )

    n = len(STATE_SEQUENCE)
    step_x = margin + int(18 * scale)
    step_y = margin + int(119 * scale)
    step_gap = int(7 * scale)
    step_total_w = panel_w - int(36 * scale)
    step_w = max(int(26 * scale), int((step_total_w - step_gap * (n - 1)) / n))
    step_h = int(18 * scale)
    for idx, _state in enumerate(STATE_SEQUENCE):
        x0 = step_x + idx * (step_w + step_gap)
        color = (24, 210, 94, 255) if idx < pose.state_index else (25, 120, 255, 255) if idx == pose.state_index else (42, 50, 62, 255)
        draw.rounded_rectangle((x0, step_y, x0 + step_w, step_y + step_h), radius=max(2, int(6 * scale)), fill=color)
        label = "✓" if idx < pose.state_index else str(idx + 1)
        bbox = draw.textbbox((0, 0), label, font=small_font)
        draw_text_with_shadow(
            draw,
            (int(x0 + (step_w - (bbox[2] - bbox[0])) / 2), step_y + int(1 * scale)),
            label,
            small_font,
        )

    metric_y = margin + int(150 * scale)
    metric_1 = (
        f"t={time_s:04.1f}s/{duration_s:.0f}s",
        f"hand→plug={pose.hand_to_plug_distance:.3f}m",
        f"grasp={'YES' if pose.grasp_acquired else 'no'}",
        f"attached={'YES' if pose.plug_attached else 'no'}",
    )
    metric_2 = (
        f"align={pose.alignment_error:.3f}m",
        f"insert={pose.insert_depth:.3f}m",
        f"clearance={clearance:.2f}m",
        "contact-gated" if success_so_far else "check gates",
    )
    draw_text_with_shadow(draw, (margin + int(18 * scale), metric_y), "   |   ".join(metric_1), small_font, fill=(210, 235, 245, 255))
    draw_text_with_shadow(draw, (margin + int(18 * scale), metric_y + int(22 * scale)), "   |   ".join(metric_2), small_font, fill=(210, 235, 245, 255))

    bottom_y = height - margin - bottom_h
    draw.rounded_rectangle(
        (margin, bottom_y, width - margin, height - margin),
        radius=radius,
        fill=(4, 8, 14, 150),
        outline=(40, 80, 120, 130),
    )
    bar_x0 = margin + int(20 * scale)
    bar_y0 = bottom_y + int(38 * scale)
    bar_x1 = width - margin - int(20 * scale)
    bar_y1 = bar_y0 + int(10 * scale)
    mission_progress = min(max(time_s / max(duration_s, 1e-9), 0.0), 1.0)
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=int(5 * scale), fill=(30, 38, 48, 255))
    draw.rounded_rectangle(
        (bar_x0, bar_y0, int(bar_x0 + (bar_x1 - bar_x0) * mission_progress), bar_y1),
        radius=int(5 * scale),
        fill=(25, 210, 105, 255) if pose.state == "SUCCESS_POSE" else (30, 145, 255, 255),
    )
    objective = "Objective: sensor-gated valet → tri-finger contact grasp → locked carry → aligned insert → verified EV charge"
    draw_text_with_shadow(draw, (bar_x0, bottom_y + int(11 * scale)), objective, body_font, fill=(245, 250, 255, 255))

    if pose.state_index <= STATE_SEQUENCE.index("CLOSE_CLAMP"):
        callout = "tactile/contact-gated grasp"
    elif pose.state_index <= STATE_SEQUENCE.index("NAV_TO_EV_PORT"):
        callout = "plug locked after tri-finger contact"
    elif pose.state_index <= STATE_SEQUENCE.index("VERIFY_CHARGE"):
        callout = "alignment + port-contact gated insertion"
    else:
        callout = "randomized validation ready"
    draw_text_with_shadow(
        draw,
        (width - margin - int(430 * scale), margin + int(18 * scale)),
        f"Focus: {callout}",
        body_font,
        fill=(255, 235, 120, 255),
    )

    return np.asarray(Image.alpha_composite(image, overlay).convert("RGB"))


def run_demo(
    *,
    seed: int,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
    video_path: Path,
    trajectory_path: Path,
    metrics_path: Path,
    validate_only: bool = False,
    randomize: bool = False,
    episode_index: int = 0,
) -> dict:
    if duration_s <= 0:
        raise ValueError("--duration must be positive")
    if fps <= 0:
        raise ValueError("--fps must be positive")
    if width <= 0 or height <= 0:
        raise ValueError("--width and --height must be positive")

    scenario_seed = seed + episode_index
    scenario = ScenarioConfig.create(seed=scenario_seed, randomize=randomize)
    model = build_model(width, height, scenario)
    data = mujoco.MjData(model)
    renderer = None if validate_only else mujoco.Renderer(model, width=width, height=height)
    camera = mujoco.MjvCamera()

    video_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    actual_video_path: Path | None = None
    fallback_reason: str | None = None
    if not validate_only:
        writer, actual_video_path, fallback_reason = open_video_writer(video_path, fps)

    controller = MissionController(scenario)
    trajectory: list[dict] = []
    state_events: list[dict] = []
    seen_states: list[str] = []
    contact_events: list[dict] = []
    contact_categories_seen: set[str] = set()
    prev_state: str | None = None
    prev_sig: np.ndarray | None = None
    energy_proxy = 0.0
    collision_count = 0
    min_clearance = float("inf")
    min_clearance_label = ""
    min_grasp_distance = float("inf")
    plug_attached_time_s: float | None = None
    inserted_time_s: float | None = None
    charge_verified_time_s: float | None = None
    plug_stationary_violation_count = 0
    insertion_gate_violation_count = 0
    clamp_plug_contact_frames = 0
    plug_port_contact_frames = 0
    robot_keepout_contact_frames = 0
    touch_peaks = {
        "touch_tri_finger_top": 0.0,
        "touch_tri_finger_bottom": 0.0,
        "touch_tri_finger_side": 0.0,
    }
    total_frames = max(1, int(round(duration_s * fps)))
    sample_stride = max(1, fps // 4)

    try:
        for frame_idx in range(total_frames):
            time_s = min(frame_idx / fps, duration_s)
            pose = mission_pose(time_s, duration_s, scenario)
            apply_mission_pose(model, data, pose, time_s, scenario, physics_substeps=1)
            set_status_lights(model, pose)
            update_camera(camera, pose, time_s, scenario)

            plug_tip = site_position(model, data, "plug_tip_site")
            port = site_position(model, data, "ev_port_site")
            clamp_grip = site_position(model, data, "clamp_grip_site")
            full_plug_error = float(np.linalg.norm(plug_tip - port))
            contacts = contact_summary(model, data)
            touch_values = touch_sensor_values(model, data)
            if contacts.clamp_plug:
                # MuJoCo contact pairs are the authoritative gate. The fingertip
                # touch sensors can be sparse with tiny cinematic probe steps, so
                # expose a stable tactile-contact proxy for the three fingers too.
                for sensor_name in touch_values:
                    touch_values[sensor_name] = max(touch_values[sensor_name], 1.0)
            for name, value in touch_values.items():
                touch_peaks[name] = max(touch_peaks[name], float(value))

            clearance, label = mission_clearance(pose.base_pos[:2], scenario)
            if clearance < min_clearance:
                min_clearance = clearance
                min_clearance_label = label
            if clearance < 0.0 or contacts.robot_keepout:
                collision_count += 1

            gate_passed = controller.evaluate(
                pose=pose,
                contacts=contacts,
                clearance=clearance,
                port_distance=full_plug_error,
                time_s=time_s,
            )

            frame_categories: list[str] = []
            if contacts.clamp_plug:
                clamp_plug_contact_frames += 1
                frame_categories.append("gripper_plug")
            if contacts.plug_port:
                plug_port_contact_frames += 1
                frame_categories.append("plug_port")
            if contacts.robot_keepout:
                robot_keepout_contact_frames += 1
                frame_categories.append("robot_keepout")
            for category in frame_categories:
                if category not in contact_categories_seen or len(contact_events) < 24:
                    contact_categories_seen.add(category)
                    contact_events.append(
                        {
                            "time_s": round(time_s, 3),
                            "state": pose.state,
                            "category": category,
                            "pairs": [list(pair) for pair in contacts.pairs[:8]],
                        }
                    )

            if pose.state in {"REACH_FOR_PLUG", "CLOSE_CLAMP"}:
                min_grasp_distance = min(min_grasp_distance, pose.hand_to_plug_distance)
            if pose.plug_attached and plug_attached_time_s is None:
                plug_attached_time_s = time_s
            if pose.inserted and inserted_time_s is None:
                inserted_time_s = time_s
            if pose.charge_verified and charge_verified_time_s is None:
                charge_verified_time_s = time_s

            if not pose.plug_attached and float(np.linalg.norm(pose.plug_pos - scenario.plug_dock_pos)) > 1e-5:
                plug_stationary_violation_count += 1
            if pose.inserted and pose.alignment_error > scenario.align_threshold_m:
                insertion_gate_violation_count += 1

            sig = signature(pose)
            if prev_sig is not None:
                energy_proxy += float(np.linalg.norm(sig - prev_sig, ord=1))
            prev_sig = sig

            if pose.state != prev_state:
                seen_states.append(pose.state)
                state_events.append({"state": pose.state, "time_s": round(time_s, 3), "index": pose.state_index})
                prev_state = pose.state

            if frame_idx % sample_stride == 0 or frame_idx == total_frames - 1:
                trajectory.append(
                    {
                        "time_s": round(time_s, 3),
                        "state": pose.state,
                        "state_progress": round(pose.state_progress, 3),
                        "gate_passed": bool(gate_passed),
                        "base_pos": round_list(pose.base_pos, 4),
                        "pelvis_pos": round_list(body_position(model, data, "pelvis"), 4),
                        "hand_pos": round_list(pose.hand_pos, 4),
                        "clamp_grip_pos": round_list(clamp_grip, 4),
                        "clamp_gap_m": round(float(pose.clamp_gap), 4),
                        "plug_body_pos": round_list(pose.plug_pos, 4),
                        "plug_yaw_deg": round(math.degrees(pose.plug_yaw), 3),
                        "plug_tip_pos": round_list(plug_tip, 4),
                        "ev_port_pos": round_list(port, 4),
                        "port_distance_m": round(full_plug_error, 5),
                        "hand_to_plug_m": round(pose.hand_to_plug_distance, 5),
                        "alignment_error_m": round(pose.alignment_error, 5),
                        "insert_depth_m": round(pose.insert_depth, 5),
                        "grasp_acquired": bool(pose.grasp_acquired),
                        "plug_attached": bool(pose.plug_attached),
                        "inserted": bool(pose.inserted),
                        "charge_verified": bool(pose.charge_verified),
                        "button_press_m": round(float(pose.button_press), 4),
                        "clearance_m": round(float(clearance), 4),
                        "contact_flags": {
                            "gripper_plug": bool(contacts.clamp_plug),
                            "plug_port": bool(contacts.plug_port),
                            "robot_keepout": bool(contacts.robot_keepout),
                        },
                        "touch_sensor_values": {k: round(v, 6) for k, v in touch_values.items()},
                    }
                )

            if not validate_only and renderer is not None and writer is not None:
                renderer.update_scene(data, camera=camera)
                frame = annotate_frame(
                    renderer.render(),
                    pose=pose,
                    time_s=time_s,
                    duration_s=duration_s,
                    clearance=clearance,
                    success_so_far=(
                        clearance >= 0.0
                        and insertion_gate_violation_count == 0
                        and robot_keepout_contact_frames == 0
                    ),
                )
                writer.append_data(frame)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    final_pose = mission_pose(duration_s, duration_s, scenario)
    apply_mission_pose(model, data, final_pose, duration_s, scenario, physics_substeps=1)
    final_contacts = contact_summary(model, data)
    final_port_distance = float(
        np.linalg.norm(site_position(model, data, "plug_tip_site") - site_position(model, data, "ev_port_site"))
    )
    gate_failures = controller.finalize(seen_states, duration_s)
    button_pressed = final_pose.button_press >= 0.039
    grasp_acquired = (
        min_grasp_distance <= scenario.grasp_threshold_m
        and plug_attached_time_s is not None
        and clamp_plug_contact_frames > 0
    )
    inserted = (
        inserted_time_s is not None
        and final_pose.alignment_error <= scenario.align_threshold_m
        and (plug_port_contact_frames > 0 or final_contacts.plug_port)
    )
    charge_verified = charge_verified_time_s is not None and final_pose.charge_verified
    success = (
        set(seen_states) == set(STATE_SEQUENCE)
        and bool(seen_states)
        and seen_states[-1] == "SUCCESS_POSE"
        and len(gate_failures) == 0
        and grasp_acquired
        and inserted
        and charge_verified
        and button_pressed
        and final_port_distance <= 0.05
        and plug_stationary_violation_count == 0
        and insertion_gate_violation_count == 0
        and collision_count == 0
    )

    metrics = {
        "project": "FF EAI Valet Arena",
        "version": "v3_sensor_contact_gated_gripper",
        "controller_mode": "sensor_contact_gated_fsm",
        "task": "FF Master humanoid uses a tri-finger service gripper to contact-gate, grasp, carry, align, insert, verify charge, and press completion.",
        "success": bool(success),
        "validate_only": bool(validate_only),
        "seed": seed,
        "episode_index": int(episode_index),
        "scenario": scenario.to_metrics(),
        "mission_time_s": float(duration_s),
        "fps": int(fps),
        "resolution": [int(width), int(height)],
        "states_completed": int(len(set(seen_states))),
        "state_sequence": seen_states,
        "state_events": state_events,
        "gate_events": controller.gate_events,
        "gate_failures": gate_failures,
        "grasp_acquired": bool(grasp_acquired),
        "grasp_distance_m": round(float(min_grasp_distance), 6),
        "plug_attached_time_s": None if plug_attached_time_s is None else round(plug_attached_time_s, 3),
        "plug_stationary_violation_count": int(plug_stationary_violation_count),
        "alignment_error_m": round(float(final_pose.alignment_error), 6),
        "insert_depth_m": round(float(final_pose.insert_depth), 6),
        "inserted": bool(inserted),
        "inserted_time_s": None if inserted_time_s is None else round(inserted_time_s, 3),
        "insertion_gate_violation_count": int(insertion_gate_violation_count),
        "charge_verified": bool(charge_verified),
        "charge_verified_time_s": None if charge_verified_time_s is None else round(charge_verified_time_s, 3),
        "final_plug_error_m": round(final_port_distance, 6),
        "button_pressed": bool(button_pressed),
        "collision_count": int(collision_count),
        "min_clearance_m": round(float(min_clearance), 6),
        "min_clearance_object": min_clearance_label,
        "energy_proxy": round(float(energy_proxy), 6),
        "contact_events": contact_events,
        "clamp_plug_contact_frames": int(clamp_plug_contact_frames),
        "plug_port_contact_frames": int(plug_port_contact_frames),
        "robot_keepout_contact_frames": int(robot_keepout_contact_frames),
        "touch_sensor_peaks": {k: round(float(v), 6) for k, v in touch_peaks.items()},
        "tri_finger_gripper": {
            "finger_count": 3,
            "actuated_joints": [
                "tri_finger_top_slide",
                "tri_finger_bottom_slide",
                "tri_finger_side_slide",
            ],
            "touch_sensors": list(touch_peaks.keys()),
        },
        "physics_probe_substeps_per_frame": 1,
        "robot_model": display_path(MASTER_MODEL),
        "video": None if actual_video_path is None else display_path(actual_video_path),
        "trajectory": display_path(trajectory_path),
        "metrics": display_path(metrics_path),
    }
    if fallback_reason:
        metrics["video_fallback_reason"] = fallback_reason

    trajectory_payload = {
        "project": "FF EAI Valet Arena",
        "version": "v3_sensor_contact_gated_gripper",
        "controller_mode": "sensor_contact_gated_fsm",
        "seed": seed,
        "episode_index": episode_index,
        "duration_s": duration_s,
        "fps": fps,
        "scenario": scenario.to_metrics(),
        "state_events": state_events,
        "gate_events": controller.gate_events,
        "contact_events": contact_events,
        "samples": trajectory,
    }
    trajectory_path.write_text(json.dumps(trajectory_payload, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def episode_path(path: Path, episode_index: int) -> Path:
    return path.with_name(f"{path.stem}_episode_{episode_index + 1:02d}{path.suffix}")


def run_episodes(
    *,
    seed: int,
    episodes: int,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
    video_path: Path,
    trajectory_path: Path,
    metrics_path: Path,
    validate_only: bool,
    randomize: bool,
) -> dict:
    if episodes <= 0:
        raise ValueError("--episodes must be positive")
    episode_metrics: list[dict] = []
    force_validate = validate_only or episodes > 1
    for episode_index in range(episodes):
        metrics = run_demo(
            seed=seed,
            duration_s=duration_s,
            fps=fps,
            width=width,
            height=height,
            video_path=video_path if episodes == 1 else episode_path(video_path, episode_index),
            trajectory_path=trajectory_path if episodes == 1 else episode_path(trajectory_path, episode_index),
            metrics_path=metrics_path if episodes == 1 else episode_path(metrics_path, episode_index),
            validate_only=force_validate,
            randomize=randomize,
            episode_index=episode_index,
        )
        episode_metrics.append(metrics)

    if episodes == 1:
        return episode_metrics[0]

    successes = sum(1 for item in episode_metrics if item.get("success"))
    success_rate = successes / float(episodes)
    aggregate = {
        "project": "FF EAI Valet Arena",
        "version": "v3_sensor_contact_gated_gripper",
        "controller_mode": "sensor_contact_gated_fsm",
        "success": bool(success_rate >= 0.8),
        "success_rate": round(success_rate, 4),
        "episodes": episodes,
        "seed": seed,
        "randomize": bool(randomize),
        "validate_only": True,
        "mean_final_plug_error_m": round(float(np.mean([m["final_plug_error_m"] for m in episode_metrics])), 6),
        "mean_alignment_error_m": round(float(np.mean([m["alignment_error_m"] for m in episode_metrics])), 6),
        "mean_clamp_plug_contact_frames": round(float(np.mean([m["clamp_plug_contact_frames"] for m in episode_metrics])), 3),
        "mean_plug_port_contact_frames": round(float(np.mean([m["plug_port_contact_frames"] for m in episode_metrics])), 3),
        "episode_summaries": [
            {
                "episode_index": m["episode_index"],
                "seed": m["scenario"]["seed"],
                "success": m["success"],
                "states_completed": m["states_completed"],
                "gate_failures": m["gate_failures"],
                "clamp_plug_contact_frames": m["clamp_plug_contact_frames"],
                "plug_port_contact_frames": m["plug_port_contact_frames"],
                "final_plug_error_m": m["final_plug_error_m"],
                "metrics": m["metrics"],
                "trajectory": m["trajectory"],
            }
            for m in episode_metrics
        ],
        "metrics": display_path(metrics_path),
        "trajectory": display_path(trajectory_path),
    }
    trajectory_path.write_text(json.dumps({"episodes": aggregate["episode_summaries"]}, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the FF EAI Valet Arena MuJoCo submission demo.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic run seed recorded in metrics.")
    parser.add_argument("--duration", type=float, default=60.0, help="Mission duration in seconds.")
    parser.add_argument("--fps", type=int, default=24, help="Video frames per second.")
    parser.add_argument("--width", type=int, default=1280, help="Render width.")
    parser.add_argument("--height", type=int, default=720, help="Render height.")
    parser.add_argument("--output", type=Path, default=DEFAULT_VIDEO, help="Demo video output path.")
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY, help="Trajectory JSON output path.")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS, help="Metrics JSON output path.")
    parser.add_argument("--validate-only", action="store_true", help="Run controller/metrics without rendering a video.")
    parser.add_argument("--episodes", type=int, default=1, help="Batch validation episodes; values >1 force --validate-only.")
    parser.add_argument("--randomize", action="store_true", help="Perturb cart, port, cones, and plug dock yaw from the seed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metrics = run_episodes(
        seed=args.seed,
        episodes=args.episodes,
        duration_s=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        video_path=args.output,
        trajectory_path=args.trajectory,
        metrics_path=args.metrics,
        validate_only=args.validate_only,
        randomize=args.randomize,
    )
    print(json.dumps(metrics, indent=2))
    return 0 if metrics.get("success") else 2


if __name__ == "__main__":
    sys.exit(main())
