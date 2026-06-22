from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "phase1.json"


@dataclass(frozen=True)
class PerturbationEnvelope:
    socket_y_m: tuple[float, float]
    socket_z_m: tuple[float, float]
    socket_yaw_deg: tuple[float, float]
    socket_pitch_deg: tuple[float, float]


@dataclass(frozen=True)
class SimulationConfig:
    timestep_s: float
    max_time_s: float
    control_dt_s: float
    settle_time_s: float


@dataclass(frozen=True)
class SuccessConfig:
    min_insertion_depth_m: float
    max_lateral_error_m: float
    max_roll_error_deg: float
    max_pitch_yaw_error_deg: float
    max_contact_force_n: float


@dataclass(frozen=True)
class ControllerConfig:
    approach_x_m: float
    contact_x_m: float
    seat_x_m: float
    safe_axial_force_n: float
    soft_wrist_force_n: float
    soft_wrist_torque_nm: float
    search_radius_m: float
    search_step_m: float
    touch_gain: float
    deflection_gain: float
    max_retries: int
    max_delta_x_m: float
    max_delta_y_m: float
    max_delta_z_m: float
    max_delta_roll_rad: float
    max_delta_pitch_rad: float
    max_delta_yaw_rad: float


@dataclass(frozen=True)
class Phase1Config:
    quick_seeds: tuple[int, ...]
    full_seeds: tuple[int, ...]
    perturbation: PerturbationEnvelope
    simulation: SimulationConfig
    success: SuccessConfig
    controller: ControllerConfig
    raw: dict[str, Any]

    @property
    def hash(self) -> str:
        encoded = json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


def _pair(value: list[float], name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be a two-value list")
    lo, hi = float(value[0]), float(value[1])
    if lo >= hi:
        raise ValueError(f"{name} must be ordered [min, max]")
    return (lo, hi)


def load_config(path: str | Path | None = None) -> Phase1Config:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    pert = raw["perturbation"]
    sim = raw["simulation"]
    suc = raw["success"]
    ctrl = raw["controller"]
    return Phase1Config(
        quick_seeds=tuple(int(seed) for seed in raw["quick_seeds"]),
        full_seeds=tuple(int(seed) for seed in raw["full_seeds"]),
        perturbation=PerturbationEnvelope(
            socket_y_m=_pair(pert["socket_y_m"], "socket_y_m"),
            socket_z_m=_pair(pert["socket_z_m"], "socket_z_m"),
            socket_yaw_deg=_pair(pert["socket_yaw_deg"], "socket_yaw_deg"),
            socket_pitch_deg=_pair(pert["socket_pitch_deg"], "socket_pitch_deg"),
        ),
        simulation=SimulationConfig(
            timestep_s=float(sim["timestep_s"]),
            max_time_s=float(sim["max_time_s"]),
            control_dt_s=float(sim["control_dt_s"]),
            settle_time_s=float(sim["settle_time_s"]),
        ),
        success=SuccessConfig(
            min_insertion_depth_m=float(suc["min_insertion_depth_m"]),
            max_lateral_error_m=float(suc["max_lateral_error_m"]),
            max_roll_error_deg=float(suc.get("max_roll_error_deg", suc["max_pitch_yaw_error_deg"])),
            max_pitch_yaw_error_deg=float(suc["max_pitch_yaw_error_deg"]),
            max_contact_force_n=float(suc["max_contact_force_n"]),
        ),
        controller=ControllerConfig(
            approach_x_m=float(ctrl["approach_x_m"]),
            contact_x_m=float(ctrl["contact_x_m"]),
            seat_x_m=float(ctrl["seat_x_m"]),
            safe_axial_force_n=float(ctrl["safe_axial_force_n"]),
            soft_wrist_force_n=float(ctrl["soft_wrist_force_n"]),
            soft_wrist_torque_nm=float(ctrl["soft_wrist_torque_nm"]),
            search_radius_m=float(ctrl["search_radius_m"]),
            search_step_m=float(ctrl["search_step_m"]),
            touch_gain=float(ctrl["touch_gain"]),
            deflection_gain=float(ctrl["deflection_gain"]),
            max_retries=int(ctrl["max_retries"]),
            max_delta_x_m=float(ctrl["max_delta_x_m"]),
            max_delta_y_m=float(ctrl["max_delta_y_m"]),
            max_delta_z_m=float(ctrl["max_delta_z_m"]),
            max_delta_roll_rad=float(ctrl["max_delta_roll_rad"]),
            max_delta_pitch_rad=float(ctrl["max_delta_pitch_rad"]),
            max_delta_yaw_rad=float(ctrl["max_delta_yaw_rad"]),
        ),
        raw=raw,
    )
