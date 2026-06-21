from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from cubli_balancer.controller import ReactionWheelController
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.story import (
    CONTACT_CORNER_BODY,
    control_step,
    lock_contact_corner,
    platform_contact_anchor,
    reset_story,
    rotation_matrix,
)


OUT = Path(__file__).resolve().parent / "outputs"


@dataclass
class AblationResult:
    case: str
    controller: str
    contact_model: str
    max_platform_deg: float
    max_corner_error_deg: float
    final_corner_error_deg: float
    max_contact_drift_mm: float
    downslope_travel_m: float
    max_wheel_momentum: float
    success: bool


class ZeroController:
    def torque(self, tilt_axis_body, angular_velocity_body, wheel_velocity):
        return np.zeros(3)


def set_low_friction(model) -> None:
    for name in ("platform_geom", "frame_x_nn", "frame_y_nn", "frame_z_nn"):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id >= 0:
            model.geom_friction[geom_id] = np.array([0.08, 0.002, 0.0001])


def run_case(case: str, use_controller: bool, no_slip: bool, low_friction: bool) -> AblationResult:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    if low_friction:
        set_low_friction(model)
    reset_story(mujoco, model, data, tilt_deg=0.5)

    controller = ReactionWheelController() if use_controller else ZeroController()
    start_xy = data.qpos[0:2].copy()
    max_error = 0.0
    final_error = 0.0
    max_platform = 0.0
    max_drift = 0.0
    max_momentum = 0.0

    for _ in range(int(24.0 / model.opt.timestep)):
        sample = control_step(
            mujoco,
            model,
            data,
            controller,
            no_slip=no_slip,
            showcase_attitude_hold=use_controller and no_slip,
        )
        max_error = max(max_error, sample.error_deg)
        final_error = sample.error_deg
        max_platform = max(max_platform, sample.platform_deg)
        max_momentum = max(max_momentum, sample.wheel_momentum)

        mujoco.mj_step(model, data)
        rotation = rotation_matrix(mujoco, data.qpos[3:7])
        if no_slip:
            lock_contact_corner(mujoco, model, data, rotation, sample.platform_deg)

        contact_world = data.qpos[0:3] + rotation @ CONTACT_CORNER_BODY
        drift = np.linalg.norm(contact_world - platform_contact_anchor(data, sample.platform_deg))
        max_drift = max(max_drift, float(drift) * 1000.0)

    travel = float(np.linalg.norm(data.qpos[0:2] - start_xy))
    success = final_error < 5.0 and max_drift < 1.0 and data.qpos[2] > 0.25
    return AblationResult(
        case=case,
        controller="reaction wheels" if use_controller else "off",
        contact_model="no-slip point contact" if no_slip else ("low friction" if low_friction else "physical friction"),
        max_platform_deg=max_platform,
        max_corner_error_deg=max_error,
        final_corner_error_deg=final_error,
        max_contact_drift_mm=max_drift,
        downslope_travel_m=travel,
        max_wheel_momentum=max_momentum,
        success=success,
    )


def write_csv(path: Path, rows: list[AblationResult]) -> None:
    fields = list(AblationResult.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def write_markdown(path: Path, rows: list[AblationResult]) -> None:
    lines = [
        "# Cubli Ablation Study",
        "",
        "This table isolates the two ingredients of the demo:",
        "",
        "- Reaction-wheel angular momentum stabilizes attitude.",
        "- No-slip high-friction point contact prevents downslope drift.",
        "",
        "| Case | Controller | Contact | Max platform | Final error | Max drift | Travel | Success |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.case} | {row.controller} | {row.contact_model} | "
            f"{row.max_platform_deg:.1f} deg | {row.final_corner_error_deg:.2f} deg | "
            f"{row.max_contact_drift_mm:.3f} mm | {row.downslope_travel_m:.2f} m | {row.success} |"
        )
    lines.append("")
    lines.append("The target behavior is the final row: stable corner balance on a 30 degree moving support with near-zero contact drift.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = [
        run_case("A: no wheel control", use_controller=False, no_slip=True, low_friction=False),
        run_case("B: wheels but low friction", use_controller=True, no_slip=False, low_friction=True),
        run_case("C: wheels + no-slip contact", use_controller=True, no_slip=True, low_friction=False),
    ]
    write_csv(OUT / "ablation.csv", rows)
    write_markdown(OUT / "ablation.md", rows)
    for row in rows:
        print(
            f"{row.case}: success={row.success}, final_error={row.final_corner_error_deg:.2f} deg, "
            f"drift={row.max_contact_drift_mm:.3f} mm, travel={row.downslope_travel_m:.2f} m"
        )


if __name__ == "__main__":
    main()
