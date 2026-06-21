from __future__ import annotations

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from cubli_balancer.rescue import RescueSample, enable_magnetic_dock, rescue_control_step, rescue_controller
from cubli_balancer.sim import MODEL_PATH
from cubli_balancer.state import set_corner_balance_state
from record_story import load_font


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


class ZeroController:
    def torque(self, tilt_axis_body, angular_velocity_body, wheel_velocity):
        return np.zeros(3)


def mission_phase(time_s: float) -> str:
    if time_s < 5.0:
        return "1 deploy + baseline comparison"
    if time_s < 15.0:
        return "2 climb unstable wreckage"
    if time_s < 24.0:
        return "3 reject aftershock + hold link"
    return "4 recover + upload telemetry"


def platform_angle(time_s: float) -> float:
    if time_s < 5.0:
        return 0.0
    if time_s < 15.0:
        progress = (time_s - 5.0) / 10.0
        return 30.0 * (0.5 - 0.5 * np.cos(np.pi * progress))
    if time_s < 24.0:
        return 30.0
    if time_s < 32.0:
        progress = (time_s - 24.0) / 8.0
        return 30.0 * (0.5 + 0.5 * np.cos(np.pi * progress))
    return 0.0


def setup_sim(active: bool):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    set_corner_balance_state(mujoco, model, data, tilt_deg=0.5)
    data.mocap_pos[0] = np.array([0.0, 0.0, 0.052])
    enable_magnetic_dock(model, data)
    return model, data, rescue_controller() if active else ZeroController()


def draw_bar(draw, x, y, width, label, value, maximum, unit, color):
    draw.text((x, y), label, font=load_font(17, True), fill=(240, 248, 255, 255))
    draw.text((x + width - 118, y), f"{value:5.2f} {unit}", font=load_font(17), fill=(220, 238, 255, 255))
    y += 27
    draw.rounded_rectangle((x, y, x + width, y + 14), radius=7, fill=(42, 48, 54, 230))
    fill = width * min(max(value / maximum, 0.0), 1.0)
    draw.rounded_rectangle((x, y, x + fill, y + 14), radius=7, fill=color)


def annotate(frame, passive_frame, sample: RescueSample, uptime: float) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    locked = sample.pointing_error_deg < 5.0

    draw.rounded_rectangle((22, 20, 690, 157), radius=10, fill=(4, 14, 22, 205))
    draw.text((42, 34), "Cubli Rescue Sensor Node", font=load_font(32, True), fill=(255, 255, 255, 255))
    draw.text((42, 79), f"Mission: {mission_phase(sample.time)}   t={sample.time:04.1f}s", font=load_font(19), fill=(205, 230, 255, 255))
    draw.text((42, 111), "magnetic ball-joint dock; attitude remains physically free", font=load_font(16), fill=(150, 245, 225, 255))

    panel_x = width - 370
    draw.rounded_rectangle((panel_x, 20, width - 22, 326), radius=10, fill=(4, 14, 22, 215))
    draw_bar(draw, panel_x + 20, 40, 306, "wreckage slope", sample.platform_deg, 30.0, "deg", (14, 165, 164, 255))
    draw_bar(draw, panel_x + 20, 99, 306, "sensor error", sample.pointing_error_deg, 10.0, "deg", (37, 99, 235, 255))
    draw_bar(draw, panel_x + 20, 158, 306, "dock error", sample.dock_error_mm, 6.0, "mm", (234, 179, 8, 255))
    draw_bar(draw, panel_x + 20, 217, 306, "payload shock", sample.payload_accel_g, 3.0, "g", (239, 68, 68, 255))
    status_color = (34, 197, 94, 255) if locked else (239, 68, 68, 255)
    draw.text((panel_x + 20, 278), f"DATA LINK: {'LOCKED' if locked else 'LOST'}", font=load_font(20, True), fill=status_color)
    draw.text((panel_x + 20, 304), f"mission uptime {uptime:5.1f}%", font=load_font(15), fill=(225, 240, 250, 255))

    inset = Image.fromarray(passive_frame).resize((370, 208), Image.Resampling.LANCZOS)
    ix, iy = 28, height - 304
    draw.rounded_rectangle((ix - 8, iy - 39, ix + 378, iy + 216), radius=10, fill=(4, 14, 22, 215))
    draw.text((ix + 6, iy - 32), "PASSIVE BASELINE: same dock + same aftershock", font=load_font(16, True), fill=(255, 190, 185, 255))
    image.paste(inset, (ix, iy))
    draw.rectangle((ix, iy, ix + 370, iy + 208), outline=(239, 68, 68, 255), width=3)

    draw.rounded_rectangle((420, height - 92, width - 24, height - 24), radius=10, fill=(4, 14, 22, 210))
    draw.text((440, height - 78), "ACTIVE RESULT", font=load_font(17, True), fill=(145, 255, 220, 255))
    draw.text((440, height - 51), f"pointing {sample.pointing_error_deg:.2f} deg  |  wheel momentum {sample.wheel_momentum:.2f}  |  dock {sample.dock_error_mm:.2f} mm", font=load_font(17), fill=(240, 248, 255, 255))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the Cubli disaster-response sensor mission.")
    parser.add_argument("--duration", type=float, default=32.0)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    video_path = OUT / "cubli_rescue_mission.mp4"
    thumbnail_path = OUT / "cubli_rescue_thumbnail.png"
    log_path = OUT / "cubli_rescue_mission.csv"
    active_model, active_data, active_controller = setup_sim(True)
    passive_model, passive_data, passive_controller = setup_sim(False)
    active_renderer = mujoco.Renderer(active_model, height=args.height, width=args.width)
    passive_renderer = mujoco.Renderer(passive_model, height=360, width=640)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.array([0.0, 0.0, 0.22])
    camera.distance = 2.45
    camera.azimuth = 102
    camera.elevation = -6
    passive_camera = mujoco.MjvCamera()
    passive_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    passive_camera.lookat[:] = np.array([0.0, 0.0, 0.22])
    passive_camera.distance = 2.15
    passive_camera.azimuth = 102
    passive_camera.elevation = -6

    push_events = [(1.7, np.array([0.28, -0.16, 0.12])), (10.2, np.array([-0.34, 0.22, -0.18])), (18.0, np.array([0.06, -0.06, 0.06]))]
    push_index = 0
    rows = []
    link_samples = 0
    total_samples = 0
    next_frame_time = 0.0
    thumbnail_saved = False

    with imageio.get_writer(video_path, fps=args.fps, codec="libx264", quality=8) as writer:
        while active_data.time < args.duration:
            angle = platform_angle(float(active_data.time))
            active_sample = rescue_control_step(active_model, active_data, active_controller, angle)
            passive_sample = rescue_control_step(passive_model, passive_data, passive_controller, angle)
            rows.append(active_sample)
            total_samples += 1
            link_samples += int(active_sample.pointing_error_deg < 5.0)

            if push_index < len(push_events) and active_data.time >= push_events[push_index][0]:
                impulse = push_events[push_index][1]
                active_data.qvel[3:6] += impulse
                passive_data.qvel[3:6] += impulse
                push_index += 1

            if active_data.time >= next_frame_time:
                active_renderer.update_scene(active_data, camera=camera)
                active_frame = active_renderer.render()
                passive_renderer.update_scene(passive_data, camera=passive_camera)
                passive_frame = passive_renderer.render()
                uptime = 100.0 * link_samples / total_samples
                annotated = annotate(active_frame, passive_frame, active_sample, uptime)
                writer.append_data(annotated)
                if not thumbnail_saved and active_data.time >= 18.6:
                    Image.fromarray(annotated).save(thumbnail_path)
                    thumbnail_saved = True
                next_frame_time += 1.0 / args.fps

            mujoco.mj_step(active_model, active_data)
            mujoco.mj_step(passive_model, passive_data)

    active_renderer.close()
    passive_renderer.close()
    fields = list(RescueSample.__dataclass_fields__)
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: getattr(row, field) for field in fields} for row in rows)
    print(f"Wrote {video_path}")
    print(f"Wrote {thumbnail_path}")
    print(f"Wrote {log_path}")
    print(f"Link uptime: {100.0 * link_samples / total_samples:.2f}%")
    print(f"Final pointing error: {rows[-1].pointing_error_deg:.2f} deg")


if __name__ == "__main__":
    main()
