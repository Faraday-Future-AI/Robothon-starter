import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("WARNING: Pillow unavailable; using block-bar HUD fallback", file=sys.stderr)


STATE_LABELS = {
    "INIT": "SYSTEM INITIALIZATION",
    "SCAN_THERMAL": "THERMAL SCAN",
    "APPROACH_HOT_CELL": "APPROACH HOT CELL",
    "CONTACT_GATED_GRASP": "CONTACT-GATED GRASP",
    "FORCE_LIMITED_LIFT": "FORCE-LIMITED LIFT",
    "PLACE_IN_QUARANTINE": "QUARANTINE PLACEMENT",
    "OPEN_SERVICE_LATCH": "OPEN SERVICE LATCH",
    "PICK_CONNECTOR": "PICK REPLACEMENT CONNECTOR",
    "INSERT_CONNECTOR": "INSERT CONNECTOR",
    "PRESS_SELF_TEST": "PRESS SELF-TEST",
    "REPORT_SUCCESS": "TASK SUCCESS",
    "ABORT": "TASK ABORTED",
}

CAPTIONS = {
    "SCAN_THERMAL": "Probe visits all six cells; detection comes from the measured heat map.",
    "APPROACH_HOT_CELL": "The gantry aligns to the detected cell using measured world position.",
    "CONTACT_GATED_GRASP": "Weld assist can engage only after both finger sensors report contact.",
    "FORCE_LIMITED_LIFT": "Cell height must exceed 0.18 m while peak grip force remains below 8 N.",
    "PLACE_IN_QUARANTINE": "Fingers open, weld releases, then the cell must settle inside the box.",
    "OPEN_SERVICE_LATCH": "The yellow nub physically pushes the hinged service latch open.",
    "PICK_CONNECTOR": "The replacement connector is acquired with the same dual-contact rule.",
    "INSERT_CONNECTOR": "Seat position and low velocity verify the connector is physically placed.",
    "PRESS_SELF_TEST": "The yellow nub depresses the spring-return self-test button.",
    "REPORT_SUCCESS": "All eight gates passed from measured physical predicates.",
    "ABORT": "A required physical predicate was not observed before its safety timeout.",
}


def _font(size, bold=False):
    if not PIL_AVAILABLE:
        return None
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(filename, size=size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


class VideoRenderer:
    def __init__(self, model, data, output_path="media/demo.mp4", fps=30, width=1280, height=720):
        self.model = model
        self.data = data
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self.writer = imageio.get_writer(
            self.output_path,
            fps=self.fps,
            codec="libx264",
            quality=8,
            macro_block_size=None,
            ffmpeg_log_level="error",
        )
        self.video_time = 0.0
        self.frame_count = 0
        self.closed = False
        self.font_title = _font(34, bold=True)
        self.font_step = _font(25, bold=True)
        self.font_body = _font(20)
        self.font_small = _font(16)
        self.font_success = _font(58, bold=True)

    def _time_scale(self, state):
        return {
            "INIT": 1.0,
            "SCAN_THERMAL": 0.9,
            "APPROACH_HOT_CELL": 1.8,
            "CONTACT_GATED_GRASP": 3.0,
            "FORCE_LIMITED_LIFT": 2.5,
            "PLACE_IN_QUARANTINE": 2.2,
            "OPEN_SERVICE_LATCH": 2.6,
            "PICK_CONNECTOR": 2.2,
            "INSERT_CONNECTOR": 2.5,
            "PRESS_SELF_TEST": 3.0,
            "REPORT_SUCCESS": 1.0,
            "ABORT": 1.0,
        }.get(state, 1.0)

    def _camera(self, state):
        if state in ("SCAN_THERMAL", "REPORT_SUCCESS"):
            return "top_cam"
        if state == "OPEN_SERVICE_LATCH":
            return "latch_cam"
        if state in ("PICK_CONNECTOR", "INSERT_CONNECTOR"):
            return "connector_cam"
        if state == "PRESS_SELF_TEST":
            return "button_cam"
        return "main_cam"

    def render_step(self, snapshot, state_machine):
        assert float(snapshot["time"]) == float(self.data.time), "HUD snapshot is not synchronized"
        self.video_time += self.model.opt.timestep * self._time_scale(state_machine.state)
        target_frames = int(self.video_time * self.fps)
        while self.frame_count < target_frames:
            self.renderer.update_scene(self.data, camera=self._camera(state_machine.state))
            pixels = self.renderer.render()
            pixels = self._draw_hud(pixels, snapshot, state_machine)
            self.writer.append_data(pixels)
            self.frame_count += 1

    def _draw_hud(self, pixels, snapshot, state_machine):
        if not PIL_AVAILABLE:
            pixels = np.ascontiguousarray(pixels)
            pixels[:88, :, :] = (pixels[:88, :, :] * 0.25 + np.array([8, 20, 28]) * 0.75).astype(np.uint8)
            passed = state_machine.gates_passed
            for index in range(8):
                color = np.array([40, 210, 110] if index < passed else [80, 90, 100], dtype=np.uint8)
                pixels[24:64, 740 + index * 58 : 780 + index * 58] = color
            return pixels

        image = Image.fromarray(pixels).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((0, 0, self.width, 112), fill=(5, 16, 23, 232))
        draw.rectangle((0, 112, 315, 570), fill=(5, 16, 23, 205))
        draw.rectangle((0, 628, self.width, self.height), fill=(5, 16, 23, 225))
        draw.text((28, 16), "EV-Battery Guardian", font=self.font_title, fill=(235, 248, 252, 255))
        step = state_machine.workflow_step
        draw.text(
            (28, 64),
            f"STEP {step}/8  |  {STATE_LABELS.get(state_machine.state, state_machine.state)}",
            font=self.font_step,
            fill=(73, 218, 255, 255),
        )

        for index, gate in enumerate(state_machine.success_gates):
            x0 = 742 + index * 62
            passed = state_machine.success_gates[gate]
            color = (34, 205, 112, 255) if passed else (70, 83, 92, 255)
            draw.rounded_rectangle((x0, 30, x0 + 46, 76), radius=10, fill=color)
            draw.text((x0 + 16, 39), str(index + 1), font=self.font_small, fill=(255, 255, 255, 255))
        draw.text((742, 82), f"GATES PASSED  {state_machine.gates_passed}/8", font=self.font_small, fill=(225, 238, 242, 255))

        hot_temp = float(state_machine.sensors.temperatures_norm[state_machine.hot_cell_idx])
        telemetry = [
            ("HOT CELL", f"CELL {state_machine.hot_cell_idx}  |  {35 + hot_temp * 45:.0f} C"),
            ("GRIP FORCE", f"{snapshot['grip_force_n']:.2f} N / 8.00 N"),
            ("CELL HEIGHT", f"{snapshot['hot_cell_z']:.3f} m"),
            ("LATCH ANGLE", f"{snapshot['latch_angle']:.3f} rad"),
            ("SEAT ERROR", f"{snapshot.get('seat_error_m', 0.0):.3f} m"),
            ("BUTTON DEPTH", f"{snapshot['button_depth']:.3f} m"),
            ("WELD ASSIST", "ENGAGED" if snapshot["weld_active"] else "OFF"),
        ]
        draw.text((24, 138), "LIVE PHYSICAL EVIDENCE", font=self.font_step, fill=(255, 190, 64, 255))
        y = 188
        for label, value in telemetry:
            draw.text((24, y), label, font=self.font_small, fill=(136, 166, 178, 255))
            draw.text((24, y + 23), value, font=self.font_body, fill=(241, 247, 249, 255))
            y += 57

        caption = CAPTIONS.get(state_machine.state, "Deterministic Cartesian gantry initialization.")
        draw.text((28, 647), caption, font=self.font_body, fill=(244, 248, 250, 255))
        footer = (
            f"seed={snapshot['seed']}   uuid=6ac73abc-62a5-40fc-8033-01fb9ee6b4a1   "
            f"sim_t={snapshot['time']:.2f}s   {state_machine.last_event}"
        )
        draw.text((28, 687), footer, font=self.font_small, fill=(128, 166, 180, 255))

        if state_machine.state == "CONTACT_GATED_GRASP" and snapshot["weld_active"]:
            draw.rounded_rectangle((885, 130, 1240, 180), radius=12, fill=(225, 139, 30, 235))
            draw.text((905, 142), "WELD: ENGAGED (ASSIST)", font=self.font_body, fill=(20, 24, 20, 255))

        if state_machine.state == "REPORT_SUCCESS":
            draw.rounded_rectangle((350, 175, 1235, 555), radius=24, fill=(4, 34, 27, 228), outline=(38, 224, 127, 255), width=4)
            draw.text((485, 212), "TASK SUCCESS", font=self.font_success, fill=(73, 239, 151, 255))
            draw.text((563, 286), "8/8 PHYSICALLY VERIFIED", font=self.font_step, fill=(236, 251, 243, 255))
            callouts = (
                "HOT CELL -> QUARANTINE BOX",
                "SERVICE LATCH -> OPEN",
                "REPLACEMENT CONNECTOR -> SEATED",
                "SELF-TEST BUTTON -> PRESSED",
            )
            for index, text in enumerate(callouts):
                x = 410 + (index % 2) * 405
                y = 355 + (index // 2) * 78
                draw.rounded_rectangle((x, y, x + 370, y + 54), radius=10, fill=(18, 82, 61, 245))
                draw.text((x + 18, y + 15), text, font=self.font_small, fill=(239, 255, 247, 255))

        if state_machine.state == "ABORT":
            draw.rectangle((330, 230, 1245, 440), fill=(92, 12, 16, 235))
            draw.text((385, 265), f"ABORTED AT STEP {step}", font=self.font_success, fill=(255, 220, 220, 255))
            draw.text((385, 350), state_machine.fail_reason, font=self.font_body, fill=(255, 235, 235, 255))

        return np.asarray(Image.alpha_composite(image, overlay).convert("RGB"))

    def close(self):
        if self.closed:
            return
        self.writer.close()
        self.renderer.close()
        self.closed = True
        print(f"Video saved: {self.output_path} ({self.frame_count} frames, {self.frame_count / self.fps:.1f}s)")

