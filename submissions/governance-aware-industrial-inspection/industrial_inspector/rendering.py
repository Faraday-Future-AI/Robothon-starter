"""Interactive viewer and deterministic video rendering helpers."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as iio
import mujoco
from PIL import Image, ImageDraw, ImageFont

from .simulation import Simulation


class LiveViewer:
    def __init__(self, simulation: Simulation) -> None:
        import mujoco.viewer

        self.handle = mujoco.viewer.launch_passive(simulation.model, simulation.data)
        self.last_sync = 0.0

    def __call__(self, simulation: Simulation, _: dict) -> None:
        if simulation.data.time - self.last_sync >= 1 / 30:
            self.handle.sync()
            self.last_sync = simulation.data.time

    def close(self) -> None:
        self.handle.close()


class VideoRecorder:
    def __init__(
        self,
        simulation: Simulation,
        output: Path,
        fps: int = 30,
        simulation_fps: int = 10,
        writer=None,
    ) -> None:
        self.output = output
        self.fps = fps
        self.simulation_fps = simulation_fps
        self.renderer = mujoco.Renderer(simulation.model, height=368, width=640)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._owns_writer = writer is None
        self.writer = writer or iio.get_writer(output, fps=fps, codec="libx264", quality=8)
        self.next_frame = 0.0

    @staticmethod
    def overlay(frame, context: dict):
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        font = ImageFont.load_default()
        metrics = context.get("metrics", {})
        lines = [
            "GOVERNANCE-AWARE AUTONOMOUS INDUSTRIAL INSPECTION",
            f"Scenario: {context.get('scenario', 'unknown')}  Phase: {context.get('phase', 'startup')}",
            f"Decision: {context.get('decision', 'ALLOW')}  Event: {context.get('event', '')}",
            (
                f"Checkpoints: {metrics.get('checkpoints_completed', 0)}/3  "
                f"Inspections: {metrics.get('inspections_completed', 0)}/3  "
                f"Replans: {metrics.get('replans', 0)}  "
                f"Collisions: {metrics.get('collisions', 0)}"
            ),
        ]
        draw.rectangle((8, 8, 632, 78), fill=(0, 0, 0, 180))
        for index, line in enumerate(lines):
            draw.text((14, 13 + 16 * index), line[:105], fill=(255, 255, 255, 255), font=font)
        return __import__("numpy").asarray(image)

    def __call__(self, simulation: Simulation, context: dict) -> None:
        if simulation.data.time + 1e-9 >= self.next_frame:
            self.renderer.update_scene(simulation.data, camera="overview")
            frame = self.overlay(self.renderer.render().copy(), context)
            self.writer.append_data(frame)
            self.next_frame += 1 / self.simulation_fps

    def close(self) -> None:
        if self._owns_writer:
            self.writer.close()
        self.renderer.close()
