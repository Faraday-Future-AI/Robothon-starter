"""Demo-video writer and trajectory dataset writer.

Both outputs are produced by the very same run that executes the task, which is
exactly what the Robothon rules ask for: the video is not an edited screen
capture but a direct render of the submitted controller.

The renderer is created lazily so that importing the package never requires a
working OpenGL context; a headless machine can still run the simulation and
export the dataset with --no-video.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np


@dataclass
class RecorderConfig:
    """What to record and where to put it."""

    video_path: Optional[Path] = None
    dataset_path: Optional[Path] = None
    image_dir: Optional[Path] = None
    camera: str = "cinematic"
    overlay_camera: Optional[str] = "wrist_cam"
    width: int = 1280
    height: int = 720
    fps: int = 30
    overlay_scale: float = 0.28
    image_stride: int = 10
    video_quality: int = 8


class EpisodeRecorder:
    """Collects frames and per-step records for a single episode."""

    def __init__(self, model: mujoco.MjModel, config: RecorderConfig | None = None) -> None:
        self.model = model
        self.config = config or RecorderConfig()

        self._writer = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._overlay_renderer: Optional[mujoco.Renderer] = None
        self._records: List[Dict[str, Any]] = []
        self._next_frame_time = 0.0
        self._step_index = 0

        self.frames_written = 0
        self.images_written = 0

    # -------------------------------------------------------------- context

    def __enter__(self) -> "EpisodeRecorder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    # ------------------------------------------------------- lazy resources

    def _ensure_video(self) -> None:
        if self._writer is not None or self.config.video_path is None:
            return

        import imageio.v2 as imageio

        path = Path(self.config.video_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(path),
            fps=self.config.fps,
            macro_block_size=None,
            quality=self.config.video_quality,
        )
        self._renderer = mujoco.Renderer(
            self.model, height=self.config.height, width=self.config.width
        )
        if self.config.overlay_camera:
            overlay_height = int(self.config.height * self.config.overlay_scale)
            overlay_width = int(self.config.width * self.config.overlay_scale)
            self._overlay_renderer = mujoco.Renderer(
                self.model, height=overlay_height, width=overlay_width
            )

    # ------------------------------------------------------------ recording

    def capture(self, data: mujoco.MjData, sim_time: float) -> None:
        """Render one video frame if the frame clock says it is due."""
        if self.config.video_path is None:
            return

        self._ensure_video()
        if sim_time + 1e-9 < self._next_frame_time:
            return

        assert self._renderer is not None and self._writer is not None
        self._renderer.update_scene(data, camera=self.config.camera)
        frame = self._renderer.render()

        if self._overlay_renderer is not None:
            self._overlay_renderer.update_scene(data, camera=self.config.overlay_camera)
            inset = self._overlay_renderer.render()
            frame = self._composite(frame, inset)

        self._writer.append_data(frame)
        self.frames_written += 1
        self._next_frame_time += 1.0 / float(self.config.fps)

    @staticmethod
    def _composite(frame: np.ndarray, inset: np.ndarray, margin: int = 24) -> np.ndarray:
        """Paste the wrist camera into the top-right corner with a thin border."""
        out = frame.copy()
        h, w = inset.shape[:2]
        top = margin
        left = out.shape[1] - w - margin
        out[top - 2 : top + h + 2, left - 2 : left + w + 2] = 235
        out[top : top + h, left : left + w] = inset
        return out

    def log_step(
        self,
        observation: Dict[str, np.ndarray],
        stage: str,
        action: np.ndarray,
    ) -> None:
        """Append one state / action record to the dataset buffer."""
        if self.config.dataset_path is None:
            return

        record: Dict[str, Any] = {"step": self._step_index, "stage": stage}
        for key, value in observation.items():
            record[key] = np.asarray(value, dtype=float).round(6).tolist()
        record["action"] = np.asarray(action, dtype=float).round(6).tolist()
        self._records.append(record)
        self._step_index += 1

    def save_wrist_image(self, data: mujoco.MjData) -> None:
        """Optional RGB dump of the wrist camera for downstream learning."""
        if self.config.image_dir is None:
            return
        if self._step_index % max(1, self.config.image_stride) != 0:
            return

        import imageio.v2 as imageio

        if self._overlay_renderer is None:
            self._overlay_renderer = mujoco.Renderer(self.model, height=240, width=320)

        directory = Path(self.config.image_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self._overlay_renderer.update_scene(data, camera="wrist_cam")
        image = self._overlay_renderer.render()
        name = "wrist_" + str(self._step_index).zfill(6) + ".png"
        imageio.imwrite(str(directory / name), image)
        self.images_written += 1

    # ---------------------------------------------------------------- close

    def close(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

        for renderer in (self._renderer, self._overlay_renderer):
            if renderer is not None:
                renderer.close()
        self._renderer = None
        self._overlay_renderer = None

        if self.config.dataset_path is not None and self._records:
            path = Path(self.config.dataset_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                header = {"type": "shelf_sorter_episode", "metadata": metadata or {}}
                handle.write(json.dumps(header) + "\n")
                for record in self._records:
                    handle.write(json.dumps(record) + "\n")
