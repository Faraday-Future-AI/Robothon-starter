"""Offscreen video rendering and trajectory dataset writing.

Both helpers are optional at import time: MuJoCo's renderer needs a working
OpenGL context and the MP4 encoder needs imageio-ffmpeg, so the failure modes
are reported with actionable messages instead of bare stack traces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import mujoco
import numpy as np


class VideoRecorder:
    """Renders offscreen frames at a fixed wall-clock frame rate.

    The recorder samples on simulation time rather than on control ticks, so
    the exported clip always plays back at real-time speed regardless of the
    control frequency used by the policy.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        output_path: str | Path,
        fps: int = 30,
        width: int = 1280,
        height: int = 720,
        camera: str = "overview",
    ) -> None:
        self.model = model
        self.data = data
        self.output_path = Path(output_path)
        self.fps = int(fps)
        self.camera = camera

        try:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as exc:  # pragma: no cover - depends on the GL backend
            raise RuntimeError(
                "Could not create a MuJoCo offscreen renderer. On a headless "
                "machine set MUJOCO_GL=egl (or osmesa) before running."
            ) from exc

        self._frames: List[np.ndarray] = []
        self._next_capture_time = 0.0

    # ------------------------------------------------------------------ frames
    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def switch_camera(self, camera: str) -> None:
        """Cut to a different camera (used to show the wrist view mid-clip)."""
        self.camera = camera

    def capture(self) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=self.camera)
        frame = self._renderer.render()
        self._frames.append(frame)
        return frame

    def maybe_capture(self) -> bool:
        """Capture a frame if enough simulated time has elapsed."""
        if self.data.time + 1e-9 < self._next_capture_time:
            return False
        self.capture()
        self._next_capture_time = self.data.time + 1.0 / self.fps
        return True

    # ------------------------------------------------------------------ export
    def close(self) -> Path | None:
        """Encode the captured frames to an MP4 (falls back to a GIF)."""
        if not self._frames:
            return None

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "imageio is required to export the demo video: "
                "pip install 'imageio[ffmpeg]'"
            ) from exc

        try:
            imageio.mimwrite(
                self.output_path,
                self._frames,
                fps=self.fps,
                macro_block_size=None,
                quality=8,
            )
            written = self.output_path
        except Exception:  # pragma: no cover - ffmpeg missing
            written = self.output_path.with_suffix(".gif")
            imageio.mimwrite(written, self._frames, duration=1.0 / self.fps)

        self._frames.clear()
        return written


class TrajectoryWriter:
    """Collects per-step records and writes a compact learning-ready dataset.

    Output for every episode:

    * <name>.npz        - stacked float32 arrays (states, actions, sensors)
    * <name>.jsonl      - one human-readable record per control tick
    * <name>.meta.json  - episode level metadata and metrics
    """

    ARRAY_KEYS = (
        "time",
        "arm_qpos",
        "arm_qvel",
        "arm_ctrl",
        "ee_pos",
        "ee_quat",
        "gripper_width",
        "gripper_contact",
        "sensordata",
    )

    def __init__(self, output_dir: str | Path, name: str) -> None:
        self.output_dir = Path(output_dir)
        self.name = name
        self._records: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._records)

    def append(
        self,
        observation: Dict[str, Any],
        action: Sequence[float],
        info: Dict[str, Any] | None = None,
    ) -> None:
        record: Dict[str, Any] = {
            key: observation[key] for key in self.ARRAY_KEYS if key in observation
        }
        record["action"] = np.asarray(action, dtype=np.float32)
        if info:
            record["policy_state"] = info.get("state", "")
            record["target_cube"] = info.get("target_cube") or ""
            record["grasping"] = bool(info.get("grasping", False))
        self._records.append(record)

    # ------------------------------------------------------------------ export
    @staticmethod
    def _to_list(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value

    def write(self, metadata: Dict[str, Any] | None = None) -> Dict[str, Path]:
        if not self._records:
            raise RuntimeError("nothing to write - append() was never called")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.output_dir / f"{self.name}.npz"
        jsonl_path = self.output_dir / f"{self.name}.jsonl"
        meta_path = self.output_dir / f"{self.name}.meta.json"

        arrays: Dict[str, np.ndarray] = {}
        for key in (*self.ARRAY_KEYS, "action"):
            if key not in self._records[0]:
                continue
            arrays[key] = np.asarray(
                [np.atleast_1d(np.asarray(r[key], dtype=np.float32)) for r in self._records],
                dtype=np.float32,
            )
        np.savez_compressed(npz_path, **arrays)

        with jsonl_path.open("w", encoding="utf-8") as handle:
            for record in self._records:
                payload = {k: self._to_list(v) for k, v in record.items()}
                print(json.dumps(payload), file=handle)

        meta = {
            "name": self.name,
            "n_steps": len(self._records),
            "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        }
        if metadata:
            meta.update({k: self._to_list(v) for k, v in metadata.items()})
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {"npz": npz_path, "jsonl": jsonl_path, "meta": meta_path}
