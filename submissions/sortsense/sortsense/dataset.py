"""Dataset recording for imitation / behaviour-cloning style pipelines.

`EpisodeLogger` is a simulation hook: it is called after every `mj_step` and
writes a decimated stream of transitions to `steps.jsonl` (one JSON object per
line, so the file can be streamed without loading it into memory).  Optional
camera capture stores synchronised RGB and depth tensors in a compressed
`.npz` archive next to it.

Layout produced for an episode called `ep_000`:

    <out_dir>/ep_000/meta.json      static scene + episode description
    <out_dir>/ep_000/steps.jsonl    per-step observations and actions
    <out_dir>/ep_000/frames.npz     optional rgb (N,H,W,3) + depth (N,H,W)
    <out_dir>/ep_000/result.json    task outcome written by the caller
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np


class EpisodeLogger:
    """Callable hook that records one episode to disk."""

    def __init__(
        self,
        out_dir: str | Path,
        cell,
        *,
        decimation: int = 10,
        camera: Optional[str] = None,
        camera_every: int = 50,
        camera_size: tuple[int, int] = (240, 320),
        capture_depth: bool = True,
        phase_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cell = cell
        self.decimation = max(1, int(decimation))
        self.camera = camera
        self.camera_every = max(1, int(camera_every))
        self.capture_depth = bool(capture_depth)
        self.phase_fn = phase_fn

        self.n_steps = 0
        self.n_records = 0
        self._rgb: list[np.ndarray] = []
        self._depth: list[np.ndarray] = []
        self._stream = (self.dir / "steps.jsonl").open("w", encoding="utf-8")

        self._renderer = None
        self._depth_renderer = None
        if camera is not None:
            import mujoco  # local import keeps the logger usable without rendering

            height, width = camera_size
            self._renderer = mujoco.Renderer(cell.model, height=height, width=width)
            if self.capture_depth:
                self._depth_renderer = mujoco.Renderer(cell.model, height=height, width=width)
                self._depth_renderer.enable_depth_rendering()

        self._write_meta()

    # -------------------------------------------------------------------- meta
    def _write_meta(self) -> None:
        cell = self.cell
        meta = {
            "model": cell.model_path.name,
            "timestep_s": cell.dt,
            "decimation": self.decimation,
            "control_rate_hz": round(1.0 / (cell.dt * self.decimation), 2),
            "arm_joints": list(cell.ARM_JOINTS),
            "parcels": list(cell.PARCELS),
            "hidden_masses_kg": {k: round(v, 4) for k, v in cell.true_masses.items()},
            "camera": self.camera,
            "camera_every": self.camera_every,
            "observation_keys": sorted(cell.observation().keys()),
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n",
                                            encoding="utf-8")

    # -------------------------------------------------------------------- hook
    def __call__(self, cell) -> None:
        self.n_steps += 1
        if self.n_steps % self.decimation:
            return

        record = cell.observation()
        record["step"] = self.n_steps
        if self.phase_fn is not None:
            record["phase"] = self.phase_fn()
        self._stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.n_records += 1

        if self._renderer is not None and self.n_steps % self.camera_every == 0:
            self._renderer.update_scene(cell.data, camera=self.camera)
            self._rgb.append(self._renderer.render().astype(np.uint8))
            if self._depth_renderer is not None:
                self._depth_renderer.update_scene(cell.data, camera=self.camera)
                self._depth.append(self._depth_renderer.render().astype(np.float32))

    # ------------------------------------------------------------------ finish
    def write_result(self, payload: dict) -> None:
        (self.dir / "result.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")

    def close(self) -> dict:
        self._stream.close()
        summary = {"dir": str(self.dir), "records": self.n_records,
                   "steps": self.n_steps, "frames": len(self._rgb)}
        if self._rgb:
            arrays = {"rgb": np.stack(self._rgb)}
            if self._depth:
                arrays["depth"] = np.stack(self._depth)
            np.savez_compressed(self.dir / "frames.npz", **arrays)
        for renderer in (self._renderer, self._depth_renderer):
            if renderer is not None:
                renderer.close()
        return summary

    def __enter__(self) -> "EpisodeLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
