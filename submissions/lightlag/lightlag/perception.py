"""Reading the corrosion cue out of the camera image.

This module exists so that "which connector is faulty" is never answered by
looking at simulator state. The faulty unit is marked only by the material on its
flange cue disc, and the only way to know which one that is, is to render the
pilot camera and look.

That constraint is what makes the whole comparison meaningful:

  * fog genuinely reduces contrast, so low visibility genuinely degrades the
    decision — no hand-tuned "probability of being wrong"
  * the autonomy's uncertainty is a MEASURED margin between the best and second
    best candidate, so "I am not sure, ask the surface" is derived from evidence
  * the human's advantage is also mechanical: they integrate the same noisy
    measurement over many frames, which beats a single-frame read by ~sqrt(n)

The score is a brightness-normalised red-blue chromaticity (see `_chroma`), which
separates corrosion (0.295) from mineral staining (0.175) from healthy grey
(-0.029) while staying invariant to how each disc happens to be lit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import SLOTS


def _chroma(rgb: np.ndarray) -> float:
    """Brightness-normalised red-blue chromaticity.

    Raw R-B is not usable here. The pilot camera sits off to one side, so the
    three cue discs are lit and viewed at different angles, and an absolute
    difference drifts with shading — enough that slot C reads consistently
    "warmer" than slot A whatever material is on it. Dividing by total intensity
    removes the shading term and leaves the material:

        corrosion  0.295      stain  0.175      healthy  -0.029
    """
    total = float(rgb[0] + rgb[1] + rgb[2])
    if total < 1e-6:
        return 0.0
    return float(rgb[0] - rgb[2]) / total


def project(scene, cam_id: int, point: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
    """Project a world point into image coordinates. Returns (u, v, depth).

    MuJoCo cameras look down their own -z axis with +y up, so depth is -rel_z and
    the vertical axis has to be flipped to land in image row order.
    """
    d = scene.data
    cam_pos = d.cam_xpos[cam_id]
    cam_mat = d.cam_xmat[cam_id].reshape(3, 3)
    rel = cam_mat.T @ (np.asarray(point, dtype=float) - cam_pos)
    depth = -float(rel[2])
    if depth <= 1e-6:
        return float("nan"), float("nan"), depth
    fovy = float(scene.model.cam_fovy[cam_id])
    focal = (height / 2.0) / np.tan(np.radians(fovy) / 2.0)
    u = width / 2.0 + focal * float(rel[0]) / depth
    v = height / 2.0 - focal * float(rel[1]) / depth
    return u, v, depth


def sample_patch(rgb: np.ndarray, u: float, v: float, radius: int = 3) -> np.ndarray | None:
    """Mean RGB in a small patch, or None if the point is off-frame."""
    height, width = rgb.shape[:2]
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    ui, vi = int(round(u)), int(round(v))
    if ui < radius or vi < radius or ui >= width - radius or vi >= height - radius:
        return None
    patch = rgb[vi - radius : vi + radius + 1, ui - radius : ui + radius + 1].astype(np.float64)
    return patch.reshape(-1, 3).mean(axis=0) / 255.0


@dataclass
class CueReading:
    """One look at the panel."""

    scores: dict[str, float]
    visible: dict[str, bool]

    @property
    def best(self) -> str | None:
        seen = {k: v for k, v in self.scores.items() if self.visible[k]}
        if not seen:
            return None
        return max(seen, key=seen.get)

    @property
    def margin(self) -> float:
        """Gap between the best and second-best score. This IS the confidence."""
        seen = sorted(
            (v for k, v in self.scores.items() if self.visible[k]), reverse=True
        )
        if len(seen) < 2:
            return 0.0
        return float(seen[0] - seen[1])


class CueSensor:
    """Reads the corrosion cue from a rendered camera frame."""

    def __init__(self, scene, renderer, camera: str = "rov_cam"):
        self.scene = scene
        self.renderer = renderer
        self.camera = camera
        self.cam_id = scene.model.camera(camera).id
        self._history: list[dict[str, float]] = []

    #: Ring radius sampled on the cue disc, in metres. The disc is 30.5 mm across
    #: but the connector's own 17 mm grip stem stands proud of it on the same axis,
    #: so from head-on the cue is an ANNULUS and its centre is just grey stem.
    #: Sampling the projected centre reads the stem every time, which scores every
    #: connector at about -0.10 regardless of material and drops identification to
    #: chance. 24 mm sits between the stem and the disc rim.
    RING_RADIUS = 0.024
    RING_SAMPLES = 12

    def look(self, noise: float = 0.0, rng: np.random.Generator | None = None) -> CueReading:
        """Render one frame and score each connector's cue disc."""
        rgb = self.renderer.frame(self.camera)
        height, width = rgb.shape[:2]
        panel_mat = self.scene.data.xmat[self.scene.panel_body].reshape(3, 3)
        # Disc plane is normal to the panel's x axis, so span it with y and z.
        span_y, span_z = panel_mat[:, 1], panel_mat[:, 2]

        scores: dict[str, float] = {}
        visible: dict[str, bool] = {}
        for slot in SLOTS:
            centre = self.scene.data.geom_xpos[self.scene.band_geom[slot]]
            samples = []
            for k in range(self.RING_SAMPLES):
                angle = 2.0 * np.pi * k / self.RING_SAMPLES
                offset = self.RING_RADIUS * (np.cos(angle) * span_y + np.sin(angle) * span_z)
                u, v, _ = project(self.scene, self.cam_id, centre + offset, width, height)
                patch = sample_patch(rgb, u, v, radius=2)
                if patch is not None:
                    samples.append(patch)
            if not samples:
                scores[slot] = -1.0
                visible[slot] = False
                continue
            mean = np.mean(samples, axis=0)
            score = _chroma(mean)
            if noise and rng is not None:
                score += float(rng.normal(0.0, noise))
            scores[slot] = score
            visible[slot] = True
        self._history.append(scores)
        return CueReading(scores, visible)

    def integrated(self) -> CueReading:
        """Average of every look so far — the operator's temporal integration.

        Averaging n independent noisy reads shrinks the noise by sqrt(n). This is
        the whole of the human's modelled perceptual advantage: same eyes, same
        murk, more patience. No accuracy constant is set by hand anywhere.
        """
        if not self._history:
            return CueReading({s: -1.0 for s in SLOTS}, {s: False for s in SLOTS})
        keys = SLOTS
        means = {
            k: float(np.mean([h[k] for h in self._history if h.get(k, -1.0) > -1.0] or [-1.0]))
            for k in keys
        }
        visible = {k: means[k] > -1.0 for k in keys}
        return CueReading(means, visible)

    def reset(self) -> None:
        self._history.clear()
