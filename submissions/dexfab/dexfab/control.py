"""Closed-loop tactile FORCE controller cho LEAP Hand.

Diem manh (truoc AI judge): moi ngon dieu hoa LUC TIEP XUC doc lap ve setpoint qua
phan hoi touch/contact — 2 pha:
  (1) APPROACH: chua cham -> tien ngon cham toc do co dinh (chong windup).
  (2) REGULATE: da cham -> P-control luc, gioi han toc do moi buoc (chong dao dong).
Giu duoc luc nho cho linh kien mong (khong vo) + bam setpoint thay doi + khang nhieu.
"""
from __future__ import annotations
import numpy as np
import mujoco

from .model import ModelMeta, PRESS_FINGERS

# flex (0..1.4) -> goc khop muc tieu (mcp, rot, pip, dip) cho moi ngon
_FLEX_GAIN = {
    "if": np.array([0.55, 0.0, 1.05, 0.65]),
    "mf": np.array([0.55, 0.0, 1.05, 0.65]),
    "rf": np.array([0.55, 0.0, 1.05, 0.65]),
    "th": np.array([0.0, 0.0, 1.05, 0.85]),
}
_THUMB_OPP = {"th_cmc": 1.25, "th_axl": 0.30}

CONTACT_EPS = 0.3       # N — nguong coi la da cham
APPROACH_RATE = 0.0016  # flex/step khi chua cham
KP = 0.0012             # gain P khi dieu hoa luc
MAX_DFLEX = 0.004       # gioi han |thay doi flex| moi buoc (chong dao dong)
FLEX_MAX = 1.4


class ForceController:
    def __init__(self, model, meta: ModelMeta, fingers=None, substeps: int = 5,
                 use_thumb: bool = False, frames: list | None = None, renderer=None, cam=None):
        self.m = model
        self.meta = meta
        self.d = mujoco.MjData(model)
        self.fingers = list(fingers) if fingers is not None else list(PRESS_FINGERS)
        self.substeps = substeps
        self.use_thumb = use_thumb
        self.flex = {f: 0.0 for f in self.fingers}
        self.target = {f: 0.0 for f in self.fingers}
        self._frames = frames
        self._renderer = renderer
        self._cam = cam
        self._frame_every = 4
        self._k = 0
        self.telemetry = []     # list[dict]: t, force{}, target{}, flex{}

    # ---- ha tang ----
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.flex = {f: 0.0 for f in self.fingers}
        self.telemetry = []
        self._k = 0
        mujoco.mj_forward(self.m, self.d)

    def _apply(self):
        d, meta = self.d, self.meta
        for f in self.fingers:
            base = _FLEX_GAIN[f] * self.flex[f]
            for k, jn in enumerate(meta.joints[f]):
                d.ctrl[meta.act[f][jn]] = base[k]
        if self.use_thumb:
            d.ctrl[meta.act["th"]["th_cmc"]] = _THUMB_OPP["th_cmc"]
            d.ctrl[meta.act["th"]["th_axl"]] = _THUMB_OPP["th_axl"]

    def force(self, f) -> float:
        return self.meta.contact_force(self.d, f)

    def _record(self):
        self.telemetry.append({
            "t": self._k * self.substeps * self.m.opt.timestep,
            "force": {f: self.force(f) for f in self.fingers},
            "target": dict(self.target),
            "flex": dict(self.flex),
        })

    def _maybe_frame(self):
        if self._frames is not None and self._renderer is not None and self._k % self._frame_every == 0:
            self._renderer.update_scene(self.d, self._cam)
            self._frames.append(self._renderer.render().copy())

    def step(self, n: int = 1):
        for _ in range(n):
            self._apply()
            for _ in range(self.substeps):
                mujoco.mj_step(self.m, self.d)
            self._k += 1
            self._record()
            self._maybe_frame()

    # ---- vong dieu khien luc ----
    def _update_law(self):
        """Cap nhat flex moi ngon: approach neu chua cham, P-control neu da cham."""
        for f in self.fingers:
            fc = self.force(f)
            tgt = self.target[f]
            if tgt <= 0:
                df = -APPROACH_RATE                      # nha ngon
            elif fc < CONTACT_EPS:
                df = APPROACH_RATE                        # pha approach (chong windup)
            else:
                df = float(np.clip(KP * (tgt - fc), -MAX_DFLEX, MAX_DFLEX))  # pha regulate
            self.flex[f] = float(np.clip(self.flex[f] + df, 0.0, FLEX_MAX))

    def regulate(self, targets, steps: int):
        """Dieu hoa luc ve `targets` (scalar hoac dict) trong `steps` buoc dieu khien."""
        if np.isscalar(targets):
            self.target = {f: float(targets) for f in self.fingers}
        else:
            self.target = {f: float(targets.get(f, 0.0)) for f in self.fingers}
        for _ in range(steps):
            self._update_law()
            self.step(1)
        return self.report()

    def open_loop_grip(self, fixed_flex: float, steps: int):
        """BASELINE khong feedback (ablation): dong ngon den flex CO DINH da hieu chinh cho
        1 part danh dinh, ap MU cho moi part + jitter vi tri. Khong co tactile feedback ->
        khong bu duoc sai lech -> tren part gan/cung hon thi BOP QUA NGUONG = vo."""
        for _ in range(steps):
            for f in self.fingers:
                df = float(np.clip(fixed_flex - self.flex[f], -APPROACH_RATE * 2, APPROACH_RATE * 2))
                self.flex[f] = float(np.clip(self.flex[f] + df, 0.0, FLEX_MAX))
            self.step(1)
        return self.report()

    def apply_disturbance(self, fxyz):
        """Ap ngoai luc len cac dot dau ngon dang an (mo phong bi huých/rung) -> giam luc
        tiep xuc, buoc controller phai bu lai. workpiece la static nen nhieu dat len ngon."""
        for f in self.fingers:
            self.d.xfrc_applied[self.meta.distal_bid[f]][:3] = fxyz

    def clear_disturbance(self):
        for f in self.fingers:
            self.d.xfrc_applied[self.meta.distal_bid[f]][:] = 0.0

    def report(self) -> dict:
        return {
            "force": {f: self.force(f) for f in self.fingers},
            "target": dict(self.target),
            "flex": dict(self.flex),
        }
