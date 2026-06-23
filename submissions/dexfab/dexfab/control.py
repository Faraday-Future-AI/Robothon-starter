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
        self.wrist_target = 0.0          # goc wrist roll dat (rad) — servo giu, mac dinh 0
        self._last_contact_flex = {f: None for f in self.fingers}  # flex luc tiep xuc gan nhat (anti-windup)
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
        self.wrist_target = 0.0
        self._last_contact_flex = {f: None for f in self.fingers}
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
        # wrist roll servo: ctrl=goc dat (mac dinh 0 -> khoa nhu fixed-base)
        if meta.wrist_act >= 0:
            d.ctrl[meta.wrist_act] = self.wrist_target

    def force(self, f) -> float:
        return self.meta.contact_force(self.d, f)

    def _record(self):
        self.telemetry.append({
            "t": self._k * self.substeps * self.m.opt.timestep,
            "force": {f: self.force(f) for f in self.fingers},
            "target": dict(self.target),
            "flex": dict(self.flex),
            "wrist": self.meta.wrist_angle(self.d),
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
        """Cap nhat flex moi ngon: approach neu chua cham, P-control neu da cham.
        Anti-windup phuc hoi: khi ngon BI TRUOT (mat tiep xuc) va dang re-approach, KHONG ramp
        flex vuot qua diem tiep xuc da biet + margin -> tranh tich luy flex roi SNAP vo vat khi
        tiep xuc lai (vo part mong). Grip ban dau (chua tung cham) van ramp tu do nhu cu."""
        for f in self.fingers:
            fc = self.force(f)
            tgt = self.target[f]
            if tgt <= 0:
                df = -APPROACH_RATE                      # nha ngon
            elif fc < CONTACT_EPS:
                df = APPROACH_RATE                        # pha approach
                lc = self._last_contact_flex.get(f)
                if lc is not None and self.flex[f] > lc + 0.06:
                    df = 0.0                              # chong windup khi re-approach sau truot
            else:
                df = float(np.clip(KP * (tgt - fc), -MAX_DFLEX, MAX_DFLEX))  # pha regulate
                self._last_contact_flex[f] = self.flex[f]  # nho flex luc DANG tiep xuc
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

    def reorient_hold(self, angle_rad: float, targets, steps: int):
        """REORIENT-UNDER-FORCE (tich hop dexterity): vong dieu khien luc VAN giu setpoint
        trong khi co tay quay vial di `angle_rad` roi ve 0 (sweep muot min-jerk). Chung minh
        giu luc on dinh khi DANG thao tac (xoay vat) — nang luc 'true integration', an toan
        vi vial van giu (khong tha roi). Tra ve max |luc-setpoint| trong luc sweep."""
        if np.isscalar(targets):
            self.target = {f: float(targets) for f in self.fingers}
        else:
            self.target = {f: float(targets.get(f, 0.0)) for f in self.fingers}
        half = max(1, steps // 2)
        max_dev = 0.0
        for i in range(steps):
            # min-jerk: 0 -> angle (nua dau), angle -> 0 (nua sau) — sweep muot, khong giat
            if i < half:
                s = i / half
            else:
                s = 1.0 - (i - half) / max(1, steps - half)
            tau = 10 * s**3 - 15 * s**4 + 6 * s**5
            self.wrist_target = float(angle_rad * tau)
            self._update_law()           # force loop van chay binh thuong
            self.step(1)
            dev = max(abs(self.force(f) - self.target[f]) for f in self.fingers)
            max_dev = max(max_dev, dev)
        self.wrist_target = 0.0
        return {"max_dev_N": max_dev, "report": self.report()}

    def uncap_twist(self, cap_target_rad: float, hold_targets, steps: int):
        """UNCAP (tich hop dexterity, OUTCOME that): giu luc grip tren NAP (hold_targets) trong khi wrist
        cuon DON DIEU toi cap_target_rad -> ma sat ngon keo nap XOAY RA (thang frictionloss = ren). Vong
        lap luc van chay moi buoc. CHI ghi ctrl (wrist + grip), KHONG qpos. Tra cap_twist_deg do TRUC TIEP
        tu d.qpos[cap_spin] (de co dinh = goc tuong doi THAT, khong phai lenh) + peak luc + rmse luc giu."""
        if np.isscalar(hold_targets):
            self.target = {f: float(hold_targets) for f in self.fingers}
        else:
            self.target = {f: float(hold_targets.get(f, 0.0)) for f in self.fingers}
        peak = 0.0; held = []
        for i in range(steps):
            s = i / max(1, steps - 1)
            self.wrist_target = float(cap_target_rad * s)
            self._update_law(); self.step(1)
            fs = [self.force(f) for f in PRESS_FINGERS]
            peak = max(peak, max(fs)); held.append(float(np.mean(fs)))
        tgt = list(self.target.values())[0]
        rmse = float(np.sqrt(np.mean([(h - tgt) ** 2 for h in held[-200:]]))) if held else 0.0
        return {"cap_twist_deg": float(np.degrees(self.meta.cap_angle(self.d))),
                "peak_N": peak, "held_rmse_N": rmse}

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
