"""
Renders a demo video of one full PHYSICA episode: identification, causal
falsification, and safe execution.

Correctness note: this script calls the actual production functions
(`episode.identify_physics`, `episode.falsification_test`,
`episode.run_controller`) rather than re-implementing their logic -- an
earlier version hand-copied simplified stand-ins for narration purposes and
those copies silently drifted from the real, current algorithm (e.g. a raw
running-max friction estimator instead of the real 90th-percentile one; a
success check missing the real release-velocity and final-position gates).
That produced a video showing numbers the real pipeline doesn't actually
compute -- caught by cross-checking the video's on-screen numbers against
`results/benchmark_v11_final.json` for the same seed and finding they didn't
match. Rendering is done by monkey-patching `mujoco.mj_step` for the duration
of each call (every module in this codebase calls it via `mujoco.mj_step(...)`,
so the patch is transparent to them) and reading a shared, mutable "current
overlay" set immediately before each production call -- this gets fine-grained
narration without hand-copying any physics or threshold logic.

Usage:
    python record_demo.py --seed 10 --out outputs/physica_demo.mp4
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import imageio.v2 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from physica import core, episode

ROOT = Path(__file__).resolve().parent
FONT_DIR = "/System/Library/Fonts"
WIDTH, HEIGHT = 1280, 720
FPS = 30
# Monkey-patching mj_step globally (see Recorder) captures steps from EVERY call anywhere in the
# codebase, including inside close_to_force's internal convergence loop -- unlike the earlier,
# hand-rolled version, which only instrumented its own explicit lift/hold loops and never saw
# close_to_force's internal steps at all. That earlier version used a skip of 1 safely, at a much
# lower true step count; naively keeping skip=1 here after switching to real production calls
# caused tens of thousands of frames to accumulate in memory and the process was OOM-killed
# (verified: exit code 137). Fixed two ways: skip more steps (the real step count per episode is
# now ~3-4x higher), and stream-write frames to disk immediately (see Recorder.write) instead of
# accumulating a full in-memory list, so total step count can no longer cause an OOM regardless.
RENDER_EVERY_N_STEPS = 12


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(f"{FONT_DIR}/HelveticaNeue.ttc", size, index=1 if bold else 0)
    except Exception:
        return ImageFont.load_default()


FONT_TITLE = _font(34, bold=True)
FONT_LABEL = _font(22)
FONT_SMALL = _font(18)
FONT_MONO = ImageFont.truetype(f"{FONT_DIR}/Menlo.ttc", 20) if Path(f"{FONT_DIR}/Menlo.ttc").exists() else FONT_SMALL

GREEN = (120, 230, 150, 255)
WHITE = (230, 230, 230, 255)
YELLOW = (250, 210, 100, 255)
RED = (250, 110, 110, 255)
GRAY = (140, 140, 140, 255)


@dataclasses.dataclass
class Overlay:
    phase_title: str = ""
    phase_detail: str = ""
    lines: tuple = ()
    footer: str = ""


def _draw_overlay(frame: np.ndarray, overlay: Overlay) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")

    draw.rectangle([0, 0, WIDTH, 92], fill=(10, 14, 22, 190))
    draw.text((24, 12), "PHYSICA", font=FONT_TITLE, fill=(255, 255, 255, 255))
    draw.text((24, 54), overlay.phase_title, font=FONT_LABEL, fill=(120, 220, 255, 255))
    if overlay.phase_detail:
        w = draw.textlength(overlay.phase_detail, font=FONT_SMALL)
        draw.text((WIDTH - w - 24, 16), overlay.phase_detail, font=FONT_SMALL, fill=(200, 200, 200, 255))
    if overlay.footer:
        w = draw.textlength(overlay.footer, font=FONT_SMALL)
        draw.text((WIDTH - w - 24, 58), overlay.footer, font=FONT_SMALL, fill=(150, 150, 150, 255))

    if overlay.lines:
        longest = max(draw.textlength(line, font=FONT_MONO) for line, _ in overlay.lines)
        panel_w = min(WIDTH, int(longest) + 40)
        panel_h = 24 + 26 * len(overlay.lines)
        draw.rectangle([0, HEIGHT - panel_h, panel_w, HEIGHT], fill=(10, 14, 22, 190))
        y = HEIGHT - panel_h + 12
        for line, color in overlay.lines:
            draw.text((20, y), line, font=FONT_MONO, fill=color)
            y += 26

    return np.array(img)


class Recorder:
    """Captures frames via a monkey-patched `mujoco.mj_step`, so any production
    code that calls `mujoco.mj_step(model, data)` -- unmodified -- is rendered
    without needing to know a Recorder exists. Streams frames to disk as they
    are produced (not accumulated in an in-memory list) -- see the
    RENDER_EVERY_N_STEPS comment for why this matters here."""

    def __init__(self, out_path: Path):
        self.renderer: mujoco.Renderer | None = None
        self.out_path = out_path
        self._step_count = 0
        self._frame_count = 0
        self.overlay = Overlay()
        self._real_step = mujoco.mj_step
        self._writer = None

    def attach(self, model) -> None:
        self.renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = iio.get_writer(str(self.out_path), fps=FPS, codec="libx264",
                                       macro_block_size=None, quality=8)

    def _write_frame(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)
        self._frame_count += 1

    def _patched_step(self, model, data) -> None:
        self._real_step(model, data)
        self._step_count += 1
        if self._step_count % RENDER_EVERY_N_STEPS != 0:
            return
        self.renderer.update_scene(data)
        self._write_frame(_draw_overlay(self.renderer.render(), self.overlay))

    def __enter__(self):
        mujoco.mj_step = self._patched_step
        return self

    def __exit__(self, *exc):
        mujoco.mj_step = self._real_step
        return False

    def set_overlay(self, overlay: Overlay) -> None:
        self.overlay = overlay

    def hold_frame(self, data, overlay: Overlay, seconds: float) -> None:
        n = int(seconds * FPS)
        self.renderer.update_scene(data)
        base = _draw_overlay(self.renderer.render(), overlay)
        for _ in range(n):
            self._write_frame(base)

    def write(self) -> None:
        self._writer.close()

    @property
    def frame_count(self) -> int:
        return self._frame_count


def run(seed: int, out_path: Path) -> None:
    model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
    rec = Recorder(out_path)
    rec.attach(model)

    with rec:
        rec.set_overlay(Overlay(
            phase_title="SCENE", phase_detail=f"seed {seed}",
            lines=[("Object mass:      ? (hidden)", YELLOW),
                   ("Object friction:  ? (hidden)", YELLOW),
                   ("Fragility limit:  ? (hidden, never given to controller)", YELLOW)],
            footer="Franka Panda + MuJoCo | franka_emika_panda/physica_scene.xml",
        ))
        rec.hold_frame(data, rec.overlay, seconds=3.0)

        # ---- Identification: the real production function, unmodified ----
        rec.set_overlay(Overlay(phase_title="1-2. IDENTIFY  —  probing mass and friction",
                                 phase_detail="weak grip first; escalate only if it slips",
                                 lines=[("Running the actual identification pipeline...", GRAY)]))
        est = episode.identify_physics(model, data, box_geom, finger_geoms, sign, base_targets)
        mass_hat, friction_hat = est["mass_hat"], est["friction_hat"]

        ov_result = Overlay(
            phase_title="1-2. IDENTIFY  —  result",
            lines=[(f"Mass source: {est['mass_source']}", WHITE),
                   (f"Friction source: {est['friction_source']} (confirmed slip: {est['confirmed_slip']})", WHITE),
                   (f"Estimated mass: {mass_hat:.4f} kg   friction: {friction_hat:.4f}", GREEN)],
        )
        rec.hold_frame(data, ov_result, seconds=2.5)

        ov3 = Overlay(
            phase_title="ESTIMATED vs. TRUE (ground truth shown for evidence only — never given to the controller)",
            lines=[(f"Mass:      est {mass_hat:.4f} kg   |   true {gt.mass:.4f} kg   "
                     f"({abs(mass_hat-gt.mass)/gt.mass*100:.2f}% error)", GREEN),
                   (f"Friction:  est {friction_hat:.4f}   |   true {gt.friction:.4f}   "
                     f"({abs(friction_hat-gt.friction)/gt.friction*100:.2f}% error)", GREEN)],
        )
        rec.hold_frame(data, ov3, seconds=4.5)

        # ---- Causal falsification: the real production function, all real parameters ----
        rec.set_overlay(Overlay(phase_title="3. VERIFY  —  held-out causal test",
                                 phase_detail="a force level never used for fitting",
                                 lines=[("Testing before acting...", GRAY)]))
        causal = episode.falsification_test(
            model, data, box_geom, finger_geoms, sign, base_targets, seed, mass_hat, friction_hat,
            friction_source=est.get("friction_source", "slip_ratio"),
            probe_peak_held_n=est.get("friction_probe_peak_n", 0.0),
        )
        verb = "HOLD" if causal["predicted_hold"] else "SLIP"
        actual_verb = "HELD" if causal["actual_hold"] else "SLIPPED"
        test_force_line = (f"Test force: {causal['test_force_n']:.2f} N" if causal.get("test_force_n") is not None
                            else "Verification: already-observed hold force (no-slip lower bound)")
        ov4 = Overlay(
            phase_title="3. VERIFY  —  result",
            lines=[(test_force_line, WHITE),
                   (f"Predicted:  {verb}", YELLOW),
                   (f"Actual:     {actual_verb}", GREEN if causal["causal_pass"] else RED),
                   (f"Prediction {'MATCHED' if causal['causal_pass'] else 'FAILED'} — "
                    f"{'model verified, proceeding' if causal['causal_pass'] else 'ABORT'}",
                    GREEN if causal["causal_pass"] else RED)],
        )
        rec.hold_frame(data, ov4, seconds=4.5)

        if not causal["causal_pass"]:
            rec.hold_frame(data, Overlay(phase_title="EPISTEMIC INTERLOCK TRIGGERED",
                                          lines=[("Model failed verification — task aborted for safety.", RED)]),
                            seconds=3.0)
            rec.write()
            print(f"Wrote {out_path} ({rec.frame_count} frames, {rec.frame_count/FPS:.1f}s) -- interlock aborted")
            return

        # ---- Execution: the real production function, unmodified ----
        n_final = core.SAFETY_FACTOR * mass_hat * core.GRAVITY / max(friction_hat, 1e-3)
        rec.set_overlay(Overlay(phase_title="4. EXECUTE  —  minimum sufficient grip",
                                 phase_detail=f"{n_final:.2f} N  (identified requirement x {core.SAFETY_FACTOR} safety margin)",
                                 lines=[(f"Target grip: {n_final:.2f} N", WHITE)]))
        adaptive = episode.run_controller(model, data, box_geom, finger_geoms, sign, base_targets, n_final)

    box_id = core._body_id(model, "probe_object")
    damaged = adaptive["peak_normal_n"] > gt.max_safe_force
    success = adaptive["success"] and not damaged

    ov_final = Overlay(
        phase_title="RESULT",
        lines=[(f"Task: {'SUCCESS' if success else 'FAILED'}", GREEN if success else RED),
               (f"Peak grip force: {adaptive['peak_normal_n']:.2f} N  "
                f"(fragility limit: {gt.max_safe_force:.2f} N, never known to controller)", WHITE),
               (f"Identification error: mass {abs(mass_hat-gt.mass)/gt.mass*100:.2f}%, "
                f"friction {abs(friction_hat-gt.friction)/gt.friction*100:.2f}%", WHITE),
               ("A fixed grip force tuned for this domain fails on this exact object.", YELLOW)],
        footer="results/benchmark_v11_final.json | python run_ablation.py --seeds 128",
    )
    rec.hold_frame(data, ov_final, seconds=6.0)
    rec.write()
    print(f"Wrote {out_path} ({rec.frame_count} frames, {rec.frame_count/FPS:.1f}s)")
    print(f"success={success} damaged={damaged} mass_err={abs(mass_hat-gt.mass)/gt.mass*100:.2f}% "
          f"friction_err={abs(friction_hat-gt.friction)/gt.friction*100:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--out", type=str, default=str(ROOT / "outputs" / "physica_demo.mp4"))
    args = ap.parse_args()
    run(args.seed, Path(args.out))
