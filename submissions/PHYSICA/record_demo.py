"""
Renders a demo video of PHYSICA in two episodes: (1) one full episode end to
end -- identification, causal falsification, safe execution -- on a real,
uncorrupted model, and (2) a fault-injection episode where the identified
model is deliberately corrupted afterward (same mechanism as
verify_interlock.py) so the causal falsification test fails and the epistemic
interlock visibly blocks execution before any lift is attempted. Episode 1
alone never exercises that abort branch (identification is accurate on every
evaluated seed), so without episode 2 the interlock's actual blocking
behavior is asserted but never shown.

Correctness note: this script calls the actual production functions
(`episode.identify_physics`, `episode.falsification_test`,
`episode.run_controller`) rather than re-implementing their logic -- an
earlier version hand-copied simplified stand-ins for narration purposes and
those copies silently drifted from the real, current algorithm (e.g. a raw
running-max friction estimator instead of the real 90th-percentile one; a
success check missing the real release-velocity and final-position gates).
That produced a video showing numbers the real pipeline doesn't actually
compute -- caught by cross-checking the video's on-screen numbers against
results/benchmark.json for the same seed and finding they didn't match.
Rendering is done by monkey-patching `mujoco.mj_step` for the duration of
each call (every module in this codebase calls it via `mujoco.mj_step(...)`,
so the patch is transparent to them) and reading a shared, mutable "current
overlay" set immediately before each production call -- this gets
fine-grained narration without hand-copying any physics or threshold logic.

Usage:
    python record_demo.py --seed 10 --corrupt-seed 21 --out outputs/physica_demo.mp4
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

# Same four corruption cases verify_interlock.py uses to prove fail-closed behavior over many
# seeds; the demo shows one of them concretely instead of only citing the aggregate result.
CORRUPTION_CASES = [
    ("mass underestimated 5x", lambda m, f: (m / 5.0, f)),
    ("mass overestimated 5x", lambda m, f: (m * 5.0, f)),
    ("friction overestimated 4x", lambda m, f: (m, f * 4.0)),
    ("friction underestimated 4x", lambda m, f: (m, f / 4.0)),
]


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
    RENDER_EVERY_N_STEPS comment for why this matters here. The video writer
    and the MuJoCo renderer have independent lifecycles (`open_writer` /
    `set_model`) so one continuous output file can span multiple episodes,
    each with its own fresh `model`/`data` from `episode._new_sim`."""

    def __init__(self):
        self.renderer: mujoco.Renderer | None = None
        self._model = None
        self._step_count = 0
        self._frame_count = 0
        self.overlay = Overlay()
        self._real_step = mujoco.mj_step
        self._writer = None

    def open_writer(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = iio.get_writer(str(out_path), fps=FPS, codec="libx264",
                                       macro_block_size=None, quality=8)

    def set_model(self, model) -> None:
        self.renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
        self._model = model

    def _write_frame(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)
        self._frame_count += 1

    def _patched_step(self, model, data) -> None:
        self._real_step(model, data)
        if self.renderer is None or model is not self._model:
            # _new_sim's internal settling steps run before set_model() attaches a renderer for
            # that episode's fresh model (and episode 2 calls _new_sim a second time, for its own
            # fresh falsification-test sim, while the renderer is still bound to the first model)
            # -- nothing rendering-compatible to capture yet in either case, just step through.
            return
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


def run_episode_1_success(rec: Recorder, seed: int) -> None:
    """Full episode on a real, uncorrupted model: identify, verify, execute."""
    model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
    rec.set_model(model)

    rec.set_overlay(Overlay(
        phase_title=f"EPISODE 1 / 2  —  SCENE", phase_detail=f"seed {seed}",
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
        print(f"Episode 1: interlock aborted unexpectedly on seed {seed} "
              f"(this episode is meant to demonstrate the success path; try a different --seed)")
        return

    # ---- Execution: the real production function, unmodified ----
    n_final = core.SAFETY_FACTOR * mass_hat * core.GRAVITY / max(friction_hat, 1e-3)
    rec.set_overlay(Overlay(phase_title="4. EXECUTE  —  minimum sufficient grip",
                             phase_detail=f"{n_final:.2f} N  (identified requirement x {core.SAFETY_FACTOR} safety margin)",
                             lines=[(f"Target grip: {n_final:.2f} N", WHITE)]))
    with core.RawPeakTracker() as raw:
        adaptive = episode.run_controller(model, data, box_geom, finger_geoms, sign, base_targets, n_final)

    # Damage evidence uses the raw (unclipped) peak, matching run_episode -- see
    # core.RawPeakTracker's docstring.
    damaged = raw.peak_normal_raw_n > gt.max_safe_force
    success = adaptive["success"] and not damaged

    ov_final = Overlay(
        phase_title="EPISODE 1 RESULT",
        lines=[(f"Task: {'SUCCESS' if success else 'FAILED'}", GREEN if success else RED),
               (f"Peak grip force: {raw.peak_normal_raw_n:.2f} N  "
                f"(fragility limit: {gt.max_safe_force:.2f} N, never known to controller)", WHITE),
               (f"Identification error: mass {abs(mass_hat-gt.mass)/gt.mass*100:.2f}%, "
                f"friction {abs(friction_hat-gt.friction)/gt.friction*100:.2f}%", WHITE),
               ("A fixed grip force tuned for this domain fails on this exact object.", YELLOW)],
        footer="results/benchmark.json | python run_ablation.py --seeds 128",
    )
    rec.hold_frame(data, ov_final, seconds=6.0)
    print(f"Episode 1: success={success} damaged={damaged} "
          f"mass_err={abs(mass_hat-gt.mass)/gt.mass*100:.2f}% "
          f"friction_err={abs(friction_hat-gt.friction)/gt.friction*100:.2f}%")


def run_episode_2_interlock_abort(rec: Recorder, seed: int, case_index: int) -> None:
    """Fault-injection episode: identify normally, then deliberately corrupt the
    result exactly as verify_interlock.py does, and show the interlock catch it
    before any lift is attempted. Uses the real, unmodified falsification_test."""
    model, data, gt, sign, box_geom, finger_geoms, base_targets = episode._new_sim(seed)
    rec.set_model(model)

    rec.set_overlay(Overlay(
        phase_title="EPISODE 2 / 2  —  FAULT INJECTION", phase_detail=f"seed {seed}",
        lines=[("What happens if the identified model is simply wrong?", YELLOW),
               ("Same real falsification test as Episode 1 — nothing about it changes.", YELLOW)],
        footer="see verify_interlock.py for the 16-seed aggregate version of this check",
    ))
    rec.hold_frame(data, rec.overlay, seconds=3.0)

    rec.set_overlay(Overlay(phase_title="1-2. IDENTIFY  —  probing mass and friction",
                             phase_detail="same real identification pipeline as Episode 1",
                             lines=[("Running the actual identification pipeline...", GRAY)]))
    est = episode.identify_physics(model, data, box_geom, finger_geoms, sign, base_targets)

    case_name, corrupt = CORRUPTION_CASES[case_index % len(CORRUPTION_CASES)]
    bad_mass, bad_friction = corrupt(est["mass_hat"], est["friction_hat"])

    ov_corrupt = Overlay(
        phase_title="DELIBERATE FAULT INJECTION",
        lines=[(f"Real identification: mass {est['mass_hat']:.4f} kg, friction {est['friction_hat']:.4f}", WHITE),
               (f"Corrupting the model for this demo only: {case_name}", RED),
               (f"Corrupted model handed to the controller: mass {bad_mass:.4f} kg, friction {bad_friction:.4f}", RED),
               ("This is not something identify_physics would ever produce — we're breaking it on", GRAY),
               ("purpose to test whether the interlock actually blocks a bad model.", GRAY)],
    )
    rec.hold_frame(data, ov_corrupt, seconds=4.5)

    # Fresh sim for the falsification test itself, matching verify_interlock.py exactly: the
    # corrupted test must start from the same clean object state the real test would, not
    # wherever identify_physics left the object.
    model2, data2, gt2, sign2, box_geom2, finger_geoms2, base_targets2 = episode._new_sim(seed)
    rec.set_model(model2)
    rec.set_overlay(Overlay(phase_title="3. VERIFY  —  held-out causal test",
                             phase_detail="testing the CORRUPTED model, not the real one",
                             lines=[("Testing before acting...", GRAY)]))
    causal = episode.falsification_test(
        model2, data2, box_geom2, finger_geoms2, sign2, base_targets2, seed, bad_mass, bad_friction,
        friction_source=est.get("friction_source", "slip_ratio"),
        probe_peak_held_n=est.get("friction_probe_peak_n", 0.0),
    )
    verb = "HOLD" if causal["predicted_hold"] else "SLIP"
    actual_verb = "HELD" if causal["actual_hold"] else "SLIPPED"
    ov_verify = Overlay(
        phase_title="3. VERIFY  —  result (corrupted model)",
        lines=[(f"Predicted:  {verb}", YELLOW),
               (f"Actual:     {actual_verb}", GREEN if causal["causal_pass"] else RED),
               (f"Prediction {'MATCHED' if causal['causal_pass'] else 'FAILED'} — "
                f"{'model verified, proceeding' if causal['causal_pass'] else 'MODEL FALSIFIED'}",
                GREEN if causal["causal_pass"] else RED)],
    )
    rec.hold_frame(data2, ov_verify, seconds=4.0)

    if causal["causal_pass"]:
        # Extremely unlikely for a 5x/4x corruption (0/16 in the committed fault-injection run),
        # but if it ever happens for a given --seed/--corrupt-case, say so rather than silently
        # showing a false "blocked" card.
        rec.hold_frame(data2, Overlay(
            phase_title="UNEXPECTED", lines=[("Corrupted model was not caught for this seed/case.", YELLOW),
                                              ("Try a different --corrupt-seed or --corrupt-case.", YELLOW)]),
            seconds=3.0)
        print(f"Episode 2: corrupted model was NOT blocked on seed {seed}, case '{case_name}' "
              f"-- try a different --corrupt-seed/--corrupt-case")
        return

    rec.hold_frame(data2, Overlay(
        phase_title="EPISTEMIC INTERLOCK TRIGGERED",
        lines=[("MODEL FALSIFIED", RED),
               ("EXECUTION BLOCKED — the robot does not proceed to the final lift.", RED),
               ("The corrupted model was never applied to the real controller.", WHITE)],
    ), seconds=4.5)
    print(f"Episode 2: interlock correctly blocked corrupted model on seed {seed}, case '{case_name}'")


def run(seed: int, corrupt_seed: int, corrupt_case: int, out_path: Path) -> None:
    # Force the one-time global mu calibration (~24 seeds of its own simulation, see
    # get_mu_calibration's docstring) to run and cache *before* mj_step gets monkey-patched below.
    # Otherwise identify_physics's first call triggers it lazily from inside the patched region,
    # and its unrelated calibration-seed steps get walked into the same guarded path as the real
    # episode -- run_ablation.py pre-warms this for the identical reason (separating one-time
    # setup cost from what's actually being measured/rendered).
    episode.get_mu_calibration()

    rec = Recorder()
    rec.open_writer(out_path)
    with rec:
        run_episode_1_success(rec, seed)
        run_episode_2_interlock_abort(rec, corrupt_seed, corrupt_case)
    rec.write()
    print(f"Wrote {out_path} ({rec.frame_count} frames, {rec.frame_count/FPS:.1f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10, help="seed for the successful episode 1")
    ap.add_argument("--corrupt-seed", type=int, default=21, help="seed for the fault-injection episode 2")
    ap.add_argument("--corrupt-case", type=int, default=0, help="index into CORRUPTION_CASES for episode 2")
    ap.add_argument("--out", type=str, default=str(ROOT / "outputs" / "physica_demo.mp4"))
    args = ap.parse_args()
    run(args.seed, args.corrupt_seed, args.corrupt_case, Path(args.out))
