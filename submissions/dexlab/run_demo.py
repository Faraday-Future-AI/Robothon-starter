#!/usr/bin/env python3
"""DexLab — closed-loop in-hand reorientation demo (Robothon 2026).

Loads the LEAP-hand scene, runs the grasp -> reorient -> hold controller, renders
an annotated MP4, and writes a metrics/trajectory JSON. Everything is deterministic
and driven by sensed object pose + contact forces (no scripted joint playback).

    python run_demo.py                  # default: reorient +10deg, hold vs perturbation
    python run_demo.py --target-yaw 12 --no-perturb
    python run_demo.py --check          # fast headless check, no video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import imageio.v3 as iio
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dexlab.controller import Config, Controller, Phase  # noqa: E402
from dexlab.hand import HandModel  # noqa: E402
from dexlab.render import Camera, HudInfo, draw_hud  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


def run(cfg: Config, *, render: bool, fps: int, width: int, height: int):
    hand = HandModel.load()
    model = hand.model
    data = mujoco.MjData(model)
    ctl = Controller(hand, cfg)
    ctl.reset(data)

    cam = Camera().to_mjv()
    renderer = mujoco.Renderer(model, height, width) if render else None
    frames: list[np.ndarray] = []
    steps_per_frame = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    min_z_after_grasp = 1.0
    reorient_start_t = None
    reorient_end_t = None
    reorient_end_err = None          # yaw error the instant reorientation finishes
    hold_ref_yaw = None
    hold_yaw_min = None              # yaw range during HOLD -> drift (stability)
    hold_yaw_max = None
    step = 0
    max_steps = (cfg.settle_steps + cfg.grasp_steps + cfg.reorient_steps
                 + cfg.hold_steps + 200)

    while not ctl.done and step < max_steps:
        prev_phase = ctl.phase
        ctl.step(data)
        log = ctl.log[-1]

        if ctl.phase is Phase.REORIENT and reorient_start_t is None:
            reorient_start_t = log.t
        if prev_phase is Phase.REORIENT and ctl.phase is not Phase.REORIENT:
            reorient_end_t = log.t
            reorient_end_err = log.yaw_err_deg
        if ctl.phase is Phase.HOLD:
            hold_yaw_min = log.yaw_deg if hold_yaw_min is None else min(hold_yaw_min, log.yaw_deg)
            hold_yaw_max = log.yaw_deg if hold_yaw_max is None else max(hold_yaw_max, log.yaw_deg)
        if ctl.phase in (Phase.REORIENT, Phase.HOLD):
            min_z_after_grasp = min(min_z_after_grasp, log.obj_z)

        if render and step % steps_per_frame == 0:
            renderer.update_scene(data, camera=cam)
            frame = renderer.render().copy()
            success = (reorient_end_err is not None
                       and abs(reorient_end_err) < cfg.yaw_tol_deg
                       and ctl.phase in (Phase.HOLD, Phase.DONE))
            frames.append(draw_hud(frame, HudInfo(
                phase=log.phase, t=log.t, target_yaw=cfg.target_yaw_deg,
                yaw=log.yaw_deg, yaw_err=log.yaw_err_deg, obj_z=log.obj_z,
                contacts=log.contacts, n_contact=log.n_contact, success=success,
                perturbing=ctl.perturbing, perturb_force=cfg.perturb_force)))
        step += 1

    if renderer is not None:
        renderer.close()

    final = ctl.log[-1]
    object_retained = min_z_after_grasp > 0.10  # never dropped toward the floor
    reached = reorient_end_err is not None and abs(reorient_end_err) < cfg.yaw_tol_deg
    hold_drift = (round(hold_yaw_max - hold_yaw_min, 2)
                  if hold_yaw_min is not None else None)
    stable_hold = hold_drift is not None and hold_drift < 5.0
    reorient_time = (round(reorient_end_t - reorient_start_t, 2)
                     if reorient_start_t and reorient_end_t else None)

    metrics = {
        "project": "DexLab — Closed-Loop Dexterous Grasping & Grip Stabilization",
        "robot": "LEAP Hand (16-DoF dexterous hand)",
        "task": ("Grasp a free sphere resting in the palm using contact feedback, "
                 "reorient it in-hand about the vertical axis to a commanded yaw via "
                 "operational-space (Jacobian) fingertip control, then hold it "
                 "against a lateral perturbation."),
        "control": "closed-loop (object-pose + contact-force feedback); no scripted joint playback",
        "target_yaw_deg": cfg.target_yaw_deg,
        "achieved_yaw_deg": round(cfg.target_yaw_deg - reorient_end_err, 2)
        if reorient_end_err is not None else final.yaw_deg,
        "reorient_final_error_deg": reorient_end_err,
        "yaw_tolerance_deg": cfg.yaw_tol_deg,
        "reorient_reached": bool(reached),
        "reorient_time_s": reorient_time,
        "grasp_fingers": ctl.grasp_fingers,
        "min_object_height_cm": round(min_z_after_grasp * 100, 2),
        "object_retained": object_retained,
        "perturbation_test": cfg.perturb,
        "perturbation_force_N": cfg.perturb_force if cfg.perturb else None,
        "hold_drift_deg": hold_drift,
        "stable_hold": bool(stable_hold),
        "success": bool(reached and object_retained and stable_hold),
        "duration_s": round(final.t, 2),
        "sim_steps": step,
        "timestep_s": float(model.opt.timestep),
    }
    # downsampled trajectory for inspection
    sample = ctl.log[:: max(1, len(ctl.log) // 120)]
    metrics["trajectory"] = [
        {"t": s.t, "phase": s.phase, "yaw_deg": s.yaw_deg,
         "yaw_err_deg": s.yaw_err_deg, "obj_z": s.obj_z,
         "n_contact": s.n_contact, "contacts": s.contacts}
        for s in sample
    ]
    return metrics, frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target-yaw", type=float, default=10.0,
                   help="commanded reorientation about the vertical axis (deg)")
    p.add_argument("--no-perturb", action="store_true",
                   help="skip the lateral-shove grip-stability test during HOLD")
    p.add_argument("--output", type=Path, default=OUT_DIR / "dexlab_reorient.mp4")
    p.add_argument("--metrics", type=Path, default=OUT_DIR / "dexlab_metrics.json")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--check", action="store_true",
                   help="headless correctness check (no video render)")
    args = p.parse_args()

    cfg = Config(target_yaw_deg=args.target_yaw, perturb=not args.no_perturb)
    metrics, frames = run(cfg, render=not args.check,
                          fps=args.fps, width=args.width, height=args.height)

    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    if not args.check and frames:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            iio.imwrite(args.output, np.asarray(frames), fps=args.fps, codec="libx264")
            metrics["video"] = str(args.output)
        except Exception as exc:  # pragma: no cover - codec fallback
            fallback = args.output.with_suffix(".gif")
            iio.imwrite(fallback, np.asarray(frames), fps=args.fps)
            metrics["video"] = str(fallback)
            metrics["video_fallback_reason"] = str(exc)

    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "trajectory"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
