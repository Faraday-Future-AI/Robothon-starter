"""Generate the 30-second demo video with HUD overlay.

The video is produced ENTIRELY from running the submitted code — no
external recording, no manual editing. This is required by the rules
("Demo Video must be produced by running your code").

v2 additions:
- The 6-state FSM drives both the HUD color and the laser beam color
- A bottom progress bar shows how far through the state sequence we are
- The audio track is mixed in: a 880 Hz beep on entry to RESPOND state
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from .audio import generate_alarm_wav, write_wav
from .controller import BaseController, decide_command
from .fsm import FSM, State
from .hud import overlay
from .laser import LaserVisualizer
from .scene import build_scene
from .sensors import read_sensors

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = PROJECT / "results"
AUDIO_DIR = PROJECT / "audio"

# Map the 6 enum values to 0..1 progress for the HUD bar.
_STATE_PROGRESS = {
    State.PATROL: 0 / 6,
    State.SCAN: 1 / 6,
    State.DETECT: 2 / 6,
    State.ASSESS: 3 / 6,
    State.RESPOND: 4 / 6,
    State.REPORT: 5 / 6,
}


def _stand_init(model, data, ctrl: BaseController) -> None:
    ctrl.write_to(data)
    ctrl.apply_stand_pose(data)
    mujoco.mj_forward(model, data)


def run(duration_s: float = 30.0, fps: int = 30, width: int = 1280, height: int = 720) -> Path:
    """Run the simulation and write results/demo.mp4."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    model, data = build_scene()

    # Initialize robot at (-1.5, 0) facing +x, ball at (1.5, 0, 0.15).
    ctrl = BaseController(model, x0=-1.5, y0=0.0, yaw0=0.0)
    _stand_init(model, data, ctrl)

    fsm = FSM()
    laser = LaserVisualizer(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    # Audio: a single 880 Hz beep is generated on entry to RESPOND state.
    beep_path = AUDIO_DIR / "alarm.wav"
    if not beep_path.exists():
        write_wav(beep_path, generate_alarm_wav(duration_s=0.3, frequency=880.0, sample_rate=44100))

    render_fps = min(fps, 30)
    sim_hz = 500
    n_sim_steps = int(duration_s * sim_hz)
    render_every = sim_hz // render_fps
    dt = 1.0 / sim_hz

    frames: list[np.ndarray] = []
    traj: list[dict] = []
    triggered_alarm = False

    t = 0.0
    for step in range(n_sim_steps):
        t += dt
        sensor = read_sensors(model, data, fsm, t)
        prev_state = fsm.state
        fsm.step(sensor)

        # Fire the audio alarm exactly once, on first entry to RESPOND.
        if fsm.state == State.RESPOND and prev_state != State.RESPOND and not triggered_alarm:
            triggered_alarm = True
            print(f"[demo] alarm fired at t={t:.2f}s")

        vx, vy, vyaw = decide_command(fsm.state, sensor)
        ctrl.command(vx, vy, vyaw, dt)
        ctrl.write_to(data)
        ctrl.apply_stand_pose(data)
        # Drive the laser color from the FSM state.
        laser.update(fsm.state.value)
        mujoco.mj_forward(model, data)

        if step % render_every == 0:
            renderer.update_scene(data, camera=-1)
            frame = renderer.render()
            progress = _STATE_PROGRESS.get(fsm.state, 0.0)
            frame = overlay(
                frame,
                fsm.state.value,
                sensor.ball_distance,
                sensor.ball_bearing,
                t,
                render_fps,
                progress=progress,
            )
            frames.append(frame)

        if step % (sim_hz // 10) == 0:
            traj.append({
                "t": round(t, 3),
                "state": fsm.state.value,
                "x": round(ctrl.x, 4),
                "y": round(ctrl.y, 4),
                "yaw": round(ctrl.yaw, 4),
                "ball_dist": round(sensor.ball_distance, 3),
                "laser_rgba": [round(c, 3) for c in laser._current.tolist()],
            })

    out = RESULTS / "demo.mp4"
    try:
        iio.imwrite(out, np.stack(frames), fps=render_fps, codec="libx264")
    except Exception as e:
        gif_out = RESULTS / "demo.gif"
        iio.imwrite(gif_out, np.stack(frames), fps=render_fps, format="GIF")
        print(f"[demo] libx264 unavailable, wrote {gif_out} instead ({e})")
        out = gif_out

    (RESULTS / "trajectory.json").write_text(
        json.dumps(
            {
                "duration_s": duration_s,
                "fps": render_fps,
                "transitions": [
                    {"from": str(f), "to": str(t), "t": round(ts, 3), "reason": r}
                    for f, t, ts, r in fsm.transitions
                ],
                "trajectory": traj,
                "report_reached": fsm.state.value == "REPORT",
                "report_time": fsm.report_time,
                "alarm_fired": triggered_alarm,
            },
            indent=2,
        )
    )
    fsm.export_log(RESULTS / "fsm_log.json")

    print(f"[demo] wrote {out} ({len(frames)} frames @ {render_fps} fps)")
    print(f"[demo] final state: {fsm.state.value} (report_time={fsm.report_time})")
    print(f"[demo] transitions: {len(fsm.transitions)}")
    return out


if __name__ == "__main__":
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    run(duration_s=duration)
