"""Live interactive viewer for OBS screen-recording.

Opens a real-time MuJoCo window and drives the Shadow Hand reading Braille by
touch (and optionally the peg-writing reply). Decoded text + accuracy print to
the console as it goes, so the narration has something to track.

    python src/live.py --text robothon
    python src/live.py --text hello --reply h        # also show the write
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer

from braille_encoder import text_to_cells
from shadow_scene import build_hand_scene, set_reading_posture
from shadow_read import HandRig, scan_and_decode


class LiveSync:
    """Recorder hook passed into the controllers: syncs the viewer and paces
    the simulation to roughly real time so the recording looks natural."""

    def __init__(self, viewer, model, every=8, speed=1.0):
        self.viewer = viewer
        self.dt = model.opt.timestep
        self.every = every
        self.speed = speed
        self._n = 0
        self._t0 = time.time()
        self._sim_t = 0.0
        self.hud = {"input": "", "decoded": "", "phase": "", "force": 0.0}

    def __call__(self, rig):
        self._n += 1
        self._sim_t += self.dt
        if self._n % self.every:
            return
        self.viewer.sync()
        # pace to real time (scaled by speed)
        target = self._t0 + self._sim_t / self.speed
        lag = target - time.time()
        if lag > 0:
            time.sleep(lag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="robothon")
    ap.add_argument("--reply", default="", help="char to also write back")
    ap.add_argument("--speed", type=float, default=1.5,
                    help=">1 runs faster than real time")
    args = ap.parse_args()

    model, info = build_hand_scene(args.text)
    data = mujoco.MjData(model)
    set_reading_posture(model, data)

    print(f"\n  Shadow Hand reading {args.text!r} by touch — watch the window.\n")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 0.55
        viewer.cam.azimuth = 118
        viewer.cam.elevation = -26
        viewer.cam.lookat[:] = [0.03, 0.0, 0.07]
        sync = LiveSync(viewer, model, speed=args.speed)
        time.sleep(1.0)   # let OBS settle on the opening frame

        decoded, _ = scan_and_decode(model, data, info, recorder=sync)
        target = args.text.lower()
        acc = sum(a == b for a, b in zip(decoded, target)) / max(len(target), 1)
        print(f"\n  DECODED BY TOUCH: {decoded!r}  ({acc*100:.0f}% accuracy)\n")

        # hold the final frame so the recording can linger
        for _ in range(400):
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    if args.reply:
        print("  (run `python src/run.py --text ... --reply ...` for the "
              "peg-writing reply scene.)")


if __name__ == "__main__":
    main()
