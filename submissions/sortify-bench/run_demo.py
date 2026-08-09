"""Sortify-Bench: autonomous colour-sorting demo, recorder and data collector.

The script loads scene.xml, drives the 6-DoF arm with a Cartesian pick-and-place
state machine (differential IK + smooth joint ramps), verifies the outcome of
every pick, and optionally writes an MP4 of the run plus an .npz dataset episode.

Typical use
-----------
Headless run that writes the demo video and one dataset episode:
    python run_demo.py --video media/demo.mp4 --dataset data

Watch it live in the MuJoCo viewer:
    python run_demo.py --viewer --realtime

Collect three randomised episodes including wrist-camera frames:
    python run_demo.py --episodes 3 --dataset data --images
"""

from __future__ import annotations

import argparse
import json
import os
import time

import mujoco
import numpy as np

from ik import DiffIK, IKSettings

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(HERE, "scene.xml")

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
HOME_Q = np.array([0.0, 1.0, 1.0, 0.0, 1.14, 0.0])
JAW_OPEN = 0.0
JAW_CLOSE = 0.015

CUBE_HALF = 0.018
GRASP_OFFSET = 0.006      # pinch height above the cube centre when grasping
HOVER = 0.12              # hover height above a cube before descending

TASK = (
    ("cube_red_1", "red"),
    ("cube_blue_1", "blue"),
    ("cube_red_2", "red"),
    ("cube_blue_2", "blue"),
)
DROP_SITE = {"red": "bin_red_drop", "blue": "bin_blue_drop"}


def sensor(model, data, name):
    """Read a named sensor as a scalar (dim 1) or a copy of its vector."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr = int(model.sensor_adr[sid])
    dim = int(model.sensor_dim[sid])
    if dim == 1:
        return float(data.sensordata[adr])
    return data.sensordata[adr:adr + dim].copy()


class VideoHook:
    """Off-screen recorder; needs imageio and imageio-ffmpeg."""

    def __init__(self, model, path, camera="overview", fps=30, width=1280, height=720):
        import imageio.v2 as imageio

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.writer = imageio.get_writer(path, fps=fps, macro_block_size=None)
        self.camera = camera
        self.period = 1.0 / fps
        self.next_t = 0.0
        self.frames = 0
        self.path = path

    def __call__(self, model, data):
        if data.time + 1e-9 < self.next_t:
            return
        self.next_t = data.time + self.period
        self.renderer.update_scene(data, camera=self.camera)
        self.writer.append_data(self.renderer.render())
        self.frames += 1

    def close(self):
        self.writer.close()
        self.renderer.close()


class LogHook:
    """Fixed-rate recorder of proprioception, actions, contacts and stage ids."""

    def __init__(self, model, hz=50, images=False, camera="wrist_cam", res=128):
        self.period = 1.0 / hz
        self.next_t = 0.0
        self.stage = 0
        self.time, self.qpos, self.qvel, self.ctrl = [], [], [], []
        self.ee_pos, self.touch, self.stages = [], [], []
        self.images = []
        self.camera = camera
        self.renderer = mujoco.Renderer(model, height=res, width=res) if images else None
        self.pinch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")

    def __call__(self, model, data):
        if data.time + 1e-9 < self.next_t:
            return
        self.next_t = data.time + self.period
        self.time.append(data.time)
        self.qpos.append(data.qpos.copy())
        self.qvel.append(data.qvel.copy())
        self.ctrl.append(data.ctrl.copy())
        self.ee_pos.append(data.site_xpos[self.pinch].copy())
        self.touch.append([sensor(model, data, "pad_left_touch"),
                           sensor(model, data, "pad_right_touch")])
        self.stages.append(self.stage)
        if self.renderer is not None:
            self.renderer.update_scene(data, camera=self.camera)
            self.images.append(self.renderer.render())

    def save(self, path, meta):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {
            "time": np.asarray(self.time),
            "qpos": np.asarray(self.qpos),
            "qvel": np.asarray(self.qvel),
            "ctrl": np.asarray(self.ctrl),
            "ee_pos": np.asarray(self.ee_pos),
            "touch": np.asarray(self.touch),
            "stage": np.asarray(self.stages),
        }
        if self.images:
            arrays["wrist_rgb"] = np.asarray(self.images, dtype=np.uint8)
        np.savez_compressed(path, **arrays)
        with open(os.path.splitext(path)[0] + "_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        if self.renderer is not None:
            self.renderer.close()


class SortifyRobot:
    """Cartesian pick-and-place controller on top of the MuJoCo model."""

    def __init__(self, model, data, hooks=(), viewer=None, realtime=False):
        self.model = model
        self.data = data
        self.hooks = list(hooks)
        self.viewer = viewer
        self.realtime = realtime
        self.dt = model.opt.timestep
        self.ik = DiffIK(model, "pinch", ARM_JOINTS, IKSettings())
        self.jaw = JAW_OPEN
        self.stats = {"steps": 0, "ik_warnings": 0}
        self.wall_ref = time.perf_counter()

    # ---------------------------------------------------------------- low level
    def command(self, q_arm, jaw=None):
        self.data.ctrl[:6] = q_arm
        if jaw is not None:
            self.jaw = jaw
        self.data.ctrl[6:8] = self.jaw

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            self.stats["steps"] += 1
            for hook in self.hooks:
                hook(self.model, self.data)
            if self.viewer is not None:
                self.viewer.sync()
                if self.realtime:
                    lag = self.data.time - (time.perf_counter() - self.wall_ref)
                    if lag > 0:
                        time.sleep(lag)

    def home(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.command(HOME_Q, JAW_OPEN)
        mujoco.mj_forward(self.model, self.data)
        self.wall_ref = time.perf_counter()

    # ---------------------------------------------------------------- mid level
    def move_to(self, pos, yaw=0.0, jaw=None, speed=0.9, settle=0.15):
        """Servo the pinch site to a top-down Cartesian pose."""
        q_goal, residual = self.ik.solve(
            self.data, pos, DiffIK.top_down_quat(yaw), q_seed=self.data.ctrl[:6].copy()
        )
        if residual > 5e-3:
            self.stats["ik_warnings"] += 1
        q_start = self.data.ctrl[:6].copy()
        delta = q_goal - q_start
        duration = max(float(np.max(np.abs(delta))) / speed, 0.25)
        steps = max(int(duration / self.dt), 1)
        for i in range(1, steps + 1):
            s = i / steps
            s = 3.0 * s * s - 2.0 * s * s * s        # smooth start and stop
            self.command(q_start + s * delta, jaw)
            self.step()
        self.command(q_goal, jaw)
        self.step(int(settle / self.dt))
        return residual

    def set_jaw(self, target, hold=0.5):
        self.command(self.data.ctrl[:6].copy(), target)
        self.step(int(hold / self.dt))

    def grasped(self):
        left = sensor(self.model, self.data, "pad_left_touch")
        right = sensor(self.model, self.data, "pad_right_touch")
        return left > 0.5 and right > 0.5

    def in_bin(self, cube, site):
        p = self.data.body(cube).xpos
        b = self.data.site(site).xpos
        return bool(abs(p[0] - b[0]) < 0.08 and abs(p[1] - b[1]) < 0.08 and p[2] < b[2])

    # --------------------------------------------------------------- high level
    def pick_and_place(self, cube, colour):
        site = DROP_SITE[colour]
        start = self.data.body(cube).xpos.copy()
        drop = self.data.site(site).xpos.copy()

        self.move_to(start + np.array([0.0, 0.0, HOVER]), jaw=JAW_OPEN)
        self.move_to(start + np.array([0.0, 0.0, GRASP_OFFSET]), jaw=JAW_OPEN, speed=0.35)
        self.set_jaw(JAW_CLOSE)
        contact = self.grasped()
        self.move_to(start + np.array([0.0, 0.0, HOVER]), jaw=JAW_CLOSE, speed=0.5)
        lifted = bool(self.data.body(cube).xpos[2] > start[2] + 0.05)
        self.move_to(drop + np.array([0.0, 0.0, 0.03]), jaw=JAW_CLOSE, speed=0.8)
        self.set_jaw(JAW_OPEN, hold=0.45)
        self.move_to(drop + np.array([0.0, 0.0, 0.10]), jaw=JAW_OPEN)
        placed = self.in_bin(cube, site)
        return {"cube": cube, "colour": colour, "contact": bool(contact),
                "lifted": lifted, "placed": placed}


def randomise_cubes(model, data, rng, spread=0.025):
    """Jitter the cube positions and yaw so every episode differs."""
    for cube, _ in TASK:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, cube + "_free")
        adr = int(model.jnt_qposadr[jid])
        data.qpos[adr] += rng.uniform(-spread, spread)
        data.qpos[adr + 1] += rng.uniform(-spread, spread)
    mujoco.mj_forward(model, data)


def run_episode(index, args, rng):
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)

    hooks = []
    video = None
    log = None
    if args.video and index == 0:
        video = VideoHook(model, args.video, camera=args.camera, fps=args.fps)
        hooks.append(video)
    if args.dataset:
        log = LogHook(model, hz=args.log_hz, images=args.images)
        hooks.append(log)

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(model, data)

    robot = SortifyRobot(model, data, hooks, viewer=viewer, realtime=args.realtime)
    robot.home()
    if index > 0 or args.randomise:
        randomise_cubes(model, data, rng)
        robot.step(int(0.3 / model.opt.timestep))

    results = []
    try:
        for stage, (cube, colour) in enumerate(TASK, start=1):
            if log is not None:
                log.stage = stage
            results.append(robot.pick_and_place(cube, colour))
        robot.move_to(np.array([0.35, 0.0, 0.62]), jaw=JAW_OPEN)
        robot.step(int(0.5 / model.opt.timestep))
    finally:
        if viewer is not None:
            viewer.close()

    placed = sum(1 for r in results if r["placed"])
    summary = {
        "episode": index,
        "sim_time_s": round(float(data.time), 3),
        "sim_steps": robot.stats["steps"],
        "ik_warnings": robot.stats["ik_warnings"],
        "cubes_total": len(results),
        "cubes_sorted": placed,
        "success_rate": round(placed / float(len(results)), 3),
        "picks": results,
    }

    if video is not None:
        video.close()
        summary["video"] = args.video
        summary["video_frames"] = video.frames
    if log is not None:
        path = os.path.join(args.dataset, "episode_%02d.npz" % index)
        log.save(path, summary)
        summary["dataset"] = path
        summary["dataset_samples"] = len(log.time)
    return summary


def build_parser():
    p = argparse.ArgumentParser(description="Sortify-Bench colour-sorting demo")
    p.add_argument("--episodes", type=int, default=1, help="number of episodes to run")
    p.add_argument("--video", default="", help="write an MP4 of the first episode")
    p.add_argument("--camera", default="overview", help="camera used for the video")
    p.add_argument("--fps", type=int, default=30, help="video frame rate")
    p.add_argument("--dataset", default="", help="directory for .npz episode logs")
    p.add_argument("--log-hz", type=int, default=50, help="dataset sampling rate")
    p.add_argument("--images", action="store_true", help="also log 128x128 wrist frames")
    p.add_argument("--viewer", action="store_true", help="open the interactive viewer")
    p.add_argument("--realtime", action="store_true", help="throttle to wall-clock time")
    p.add_argument("--randomise", action="store_true", help="jitter cubes in episode 0")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    return p


def main():
    args = build_parser().parse_args()
    rng = np.random.default_rng(args.seed)
    summaries = []
    for index in range(args.episodes):
        summary = run_episode(index, args, rng)
        summaries.append(summary)
        print("[episode %d] sorted %d/%d cubes in %.1f s of sim time"
              % (index, summary["cubes_sorted"], summary["cubes_total"],
                 summary["sim_time_s"]))
        for pick in summary["picks"]:
            print("   %-13s %-5s contact=%-5s lifted=%-5s placed=%s"
                  % (pick["cube"], pick["colour"], pick["contact"],
                     pick["lifted"], pick["placed"]))
    if args.dataset:
        out = os.path.join(args.dataset, "summary.json")
        os.makedirs(args.dataset, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(summaries, fh, indent=2)
        print("[ok] wrote " + out)


if __name__ == "__main__":
    main()
