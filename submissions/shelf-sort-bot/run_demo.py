"""Entry point for the Shelf Sort Bot demo.

Usage
-----
python run_demo.py --check                 validate the MJCF model and exit
python run_demo.py                         interactive MuJoCo viewer
python run_demo.py --record demo.mp4       offscreen render to a video file
python run_demo.py --episodes 5 --record-data runs/  collect a small data set

Every mode uses exactly the same controller, so the video produced with
--record is a faithful recording of the submitted code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from task import COLOURS, SortingTask  # noqa: E402

SCENE_PATH = os.path.join(HERE, "scene.xml")

# Sampling box used by --randomize, in metres, on the bench surface.
CUBE_SPAWN_X = (-0.16, 0.19)
CUBE_SPAWN_Y = (-0.30, -0.17)
CUBE_SPAWN_Z = 0.424
MIN_CUBE_SEPARATION = 0.09


def load_model():
    """Compile the MJCF scene and return a fresh model/data pair."""
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def randomize_cubes(model, data, seed):
    """Sample non-overlapping cube poses so each episode differs."""
    rng = np.random.default_rng(seed)
    chosen = []
    for colour in COLOURS:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "cube_%s_free" % colour
        )
        address = model.jnt_qposadr[joint_id]
        for _ in range(200):
            x = rng.uniform(*CUBE_SPAWN_X)
            y = rng.uniform(*CUBE_SPAWN_Y)
            if all(np.hypot(x - px, y - py) > MIN_CUBE_SEPARATION for px, py in chosen):
                break
        chosen.append((x, y))
        yaw = rng.uniform(-np.pi, np.pi)
        data.qpos[address:address + 3] = (x, y, CUBE_SPAWN_Z)
        data.qpos[address + 3:address + 7] = (
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        )
    mujoco.mj_forward(model, data)


def describe_model(model):
    """Print a short structural summary, useful for reviewers and CI."""
    print("scene:      %s" % SCENE_PATH)
    print("bodies:     %d" % model.nbody)
    print("geoms:      %d" % model.ngeom)
    print("joints:     %d (nq=%d, nv=%d)" % (model.njnt, model.nq, model.nv))
    print("actuators:  %d" % model.nu)
    print("sensors:    %d" % model.nsensor)
    print("timestep:   %.4f s" % model.opt.timestep)


def dump_trajectory(task, path):
    """Write the recorded state/action stream as JSON."""
    payload = {
        "dt": float(task.model.opt.timestep),
        "columns": [
            "time",
            "label",
            "arm_qpos",
            "ee_position",
            "gripper_command",
            "touch",
        ],
        "samples": [
            {
                "time": round(sample.time, 4),
                "label": sample.label,
                "arm_qpos": [round(v, 5) for v in sample.arm_qpos],
                "ee_position": [round(v, 5) for v in sample.ee_position],
                "gripper_command": round(sample.gripper_command, 5),
                "touch": [round(v, 5) for v in sample.touch],
            }
            for sample in task.trajectory
        ],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("[info] wrote %d trajectory samples to %s" % (len(task.trajectory), path))


def run_headless(args, seed=None):
    """Run one episode without any rendering."""
    model, data = load_model()
    if args.randomize:
        randomize_cubes(model, data, seed)
    task = SortingTask(model, data, verbose=not args.quiet)
    report = task.run(duration=args.duration)
    return task, report


def run_recorded(args, seed=None):
    """Run one episode and render it offscreen into a video file."""
    import imageio.v2 as imageio

    model, data = load_model()
    if args.randomize:
        randomize_cubes(model, data, seed)

    task = SortingTask(model, data, verbose=not args.quiet)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    frames = []
    state = {"next_frame": 0.0}

    def capture(_task):
        if data.time + 1e-9 >= state["next_frame"]:
            renderer.update_scene(data, camera=args.camera)
            frames.append(renderer.render())
            state["next_frame"] += 1.0 / args.fps

    report = task.run(duration=args.duration, on_step=capture)
    renderer.close()

    imageio.mimwrite(args.record, frames, fps=args.fps, quality=8)
    print("[info] wrote %d frames to %s" % (len(frames), args.record))
    return task, report


def run_viewer(args):
    """Run one episode inside the interactive MuJoCo viewer."""
    import mujoco.viewer

    model, data = load_model()
    if args.randomize:
        randomize_cubes(model, data, args.seed)

    task = SortingTask(model, data, verbose=not args.quiet)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        wall_start = time.time()

        def sync(_task):
            viewer.sync()
            lag = data.time - (time.time() - wall_start)
            if lag > 0:
                time.sleep(min(lag, 0.01))

        report = task.run(duration=args.duration, on_step=sync)
        viewer.sync()
    return task, report


def build_parser():
    parser = argparse.ArgumentParser(
        description="Shelf Sort Bot - MuJoCo colour sorting demo"
    )
    parser.add_argument("--check", action="store_true", help="compile the model and exit")
    parser.add_argument("--headless", action="store_true", help="run without a viewer")
    parser.add_argument("--record", metavar="FILE", help="render the episode to a video file")
    parser.add_argument("--record-data", metavar="DIR", help="write trajectory JSON files")
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes to run")
    parser.add_argument("--duration", type=float, default=120.0, help="max simulated seconds")
    parser.add_argument("--randomize", action="store_true", help="sample new cube poses")
    parser.add_argument("--seed", type=int, default=0, help="base seed for randomisation")
    parser.add_argument("--camera", default="overview", help="camera used while recording")
    parser.add_argument("--width", type=int, default=1280, help="render width")
    parser.add_argument("--height", type=int, default=720, help="render height")
    parser.add_argument("--fps", type=int, default=30, help="video frame rate")
    parser.add_argument("--quiet", action="store_true", help="suppress per-waypoint logs")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.check:
        model, _ = load_model()
        describe_model(model)
        print("[ok] model compiled successfully")
        return 0

    if args.record_data:
        os.makedirs(args.record_data, exist_ok=True)

    summaries = []
    for episode in range(args.episodes):
        seed = args.seed + episode
        if args.record and episode == 0:
            task, report = run_recorded(args, seed)
        elif args.headless or args.record or args.episodes > 1:
            task, report = run_headless(args, seed)
        else:
            task, report = run_viewer(args)

        summaries.append(report.as_dict())
        if args.record_data:
            dump_trajectory(
                task, os.path.join(args.record_data, "episode_%03d.json" % episode)
            )

    total = sum(item["success_count"] for item in summaries)
    print(
        "[result] %d/%d cubes sorted across %d episode(s)"
        % (total, len(COLOURS) * len(summaries), len(summaries))
    )
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
