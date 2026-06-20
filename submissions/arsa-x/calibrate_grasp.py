"""Calibrate grasp approach targets using fingertip-to-needle distance.

Sweeps wider ranges to find the optimal arm position for curled fingertips
to reach the needle.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import itertools
import numpy as np
import mujoco

from src.env.robot import build_scene_model, PANDA_JOINTS

# Hand in final close pose (what fingers look like when grasping)
CLOSE_POSE = {
    "hand_ffj0": 0.0, "hand_ffj1": 0.8, "hand_ffj2": 0.8, "hand_ffj3": 0.8,
    "hand_thj0": 0.6, "hand_thj1": 0.6, "hand_thj2": 0.8, "hand_thj3": 1.0,
}

# Fingertip body names + palm for reference
TIP_BODIES = ["hand_ff_distal", "hand_th_distal", "attachment"]

# Needle position
NEEDLE_POS = np.array([0.38, -0.08, 0.48])

# Base targets for joints we don't sweep
BASE_TARGETS = {
    "joint1": 0.0,   # base rotation — centered
    "joint3": 0.0,   # upper arm roll
    "joint5": -1.0,  # forearm rotation
}


def evaluate(model, data, targets: dict) -> dict:
    """Set joint targets and measure distances."""
    for jn in PANDA_JOINTS:
        val = targets.get(jn, 0.0)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = val

    for jn, val in CLOSE_POSE.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            data.qpos[int(model.jnt_qposadr[jid])] = val

    mujoco.mj_forward(model, data)

    distances = {}
    for body_name in TIP_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid >= 0:
            distances[body_name] = data.xpos[bid].copy()

    return distances


def main():
    model = build_scene_model()
    data = mujoco.MjData(model)

    print("=" * 70)
    print("  Grasp Calibration — Phase 1: Understand geometry")
    print("=" * 70)
    print(f"\nNeedle: {NEEDLE_POS}")

    # Phase 1: Evaluate at a few strategic points to understand the offset
    print(f"\n--- Testing strategic poses ---")
    test_points = {
        "current":     {"joint2": -0.5, "joint4": -2.800, "joint6": 1.714, "joint7": 0.500},
        "more_reach":  {"joint2": -0.5, "joint4": -3.000, "joint6": 1.714, "joint7": 0.500},
        "reach+down":  {"joint2": -0.7, "joint4": -3.000, "joint6": 1.714, "joint7": 0.500},
        "reach+tilt":  {"joint2": -0.5, "joint4": -3.000, "joint6": 2.000, "joint7": 0.500},
        "extreme_1":   {"joint2": -0.8, "joint4": -3.000, "joint6": 2.000, "joint7": 0.800},
        "extreme_2":   {"joint2": -0.8, "joint4": -3.000, "joint6": 1.500, "joint7": 0.300},
        "high_elbow":  {"joint2": -0.3, "joint4": -2.500, "joint6": 1.714, "joint7": 0.500},
        "low_shoulder":{"joint2": -1.0, "joint4": -2.800, "joint6": 1.714, "joint7": 0.500},
    }

    for name, sweep_vals in test_points.items():
        targets = dict(BASE_TARGETS) | sweep_vals
        distances = evaluate(model, data, targets)
        wrist = distances["attachment"]
        wrist_dist = np.linalg.norm(wrist - NEEDLE_POS) * 1000
        ff_dist = np.linalg.norm(distances["hand_ff_distal"] - NEEDLE_POS) * 1000
        th_dist = np.linalg.norm(distances["hand_th_distal"] - NEEDLE_POS) * 1000
        min_tip = min(ff_dist, th_dist)
        offset = np.linalg.norm(distances["hand_ff_distal"] - wrist) * 1000
        print(f"  {name:15s}: wrist={wrist_dist:5.1f}mm, ff_tip={ff_dist:5.1f}mm, "
              f"th_tip={th_dist:5.1f}mm, min={min_tip:5.1f}mm, "
              f"wrist->ff_offset={offset:.0f}mm")

    # Phase 2: Find wrist-to-fingertip offset vector in a centered pose
    print(f"\n--- Analyzing wrist-to-fingertip offset ---")
    centered = {"joint2": -0.5, "joint4": -2.8, "joint6": 1.714, "joint7": 0.5}
    targets = dict(BASE_TARGETS) | centered
    distances = evaluate(model, data, targets)
    wrist = distances["attachment"]
    ff_tip = distances["hand_ff_distal"]
    th_tip = distances["hand_th_distal"]
    print(f"  Wrist:     ({wrist[0]:.3f}, {wrist[1]:.3f}, {wrist[2]:.3f})")
    print(f"  Index tip: ({ff_tip[0]:.3f}, {ff_tip[1]:.3f}, {ff_tip[2]:.3f})")
    print(f"  Thumb tip: ({th_tip[0]:.3f}, {th_tip[1]:.3f}, {th_tip[2]:.3f})")
    ff_offset = ff_tip - wrist
    th_offset = th_tip - wrist
    print(f"  Wrist->Index offset: ({ff_offset[0]:.3f}, {ff_offset[1]:.3f}, {ff_offset[2]:.3f}) [{np.linalg.norm(ff_offset)*1000:.0f}mm]")
    print(f"  Wrist->Thumb offset: ({th_offset[0]:.3f}, {th_offset[1]:.3f}, {th_offset[2]:.3f}) [{np.linalg.norm(th_offset)*1000:.0f}mm]")

    # Phase 3: Use offset to compute ideal wrist position
    # Ideal: wrist position such that ff_tip = needle
    # ff_tip = wrist + ff_offset  =>  wrist = needle - ff_offset
    ideal_wrist_ff = NEEDLE_POS - ff_offset
    ideal_wrist_th = NEEDLE_POS - th_offset
    print(f"\n--- Ideal wrist position (to put fingertip at needle) ---")
    print(f"  From index tip: ({ideal_wrist_ff[0]:.3f}, {ideal_wrist_ff[1]:.3f}, {ideal_wrist_ff[2]:.3f})")
    print(f"  From thumb tip: ({ideal_wrist_th[0]:.3f}, {ideal_wrist_th[1]:.3f}, {ideal_wrist_th[2]:.3f})")
    print(f"  Midpoint:       ({(ideal_wrist_ff[0]+ideal_wrist_th[0])/2:.3f}, "
          f"{(ideal_wrist_ff[1]+ideal_wrist_th[1])/2:.3f}, "
          f"{(ideal_wrist_ff[2]+ideal_wrist_th[2])/2:.3f})")

    # Phase 4: Coarse sweep over joint2, joint4, joint6 with wide ranges
    print(f"\n--- Phase 2: Wide sweep over joint2/joint4/joint6 ---")
    print(f"  Sweeping: joint2(-1.2 to 0.0, step 0.15), "
          f"joint4(-3.14 to -1.5, step 0.15), "
          f"joint6(0.5 to 2.5, step 0.15)")

    best = {"dist": float("inf"), "targets": {}}

    for j2 in np.arange(-1.2, 0.01, 0.15):
        for j4 in np.arange(-3.14, -1.49, 0.15):
            for j6 in np.arange(0.5, 2.51, 0.15):
                # Try both j7=0.5 and j7=0.3
                for j7 in [0.3, 0.5, 0.7]:
                    targets = dict(BASE_TARGETS) | {
                        "joint2": float(j2), "joint4": float(j4),
                        "joint6": float(j6), "joint7": float(j7)
                    }
                    distances = evaluate(model, data, targets)
                    ff_dist = np.linalg.norm(distances["hand_ff_distal"] - NEEDLE_POS) * 1000
                    th_dist = np.linalg.norm(distances["hand_th_distal"] - NEEDLE_POS) * 1000
                    min_dist = min(ff_dist, th_dist)
                    if min_dist < best["dist"]:
                        best = {
                            "dist": min_dist,
                            "ff_dist": ff_dist,
                            "th_dist": th_dist,
                            "targets": dict(targets),
                            "wrist_pos": distances["attachment"].copy(),
                            "ff_tip": distances["hand_ff_distal"].copy(),
                            "th_tip": distances["hand_th_distal"].copy(),
                        }

    print(f"\n--- Best result ---")
    print(f"  Min fingertip-to-needle: {best['dist']:.1f} mm")
    print(f"  Index tip: {best['ff_dist']:.1f} mm")
    print(f"  Thumb tip: {best['th_dist']:.1f} mm")
    print(f"  Wrist pos: ({best['wrist_pos'][0]:.3f}, {best['wrist_pos'][1]:.3f}, {best['wrist_pos'][2]:.3f})")
    print(f"  Index tip pos: ({best['ff_tip'][0]:.3f}, {best['ff_tip'][1]:.3f}, {best['ff_tip'][2]:.3f})")
    print(f"  Thumb tip pos: ({best['th_tip'][0]:.3f}, {best['th_tip'][1]:.3f}, {best['th_tip'][2]:.3f})")
    print(f"\n  Optimal arm joint targets:")
    for jn in PANDA_JOINTS:
        val = best["targets"].get(jn, BASE_TARGETS.get(jn, 0.0))
        print(f"    \"{jn}\": {val:.4f},")

    # Phase 5: Fine sweep around best
    print(f"\n--- Phase 3: Fine sweep around best ---")
    b = best["targets"]
    fine_best = best
    for dj2 in np.arange(-0.1, 0.11, 0.05):
        for dj4 in np.arange(-0.1, 0.11, 0.05):
            for dj6 in np.arange(-0.1, 0.11, 0.05):
                targets = dict(BASE_TARGETS) | {
                    "joint2": float(b["joint2"] + dj2),
                    "joint4": float(b["joint4"] + dj4),
                    "joint6": float(b["joint6"] + dj6),
                    "joint7": float(b["joint7"]),
                }
                distances = evaluate(model, data, targets)
                ff_dist = np.linalg.norm(distances["hand_ff_distal"] - NEEDLE_POS) * 1000
                th_dist = np.linalg.norm(distances["hand_th_distal"] - NEEDLE_POS) * 1000
                min_dist = min(ff_dist, th_dist)
                if min_dist < fine_best["dist"]:
                    fine_best = {
                        "dist": min_dist,
                        "ff_dist": ff_dist,
                        "th_dist": th_dist,
                        "targets": dict(targets),
                    }

    print(f"  Fine best: {fine_best['dist']:.1f} mm (ff={fine_best['ff_dist']:.1f}mm, th={fine_best['th_dist']:.1f}mm)")
    print(f"  Targets:")
    for jn in PANDA_JOINTS:
        val = fine_best["targets"].get(jn, BASE_TARGETS.get(jn, 0.0))
        print(f"    \"{jn}\": {val:.4f},")

    # Final: verify with mj_forward
    print(f"\n--- Final verification ---")
    distances = evaluate(model, data, fine_best["targets"])
    print(f"  Needle:          ({NEEDLE_POS[0]:.3f}, {NEEDLE_POS[1]:.3f}, {NEEDLE_POS[2]:.3f})")
    for body_name in ["hand_ff_distal", "hand_th_distal"]:
        tip = distances[body_name]
        d = np.linalg.norm(tip - NEEDLE_POS) * 1000
        print(f"  {body_name:20s}: ({tip[0]:.3f}, {tip[1]:.3f}, {tip[2]:.3f}) -> {d:.1f} mm")

    print(f"\n  Final approach_targets for grasp_needle.py:")
    print(f"  approach_targets = {{")
    for jn in PANDA_JOINTS:
        val = fine_best["targets"].get(jn, BASE_TARGETS.get(jn, 0.0))
        print(f"      \"{jn}\": {val:.4f},")
    print(f"  }}")


if __name__ == "__main__":
    main()
