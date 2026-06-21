"""Fine-grained calibration: 2D grid search over joint2×joint4 around initial pose.

The initial pose (j2=-0.6, j4=-2.8) already places the EE 70mm from the needle.
This script finds the best j2×j4 combination near those values.
"""

from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import numpy as np
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_JOINTS, ARSALRobot

NEEDLE_POS = np.array([0.42, -0.02, 0.39])

# Fixed joints (from initial pose — these work well enough)
FIXED_JOINTS = {
    "joint1": 0.0,
    "joint3": 0.0,
    "joint5": -1.0,
    "joint6": 1.714,
    "joint7": 0.5,
}


def measure(model, data, targets: dict) -> tuple[float, np.ndarray]:
    robot = ARSALRobot(model, data)
    mujoco.mj_resetData(model, data)
    for jn, val in targets.items():
        robot.set_panda_joint(jn, val)
    robot.set_allegro_open()
    mujoco.mj_forward(model, data)
    ee = robot.end_effector_pos()
    dist = float(np.linalg.norm(ee - NEEDLE_POS))
    return dist, ee


def main() -> int:
    print("Building scene model...")
    model = build_scene_model()
    data = mujoco.MjData(model)
    print("Done.\n")

    # ---- Phase 1: 2D grid search over j2 × j4 ----
    print("=" * 60)
    print("  PHASE 1: 2D Grid Search (joint2 × joint4)")
    print("  Fixed: j1=0.0, j3=0.0, j5=-1.0, j6=1.714, j7=0.5")
    print(f"  Needle: ({NEEDLE_POS[0]}, {NEEDLE_POS[1]}, {NEEDLE_POS[2]})")
    print("=" * 60)

    best_dist = 1e9
    best_j2, best_j4 = None, None
    best_ee = None
    results = []

    for j2 in np.arange(-1.0, 0.05, 0.05):
        for j4 in np.arange(-3.0, -1.8, 0.05):
            targets = {**FIXED_JOINTS, "joint2": float(j2), "joint4": float(j4)}
            dist, ee = measure(model, data, targets)
            results.append((dist, j2, j4, ee))
            if dist < best_dist:
                best_dist = dist
                best_j2, best_j4 = float(j2), float(j4)
                best_ee = ee.copy()

    # Print top 10 results
    results.sort(key=lambda x: x[0])
    print(f"\nTop 10 j2×j4 combinations:")
    print(f"  {'dist(mm)':>8}  {'j2':>6}  {'j4':>6}  {'EE_x':>6}  {'EE_y':>6}  {'EE_z':>6}")
    for dist, j2, j4, ee in results[:10]:
        print(f"  {dist*1000:8.1f}  {j2:+6.2f}  {j4:+6.2f}  {ee[0]:6.3f}  {ee[1]:6.3f}  {ee[2]:6.3f}")

    print(f"\n  BEST j2×j4: j2={best_j2:+.2f}, j4={best_j4:+.2f}")
    print(f"  EE position: ({best_ee[0]:.4f}, {best_ee[1]:.4f}, {best_ee[2]:.4f})")
    print(f"  Distance: {best_dist*1000:.1f} mm")

    # ---- Phase 2: Refine j5 around best j2×j4 ----
    print(f"\n{'=' * 60}")
    print("  PHASE 2: Refine joint5 around best j2×j4")
    print("=" * 60)

    best5_dist, best_j5 = 1e9, -1.0
    for j5 in np.arange(-1.5, 0.0, 0.05):
        targets = {**FIXED_JOINTS, "joint2": best_j2, "joint4": best_j4, "joint5": float(j5)}
        dist, ee = measure(model, data, targets)
        if dist < best5_dist:
            best5_dist = dist
            best_j5 = float(j5)
        print(f"  j5={j5:+.2f}  dist={dist*1000:.1f}mm  EE=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f})")

    print(f"\n  BEST j5: {best_j5:+.2f}  (dist={best5_dist*1000:.1f}mm)")

    # ---- Phase 3: Refine j6 around best j2×j4×j5 ----
    print(f"\n{'=' * 60}")
    print("  PHASE 3: Refine joint6 around best j2×j4×j5")
    print("=" * 60)

    best6_dist, best_j6 = 1e9, 1.714
    for j6 in np.arange(1.0, 2.5, 0.05):
        targets = {**FIXED_JOINTS, "joint2": best_j2, "joint4": best_j4,
                   "joint5": best_j5, "joint6": float(j6)}
        dist, ee = measure(model, data, targets)
        if dist < best6_dist:
            best6_dist = dist
            best_j6 = float(j6)
        print(f"  j6={j6:+.2f}  dist={dist*1000:.1f}mm  EE=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f})")

    print(f"\n  BEST j6: {best_j6:+.2f}  (dist={best6_dist*1000:.1f}mm)")

    # ---- Final result ----
    final_targets = {
        "joint1": 0.0, "joint2": best_j2, "joint3": 0.0,
        "joint4": best_j4, "joint5": best_j5,
        "joint6": best_j6, "joint7": 0.5,
    }
    final_dist, final_ee = measure(model, data, final_targets)

    print(f"\n{'=' * 60}")
    print("  FINAL OPTIMIZED APPROACH TARGETS")
    print("=" * 60)
    print(f"  End-effector: ({final_ee[0]:.4f}, {final_ee[1]:.4f}, {final_ee[2]:.4f})")
    print(f"  Needle:       ({NEEDLE_POS[0]:.4f}, {NEEDLE_POS[1]:.4f}, {NEEDLE_POS[2]:.4f})")
    print(f"  Distance:     {final_dist*1000:.1f} mm")
    print(f"\n  Copy this into grasp_needle.py:")
    print(f"  self._approach_targets = {final_targets}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
