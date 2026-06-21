"""
fk_explore_sr.py
----------------
FK grid search: find joint angles where the blade is directly above
the watermelon with sr=-1.5 (90° external rotation of right arm).

Outputs:
  1. Grid table of blade_tip world position vs (sp, el) with sr=-1.5.
  2. Knife edge direction in world at each sample.
  3. Suggested approach_end and strike poses for top-down chop.
  4. Sweep path from home → candidate approach_end (checks WM clearance).
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import mujoco

_ROOT  = pathlib.Path(__file__).parent.parent
_SCENE = _ROOT / "assets" / "scene_robot.xml"

WM_XYZ = np.array([0.44, -0.30, 0.64])   # watermelon centre (no offset episode)
WM_R   = 0.09                              # approximate WM radius (short axis)

def main():
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data  = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # ── Find joint qpos indices ──────────────────────────────────────────
    def qadr(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return model.jnt_qposadr[jid]

    qa_sp = qadr("right_shoulder_pitch_joint")
    qa_sr = qadr("right_shoulder_roll_joint")
    qa_sy = qadr("right_shoulder_yaw_joint")
    qa_el = qadr("right_elbow_joint")
    qa_rw = qadr("right_wrist_yaw_joint")

    # ── Find site / body ids ─────────────────────────────────────────────
    site_tip    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "blade_tip")
    body_knife  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "knife_body")
    body_blade  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "knife_body")

    def fk(sp, sr, sy, el, rw=0.0):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qa_sp] = sp
        data.qpos[qa_sr] = sr
        data.qpos[qa_sy] = sy
        data.qpos[qa_el] = el
        data.qpos[qa_rw] = rw
        mujoco.mj_forward(model, data)
        tip  = data.site_xpos[site_tip].copy()
        # knife +x axis in world = blade edge direction
        xmat = data.xmat[body_knife].reshape(3, 3)
        edge_dir = xmat[:, 0].copy()
        return tip, edge_dir

    SR = -1.5   # fixed shoulder roll

    # ── 1. Wide grid: find "above WM" poses ─────────────────────────────
    print("=" * 72)
    print(f"FK grid  sr={SR:.2f}  sy=0  rw=0")
    print(f"WM centre: {WM_XYZ}  radius: {WM_R}")
    print("=" * 72)
    print(f"{'sp':>6} {'el':>6} | {'tip_x':>7} {'tip_y':>7} {'tip_z':>7} "
          f"| {'Δx':>6} {'Δy':>6} {'Δz':>6} "
          f"| edge_dir_world          | note")
    print("-" * 100)

    sp_vals = np.arange(-1.4, 0.8, 0.1)
    el_vals = [-1.0, -0.8, -0.6, -0.4, -0.2, -0.05]

    above_candidates  = []   # blade above WM, XY aligned
    strike_candidates = []   # blade inside/through WM

    for sp in sp_vals:
        for el in el_vals:
            tip, edge = fk(sp, SR, 0.0, el)
            dx = tip[0] - WM_XYZ[0]
            dy = tip[1] - WM_XYZ[1]
            dz = tip[2] - WM_XYZ[2]
            xy_dist = np.sqrt(dx**2 + dy**2)
            note = ""
            if xy_dist < 0.08 and dz > 0.05:
                note = "<<< ABOVE WM"
                above_candidates.append((sp, el, tip.copy(), edge.copy(), xy_dist, dz))
            elif xy_dist < 0.10 and abs(dz) < 0.10:
                note = "=== AT WM"
            elif xy_dist < 0.10 and dz < -0.02:
                note = ">>> BELOW WM"
                strike_candidates.append((sp, el, tip.copy(), edge.copy(), xy_dist, dz))
            print(f"{sp:6.2f} {el:6.2f} | {tip[0]:7.3f} {tip[1]:7.3f} {tip[2]:7.3f} "
                  f"| {dx:6.3f} {dy:6.3f} {dz:6.3f} "
                  f"| [{edge[0]:5.2f} {edge[1]:5.2f} {edge[2]:5.2f}]"
                  f"  {note}")

    # ── 2. Summarise candidates ──────────────────────────────────────────
    print("\n" + "=" * 72)
    print("ABOVE-WM candidates (xy_dist<0.08, dz>0.05):")
    for sp, el, tip, edge, xyd, dz in above_candidates:
        print(f"  sp={sp:5.2f} el={el:5.2f}  tip={tip}  "
              f"edge=[{edge[0]:5.2f} {edge[1]:5.2f} {edge[2]:5.2f}]  "
              f"xy_dist={xyd:.3f} dz={dz:.3f}")

    print("\nSTRIKE candidates (xy_dist<0.10, dz<-0.02):")
    for sp, el, tip, edge, xyd, dz in strike_candidates:
        print(f"  sp={sp:5.2f} el={el:5.2f}  tip={tip}  "
              f"edge=[{edge[0]:5.2f} {edge[1]:5.2f} {edge[2]:5.2f}]  "
              f"xy_dist={xyd:.3f} dz={dz:.3f}")

    # ── 3. Approach sweep: home → best above-WM candidate ───────────────
    if above_candidates:
        # pick the one with smallest xy_dist and largest dz headroom
        above_candidates.sort(key=lambda c: c[4] + 0.1 * (1.0 / (c[5] + 0.01)))
        best_above = above_candidates[0]
        sp_ae, el_ae = best_above[0], best_above[1]

        print(f"\n--- Approach sweep: home(-1.20,{SR},{el_ae:.2f}) → above({sp_ae:.2f},{SR},{el_ae:.2f}) ---")
        print(f"{'sp':>6} {'el':>6} | {'tip_x':>7} {'tip_y':>7} {'tip_z':>7} | WM_clear?")
        sp_home, el_home = -1.20, -1.00
        for t in np.linspace(0, 1, 20):
            spi = sp_home + t * (sp_ae - sp_home)
            eli = el_home + t * (el_ae - el_home)
            tip, _ = fk(spi, SR, 0.0, eli)
            xy_d = np.sqrt((tip[0] - WM_XYZ[0])**2 + (tip[1] - WM_XYZ[1])**2)
            hit = "HIT WM" if xy_d < WM_R and abs(tip[2] - WM_XYZ[2]) < WM_R else "ok"
            print(f"{spi:6.2f} {eli:6.2f} | {tip[0]:7.3f} {tip[1]:7.3f} {tip[2]:7.3f} | {hit}")

    # ── 4. Edge direction at key poses ───────────────────────────────────
    print("\n--- Edge direction at strike candidates ---")
    for sp, el, tip, edge, xyd, dz in strike_candidates[:5]:
        # edge[2] < -0.5 means edge faces mostly downward → good for top-down cut
        quality = "DOWN" if edge[2] < -0.4 else ("UP" if edge[2] > 0.4 else "SIDEWAYS")
        print(f"  sp={sp:5.2f} el={el:5.2f}  "
              f"edge=[{edge[0]:5.2f} {edge[1]:5.2f} {edge[2]:5.2f}] → {quality}")

    print("\nDone.")

if __name__ == "__main__":
    main()
