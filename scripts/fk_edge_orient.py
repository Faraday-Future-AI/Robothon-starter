"""
fk_edge_orient.py
-----------------
At the current CONTACT pose (sp=0.50, sr=0, el=-0.08), read the grasp_frame
rotation matrix and answer: what knife_body euler rotation makes the blade
edge (+x of knife_body) point most directly DOWNWARD in world?

Also sweep across sp values to show how the "best edge angle" changes during
the approach/cut arc.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import mujoco

_ROOT  = pathlib.Path(__file__).parent.parent
_SCENE = _ROOT / "assets" / "scene_robot.xml"


def main():
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data  = mujoco.MjData(model)

    def qadr(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return model.jnt_qposadr[jid]

    qa_sp = qadr("right_shoulder_pitch_joint")
    qa_sr = qadr("right_shoulder_roll_joint")
    qa_sy = qadr("right_shoulder_yaw_joint")
    qa_el = qadr("right_elbow_joint")
    qa_rw = qadr("right_wrist_yaw_joint")

    body_gf   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_frame")
    body_knife= mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "knife_body")
    site_tip  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "blade_tip")

    def fk(sp, sr=0.0, sy=0.0, el=0.0, rw=0.0):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qa_sp] = sp
        data.qpos[qa_sr] = sr
        data.qpos[qa_sy] = sy
        data.qpos[qa_el] = el
        data.qpos[qa_rw] = rw
        mujoco.mj_forward(model, data)
        tip      = data.site_xpos[site_tip].copy()
        R_gf     = data.xmat[body_gf].reshape(3, 3)      # grasp_frame → world
        R_knife  = data.xmat[body_knife].reshape(3, 3)   # knife_body  → world
        edge_dir = R_knife[:, 0].copy()                  # knife +x in world
        return tip, R_gf, edge_dir

    WM_XYZ = np.array([0.44, -0.30, 0.64])
    down   = np.array([0.0,  0.0, -1.0])   # world downward

    # ── 1. At current strike poses (sr=0), what is the grasp_frame orientation? ──
    print("=" * 70)
    print("Grasp_frame orientation at key poses (sr=0, sy=0, rw=0.07):")
    print(f"{'sp':>5} {'el':>5} | {'tip':>25} | gf_x (world)      | gf_z (world)")
    print("-" * 90)

    poses = [
        (-0.70, -0.65, "approach_end"),
        ( 0.10, -0.40, "mid-ALIGN"),
        ( 0.30, -0.20, "CONTACT"),
        ( 0.50, -0.08, "strike"),
    ]
    for sp, el, label in poses:
        tip, R_gf, edge_dir = fk(sp, sr=0.0, el=el, rw=0.07)
        gf_x = R_gf[:, 0]   # grasp_frame local +x in world
        gf_y = R_gf[:, 1]   # grasp_frame local +y in world
        gf_z = R_gf[:, 2]   # grasp_frame local +z in world
        print(f"{sp:5.2f} {el:5.2f} | {tip}  "
              f"| [{gf_x[0]:5.2f} {gf_x[1]:5.2f} {gf_x[2]:5.2f}]"
              f"  [{gf_z[0]:5.2f} {gf_z[1]:5.2f} {gf_z[2]:5.2f}]  {label}")

    # ── 2. At the strike pose, find what knife_body rotation makes edge → DOWN ──
    print("\n" + "=" * 70)
    sp_c, el_c = 0.50, -0.08
    tip, R_gf, edge_cur = fk(sp_c, sr=0.0, el=el_c, rw=0.07)

    # "down" in grasp_frame local coordinates:
    down_in_gf = R_gf.T @ down     # = R_gf^{-1} @ down (world → gf local)
    print(f"At strike pose sp={sp_c}, el={el_c}:")
    print(f"  blade_tip world: {tip}")
    print(f"  current edge dir (knife_body euler=0,0,0): {edge_cur.round(3)}")
    print(f"  world DOWN expressed in grasp_frame: {down_in_gf.round(4)}")
    print(f"  → To make edge face DOWN, knife_body +x must point in grasp_frame direction: {down_in_gf.round(4)}")
    print()

    # Find the Euler angles (Rz(c)*Ry(b)*Rx(a), extrinsic XYZ) such that
    # the rotated x-axis = down_in_gf  ← desired edge direction in grasp_frame
    # Simple: the rotation R such that R @ [1,0,0] = down_in_gf
    # One clean solution: axis-angle from [1,0,0] to down_in_gf
    src = np.array([1.0, 0.0, 0.0])
    tgt = down_in_gf / np.linalg.norm(down_in_gf)
    dot  = float(np.clip(np.dot(src, tgt), -1.0, 1.0))
    ax   = np.cross(src, tgt)
    axn  = np.linalg.norm(ax)
    if axn > 1e-6:
        ax /= axn
        ang = np.arccos(dot)
        print(f"  Axis-angle to rotate edge → DOWN: axis={ax.round(4)}, angle={np.degrees(ang):.1f}°")
        # Convert to Ry(b) single-axis if close
        # Compute what Ry alone gives:
        b_opt = np.arctan2(-tgt[2], tgt[0])   # Ry(b): b such that Ry(b)@[1,0,0]=(cos b,0,-sin b)=tgt
        print(f"  Best single Ry(b) approximation: b={b_opt:.4f} rad ({np.degrees(b_opt):.1f}°)")
        print(f"  → try knife_body euler='0 {b_opt:.4f} 0'")
        # Also check Rz(c):
        c_opt = np.arctan2(tgt[1], tgt[0])
        print(f"  Best single Rz(c) approximation: c={c_opt:.4f} rad ({np.degrees(c_opt):.1f}°)")
        print(f"  → try knife_body euler='0 0 {c_opt:.4f}'")

    # ── 3. Sweep sp and report edge[2] (downward component) under current euler ──
    print("\n" + "=" * 70)
    print("Edge DOWN component (edge[2] world Z) across the cut arc, sr=0:")
    print(f"{'sp':>5} {'el':>5} | {'edge_z':>8} | {'tip_x':>7} {'tip_y':>7} {'tip_z':>7}")
    print("-" * 65)
    arc = [
        (-1.20, -1.00), (-0.70, -0.65), (-0.30, -0.40),
        ( 0.10, -0.25), ( 0.30, -0.15), ( 0.50, -0.08),
    ]
    for sp, el in arc:
        tip, R_gf, edge_dir = fk(sp, sr=0.0, el=el, rw=0.07)
        print(f"{sp:5.2f} {el:5.2f} | {edge_dir[2]:8.4f} | {tip[0]:7.3f} {tip[1]:7.3f} {tip[2]:7.3f}")

    # ── 4. Same but with optimal Ry euler on knife_body ──
    # Use the b_opt we found above
    print(f"\n--- With knife_body euler='0 {b_opt:.4f} 0' (Ry rotates edge toward DOWN) ---")
    print("We can't change knife_body euler at runtime without reloading the model.")
    print(f"Recommendation: set knife_body euler='0 {b_opt:.4f} 0' in scene_robot.xml")
    print(f"This points edge toward DOWN at strike pose sp=0.50.")
    print()
    print("With this euler, the blade geometry in grasp_frame shifts:")
    print("  - Blade long axis rotates from -grasp_z to +grasp_x direction")
    print("  - Handle (at knife_body -z) now points in +grasp_x direction")
    print("  - Blade tip (at knife_body -z extended) also in +grasp_x direction")
    print()
    print("CAUTION: rotating knife_body changes blade reach direction.")
    print("The arm trajectory (sp, el values) may need re-tuning to reach the WM.")

    # ── 5. Report grasp_frame y-axis (to understand which way to lean the knife ──
    print("\n" + "=" * 70)
    print("grasp_frame local axes at strike in world:")
    tip, R_gf, _ = fk(0.50, sr=0.0, el=-0.08, rw=0.07)
    for i, name in enumerate(['gf_x', 'gf_y', 'gf_z']):
        v = R_gf[:, i]
        print(f"  {name} = [{v[0]:6.3f} {v[1]:6.3f} {v[2]:6.3f}]  "
              f"(world X={v[0]:.2f} Y={v[1]:.2f} Z={v[2]:.2f})")


if __name__ == "__main__":
    main()
