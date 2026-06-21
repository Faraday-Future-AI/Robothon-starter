"""
fk_with_lean.py
---------------
FK sweep including waist_pitch=-0.22 lean (as applied during ALIGN/CONTACT).
Two things to find:
  1. Where the blade EDGE (blade_edge_trigger center) is in world during the current
     trajectory (knife euler=0, sr=0), WITH the lean.
  2. What joint angles would bring the blade down from ABOVE the WM.

Also tests what knife_body euler='0 0.5 0' (Ry=29°) gives for edge direction.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import mujoco

_ROOT  = pathlib.Path(__file__).parent.parent
_SCENE = _ROOT / "assets" / "scene_robot.xml"

WM = np.array([0.44, -0.30, 0.64])

def main():
    model = mujoco.MjModel.from_xml_path(str(_SCENE))
    data  = mujoco.MjData(model)

    def qadr(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        return model.jnt_qposadr[jid]

    qa_sp  = qadr("right_shoulder_pitch_joint")
    qa_sr  = qadr("right_shoulder_roll_joint")
    qa_sy  = qadr("right_shoulder_yaw_joint")
    qa_el  = qadr("right_elbow_joint")
    qa_rw  = qadr("right_wrist_yaw_joint")
    qa_wp  = qadr("waist_pitch_joint")

    body_gf    = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_frame")
    body_knife = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "knife_body")
    site_tip   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "blade_tip")

    def fk(sp, sr=0.0, sy=0.0, el=0.0, rw=0.0, wp=0.0):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qa_sp] = sp
        data.qpos[qa_sr] = sr
        data.qpos[qa_sy] = sy
        data.qpos[qa_el] = el
        data.qpos[qa_rw] = rw
        data.qpos[qa_wp] = wp
        mujoco.mj_forward(model, data)
        R_gf     = data.xmat[body_gf].reshape(3, 3)
        gf_pos   = data.xpos[body_gf].copy()
        R_knife  = data.xmat[body_knife].reshape(3, 3)
        edge_dir = R_knife[:, 0].copy()           # knife +x = edge direction
        # blade centre in knife_body is at pos [0, 0, -0.194]
        blade_off_knife = np.array([0.0, 0.0, -0.194])
        blade_center = gf_pos + R_gf @ (data.xpos[body_knife] - data.xpos[body_gf]) \
                        + R_knife @ blade_off_knife - gf_pos
        # simpler: blade_center = xpos[knife_body] + R_knife @ [0, 0, -0.194]
        knife_pos    = data.xpos[body_knife].copy()
        blade_center = knife_pos + R_knife @ blade_off_knife
        tip_world    = data.site_xpos[site_tip].copy()
        return blade_center, edge_dir, tip_world, gf_pos

    # ── 1. Current trajectory (euler=0, sr=0) WITH lean ──────────────────
    LEAN = -0.22
    print("=" * 75)
    print(f"Current trajectory (knife euler=0, sr=0) WITH waist lean={LEAN}")
    print(f"WM target: {WM}")
    print(f"{'sp':>5} {'el':>5} | {'bc_x':>7} {'bc_y':>7} {'bc_z':>7} | "
          f"{'edge_z':>7} | {'Δx':>6} {'Δy':>6} {'Δz':>6}")
    print("-" * 75)

    arc_poses = [
        (-1.20, -1.00, "home"),
        (-0.70, -0.65, "approach_end"),
        ( 0.10, -0.40, "mid-ALIGN"),
        ( 0.30, -0.20, "CONTACT"),
        ( 0.50, -0.08, "strike"),
        ( 0.58, -0.04, "slice_arc"),
    ]
    for sp, el, label in arc_poses:
        bc, ed, tip, gfp = fk(sp, sr=0.0, sy=0.0, el=el, rw=0.07, wp=LEAN)
        dx, dy, dz = bc - WM
        print(f"{sp:5.2f} {el:5.2f} | {bc[0]:7.3f} {bc[1]:7.3f} {bc[2]:7.3f} | "
              f"{ed[2]:7.4f} | {dx:+6.3f} {dy:+6.3f} {dz:+6.3f}  {label}")

    # ── 2. Proposed Ry(0.5) knife euler, with lean ───────────────────────
    B = 0.5   # knife_body Ry = 29° — smaller rotation, blade stays reachable
    BLADE_OFF_GF = np.array([-0.194 * np.sin(B), 0.0, -0.194 * np.cos(B)])
    print(f"\n{'=' * 75}")
    print(f"With knife_body Ry(0.5)=29°, blade offset in gf: {BLADE_OFF_GF.round(4)}")
    print(f"(computed analytically from current FK since euler can't change at runtime)")
    print(f"{'sp':>5} {'el':>5} | {'bc_x':>7} {'bc_y':>7} {'bc_z':>7} | "
          f"{'edge_z':>7} | {'Δx':>6} {'Δy':>6} {'Δz':>6}")
    print("-" * 75)
    for sp, el, label in arc_poses:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qa_sp] = sp
        data.qpos[qa_el] = el
        data.qpos[qa_rw] = 0.07
        data.qpos[qa_wp] = LEAN
        mujoco.mj_forward(model, data)
        R_gf   = data.xmat[body_gf].reshape(3, 3)
        gf_pos = data.xpos[body_gf].copy()
        # blade center with new euler (analytical)
        bc = gf_pos + R_gf @ BLADE_OFF_GF
        # edge direction with new euler: knife +x in gf = [cos(B), 0, -sin(B)]
        edge_gf = np.array([np.cos(B), 0.0, -np.sin(B)])
        ed = R_gf @ edge_gf
        dx, dy, dz = bc - WM
        print(f"{sp:5.2f} {el:5.2f} | {bc[0]:7.3f} {bc[1]:7.3f} {bc[2]:7.3f} | "
              f"{ed[2]:7.4f} | {dx:+6.3f} {dy:+6.3f} {dz:+6.3f}  {label}")

    # ── 3. Find home that puts blade ABOVE WM with Ry(0.5) + lean ────────
    print(f"\n{'=' * 75}")
    print("Sweep sp (Ry=0.5 euler, sr=0, lean=-0.22) to find ABOVE-WM approach:")
    for sp in np.arange(-1.5, 0.6, 0.1):
        for el in [-1.0, -0.8, -0.6, -0.4]:
            mujoco.mj_resetDataKeyframe(model, data, 0)
            data.qpos[qa_sp] = sp
            data.qpos[qa_el] = el
            data.qpos[qa_wp] = LEAN
            mujoco.mj_forward(model, data)
            R_gf   = data.xmat[body_gf].reshape(3, 3)
            gf_pos = data.xpos[body_gf].copy()
            bc = gf_pos + R_gf @ BLADE_OFF_GF
            dx, dy, dz = bc - WM
            xy_d = np.sqrt(dx**2 + dy**2)
            if xy_d < 0.10 and dz > 0.05 and dz < 0.30:
                edge_gf = np.array([np.cos(B), 0.0, -np.sin(B)])
                ed = R_gf @ edge_gf
                print(f"  ABOVE: sp={sp:5.2f} el={el:5.2f} → bc=[{bc[0]:.3f} {bc[1]:.3f} {bc[2]:.3f}] "
                      f"xy_d={xy_d:.3f} dz={dz:+.3f} edge_z={ed[2]:.4f}")
            elif xy_d < 0.08 and abs(dz) < 0.07:
                edge_gf = np.array([np.cos(B), 0.0, -np.sin(B)])
                ed = R_gf @ edge_gf
                print(f"  AT-WM: sp={sp:5.2f} el={el:5.2f} → bc=[{bc[0]:.3f} {bc[1]:.3f} {bc[2]:.3f}] "
                      f"xy_d={xy_d:.3f} dz={dz:+.3f} edge_z={ed[2]:.4f}")

if __name__ == "__main__":
    main()
