"""
fk_topdown_sweep.py
-------------------
Find arm poses for a top-down cut with knife_body euler='0 1.1421 0' (Ry≈65°).

With Ry(1.1421) on knife_body:
  - blade edge (+knife_x) → world DOWN (≈[0,0,-1]) at the strike pose
  - blade centre (at knife_body pos [0,0,-0.194]) shifts to grasp_frame offset
    ≈ [-0.176, 0, -0.081] (mostly in -gf_x direction)

Strategy: sweep (sp, sr, sy, el) using the CURRENT model (euler=0), read
grasp_frame R_gf and origin, then analytically offset by R_gf @ blade_offset_in_gf
to get blade-center world position for the proposed new euler.

This script does NOT modify scene_robot.xml.
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import mujoco

_ROOT  = pathlib.Path(__file__).parent.parent
_SCENE = _ROOT / "assets" / "scene_robot.xml"

WM  = np.array([0.44, -0.30, 0.64])
B   = 1.1421   # knife_body Ry angle (radians)

# Blade-centre offset in knife_body coords (pos="0 0 -0.194"):
# After Ry(B): [0,0,-0.194] → [-0.194*sin(B), 0, -0.194*cos(B)]
BLADE_OFF_GF = np.array([-0.194 * np.sin(B), 0.0, -0.194 * np.cos(B)])
# ≈ [-0.176, 0, -0.081]

# Handle end in knife_body (-z end, at z=0 to -0.1): handle base at z=0
# After Ry(B): [0,0,0] → grasp_frame origin (unchanged)

print(f"blade-centre offset in grasp_frame: {BLADE_OFF_GF.round(4)}")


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

    body_gf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_frame")

    def fk(sp, sr=0.0, sy=0.0, el=0.0, rw=0.0):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qa_sp] = sp
        data.qpos[qa_sr] = sr
        data.qpos[qa_sy] = sy
        data.qpos[qa_el] = el
        data.qpos[qa_rw] = rw
        mujoco.mj_forward(model, data)
        R   = data.xmat[body_gf].reshape(3, 3)
        pos = data.xpos[body_gf].copy()
        # blade-centre world pos under proposed new knife_body euler
        blade_world = pos + R @ BLADE_OFF_GF
        # edge direction in world under proposed euler:
        # knife +x in gf coords after Ry(B): [cos(B), 0, -sin(B)]
        edge_in_gf  = np.array([np.cos(B), 0.0, -np.sin(B)])
        edge_world  = R @ edge_in_gf
        return blade_world, edge_world, pos

    # ── 1. Wide grid search ──────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("Blade-centre (new euler) world position  vs  (sp, sr, sy, el)")
    print(f"WM target: {WM}")
    print("=" * 80)
    print(f"{'sp':>5} {'sr':>5} {'sy':>5} {'el':>5} | "
          f"{'bc_x':>7} {'bc_y':>7} {'bc_z':>7} | "
          f"{'Δx':>6} {'Δy':>6} {'Δz':>6} | "
          f"{'edge_z':>7} | note")
    print("-" * 90)

    hits = []

    for sp in np.arange(-1.4, 1.0, 0.15):
        for sr in [0.0, -0.15, -0.30]:
            for sy in [0.0, -0.3, 0.3]:
                for el in np.arange(-1.2, 0.1, 0.15):
                    bc, edge, gf_pos = fk(sp, sr, sy, el)
                    dx = bc[0] - WM[0]
                    dy = bc[1] - WM[1]
                    dz = bc[2] - WM[2]
                    xy_d = np.sqrt(dx**2 + dy**2)
                    note = ""
                    if xy_d < 0.08 and abs(dz) < 0.12:
                        note = "<<< NEAR WM"
                        hits.append((sp, sr, sy, el, bc.copy(), edge.copy(), xy_d, dz))
                    elif xy_d < 0.12 and dz > 0.06 and dz < 0.25:
                        note = "  ↑ ABOVE WM"
                        hits.append((sp, sr, sy, el, bc.copy(), edge.copy(), xy_d, dz))
                    if note:
                        print(f"{sp:5.2f} {sr:5.2f} {sy:5.2f} {el:5.2f} | "
                              f"{bc[0]:7.3f} {bc[1]:7.3f} {bc[2]:7.3f} | "
                              f"{dx:6.3f} {dy:6.3f} {dz:6.3f} | "
                              f"{edge[2]:7.4f} | {note}")

    # ── 2. Summarise best candidates ─────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"Total candidates: {len(hits)}")
    # sort by (xy_dist, |dz|)
    hits.sort(key=lambda h: h[6] + 0.5 * abs(h[7]))
    print("\nTop 20 closest to WM (xy dist then |dz|):")
    print(f"{'sp':>5} {'sr':>5} {'sy':>5} {'el':>5} | "
          f"{'bc':>25} | xy_d | dz | edge_z")
    for h in hits[:20]:
        sp, sr, sy, el, bc, edge, xyd, dz = h
        print(f"{sp:5.2f} {sr:5.2f} {sy:5.2f} {el:5.2f} | "
              f"[{bc[0]:6.3f} {bc[1]:6.3f} {bc[2]:6.3f}] | "
              f"{xyd:.3f} | {dz:+.3f} | {edge[2]:7.4f}")

    # ── 3. Vertical sweep for best XY candidate ──────────────────────────
    if not hits:
        print("\nNo candidates found. Expanding search...")
        # Broader sweep focused on x alignment
        print("\nBlade-centre X values across sp (sr=0, sy=0, el=-0.5):")
        for sp in np.arange(-1.5, 1.5, 0.1):
            bc, edge, _ = fk(sp, sr=0.0, sy=0.0, el=-0.5)
            print(f"  sp={sp:5.2f}: bc=[{bc[0]:6.3f} {bc[1]:6.3f} {bc[2]:6.3f}]")
        return

    best = hits[0]
    sp_b, sr_b, sy_b, el_b = best[0], best[1], best[2], best[3]
    print(f"\n--- Vertical sweep around best candidate (sp={sp_b:.2f}, sr={sr_b:.2f}, sy={sy_b:.2f}) ---")
    print("Sweep el from -1.0 to 0.0 (arm lowering / raising):")
    print(f"{'el':>6} | {'bc_x':>7} {'bc_y':>7} {'bc_z':>7} | {'edge_z':>7} | note")
    for el in np.arange(-1.0, 0.05, 0.05):
        bc, edge, _ = fk(sp_b, sr_b, sy_b, el)
        dz = bc[2] - WM[2]
        note = "← CONTACT" if abs(dz) < 0.05 else ("↑ above" if dz > 0 else "↓ below")
        print(f"{el:6.2f} | {bc[0]:7.3f} {bc[1]:7.3f} {bc[2]:7.3f} | {edge[2]:7.4f} | {note}")

    # ── 4. Proposed trajectory waypoints ─────────────────────────────────
    print("\n" + "=" * 80)
    print("Proposed trajectory waypoints with new knife euler:")
    print("  'home'        : high-sp negative (arm raised behind/above)")
    print("  'approach_end': arm above WM (blade z > WM z + 0.12)")
    print("  'strike'      : blade at WM (blade z ≈ WM z)")
    print()

    # Find approach_end: blade above WM, xy aligned
    above = [(h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7])
             for h in hits if h[7] > 0.08 and h[6] < 0.08]
    if above:
        above.sort(key=lambda h: h[6])
        ae = above[0]
        print(f"  approach_end candidate: sp={ae[0]:.2f} sr={ae[1]:.2f} sy={ae[2]:.2f} el={ae[3]:.2f}")
        print(f"    blade world: {ae[4].round(3)}")
        print(f"    edge_z: {ae[5][2]:.4f}")

    # Find strike: blade at WM
    near = [(h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7])
            for h in hits if abs(h[7]) < 0.06 and h[6] < 0.06]
    if near:
        near.sort(key=lambda h: h[6] + abs(h[7]))
        st = near[0]
        print(f"\n  strike candidate:       sp={st[0]:.2f} sr={st[1]:.2f} sy={st[2]:.2f} el={st[3]:.2f}")
        print(f"    blade world: {st[4].round(3)}")
        print(f"    edge_z: {st[5][2]:.4f}")


if __name__ == "__main__":
    main()
