"""De-risk probe: compile the scene, test IK reach across the table, gripper semantics,
and render one frame. Not part of the submission flow — a developer sanity check.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import mujoco
import imageio.v2 as imageio

from roboplay import scene
from roboplay.robot import Robot

spec = scene.base_spec()
m = spec.compile()
print("compiled OK  nq=%d nu=%d ngeom=%d" % (m.nq, m.nu, m.ngeom))
r = Robot(m)
r.reset()
print("home TCP:", np.round(r.tcp_pos(), 3), " table_h=", scene.TABLE_H)
print("tool z-axis (want ~[0,0,-1]):", np.round(r.tcp_mat()[:, 2], 2))

# Reach a grid of points on the table top (z just above surface).
z = scene.TABLE_H + 0.04
pts = [(x, y, z) for x in (0.25, 0.34, 0.45, 0.55) for y in (-0.2, 0.0, 0.2)]
ok = 0
for p in pts:
    q, reached = r.ik(p, point_down=True, q_init=scene.HOME_QPOS)
    # verify by forward-eval
    r.d.qpos[r.arm_qadr] = q
    mujoco.mj_forward(r.m, r.d)
    err = np.linalg.norm(r.tcp_pos() - np.array(p))
    zaxis = r.tcp_mat()[:, 2]
    print(f"  target {np.round(p,2)}  err={err*1000:5.1f}mm  down={np.round(zaxis,2)}  {'OK' if err<6e-3 else 'MISS'}")
    ok += err < 6e-3
print(f"reachable: {ok}/{len(pts)}")

# Gripper semantics.
r.reset()
r.gripper(False); r.hold(30); closed = r.finger_gap()
r.gripper(True);  r.hold(30); openg = r.finger_gap()
print(f"finger gap  closed={closed:.3f}  open={openg:.3f}")

# Render one frame from the arcade camera.
r.reset()
ren = mujoco.Renderer(m, 720, 1280)
ren.update_scene(r.d, scene.arcade_camera())
out = os.path.join(os.path.dirname(__file__), "_reach.png")
imageio.imwrite(out, ren.render())
print("frame ->", out)
