"""Probe the combined model: body names, fingertip geoms, reachability."""
import numpy as np
import mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_JOINTS

m = build_scene_model()
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

print("=== hand / finger bodies ===")
for i in range(m.nbody):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
    if name and ("hand" in name or "palm" in name or "base" in name or "attach" in name):
        print(f"  body {i:2d} {name:28s} pos={d.xpos[i]}")

print("=== needle / holder bodies ===")
for nm in ("needle", "needle_holder"):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    if bid >= 0:
        print(f"  {nm}: bid={bid} pos={d.xpos[bid]}")

print("=== fingertip distal bodies positions at home ===")
for nm in ("hand_ff_distal", "hand_mf_distal", "hand_rf_distal", "hand_th_distal",
           "hand_ff_proximal", "hand_th_proximal"):
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    if bid >= 0:
        print(f"  {nm:20s} pos={d.xpos[bid]}")

# attachment (EE) body
bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "attachment")
print(f"=== EE 'attachment' pos at home = {d.xpos[bid] if bid>=0 else 'N/A'}")

print("=== geoms on distal finger bodies (collision?) ===")
for i in range(m.ngeom):
    gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
    bid = m.geom_bodyid[i]
    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
    if bname and "distal" in bname:
        print(f"  geom {gname} body={bname} contype={m.geom_contype[i]} conaff={m.geom_conaffinity[i]} type={m.geom_type[i]} size={m.geom_size[i]}")

print("=== actuator force ranges (hand) ===")
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0])
    jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn and jn.startswith("hand_"):
        print(f"  act {i:2d} {jn:12s} forcerange={m.actuator_forcerange[i]} ctrlrange={m.actuator_ctrlrange[i]} gainprm={m.actuator_gainprm[i][:3]}")
