"""Debug contact forces on the needle holder."""
import mujoco
import numpy as np
from src.env.robot import build_scene_model, ARSALRobot

m = build_scene_model()
d = mujoco.MjData(m)
r = ARSALRobot(m, d)

r.set_panda_pose({
    'joint1': 0.0, 'joint2': -0.50, 'joint3': 0.0,
    'joint4': -2.70, 'joint5': -0.60, 'joint6': 2.00, 'joint7': 0.50,
})
r.set_allegro_close()
mujoco.mj_forward(m, d)
for _ in range(500):
    mujoco.mj_step(m, d)

print(f"Total contacts: {d.ncon}")

holder_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "holder_geom")
print(f"holder_geom id: {holder_geom_id}")

# Find all contacts involving the holder
for i in range(d.ncon):
    c = d.contact[i]
    g1_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom_{c.geom1}"
    g2_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom_{c.geom2}"
    if "holder" in g1_name or "holder" in g2_name:
        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)
        print(f"  Contact {i}: {g1_name} <-> {g2_name}")
        print(f"    dist={c.dist*1000:.2f}mm, normal_force={force[0]:.4f}N")

# Also check tactile sensor values
print("\nTactile sensors:")
for fn in ['index', 'middle', 'ring', 'thumb']:
    sname = f'tactile_{fn}'
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, sname)
    if sid >= 0:
        adr = m.sensor_adr[sid]
        val = float(d.sensordata[adr])
        print(f"  {sname}: {val:.4f}")
    else:
        print(f"  {sname}: NOT FOUND")

# Check which body the sensor sites are on
print("\nSensor sites:")
for fn in ['index', 'middle', 'ring', 'thumb']:
    sname = f'tactile_site_{fn}'
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, sname)
    if sid >= 0:
        body_id = m.site_bodyid[sid]
        body_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        print(f"  {sname}: on body {body_name} at pos {d.site_xpos[sid]}")
    else:
        print(f"  {sname}: NOT FOUND")
