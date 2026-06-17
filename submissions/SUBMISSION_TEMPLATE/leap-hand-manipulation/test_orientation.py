import mujoco
import numpy as np

xml = open('scene_leap_task.xml').read()
# Change quat to -90deg about y (fingers point in +x, across the table)
xml = xml.replace('quat="0 1 0 0"', 'quat="0.707 0 -0.707 0"')
# Update sphere positions
xml = xml.replace('pos="-0.075 -0.015 0.268"', 'pos="-0.08 -0.023 0.263"')
xml = xml.replace('pos="-0.070 0.023 0.268"', 'pos="-0.08 0.023 0.263"')
xml = xml.replace('pos="-0.070 0.068 0.268"', 'pos="-0.08 0.068 0.263"')
open('test_scene_temp.xml', 'w').write(xml)

model = mujoco.MjModel.from_xml_path('test_scene_temp.xml')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print('=== Fingertip positions ===')
for finger in ['if_ds', 'mf_ds', 'rf_ds', 'th_ds']:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, finger)
    print(f'{finger}: xpos={data.xpos[bid]}')

print()
print('=== Sphere positions ===')
for sphere in ['red_sphere', 'green_sphere', 'blue_sphere']:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sphere)
    print(f'{sphere}: xpos={data.xpos[bid]}')

sphere_contacts = 0
for i in range(data.ncon):
    c = data.contact[i]
    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ''
    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ''
    if 'sphere' in g1 or 'sphere' in g2:
        print(f'Sphere contact: {g1} <-> {g2}, dist={c.dist:.6f}')
        sphere_contacts += 1

print(f'\nSphere contacts: {sphere_contacts}')

for i in range(2000):
    mujoco.mj_step(model, data)

print()
print('=== After 2000 steps ===')
for sphere in ['red_sphere', 'green_sphere', 'blue_sphere']:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, sphere)
    pos = data.xpos[bid]
    vel = np.linalg.norm(data.cvel[bid][:3])
    print(f'{sphere}: xpos={pos}, speed={vel:.6f}')

# Now test curl direction
data2 = mujoco.MjData(model)
mujoco.mj_resetData(model, data2)
data2.ctrl[0] = 1.5  # if_mcp positive = flex
for i in range(200):
    mujoco.mj_step(model, data2)
if_ds_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'if_ds')
print(f'\nWith if_mcp=1.5: if_ds={data2.xpos[if_ds_id]}')

import os
os.remove('test_scene_temp.xml')
