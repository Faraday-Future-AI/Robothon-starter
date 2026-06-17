import mujoco
import numpy as np

xml = open('scene_leap_task.xml').read()
xml = xml.replace('quat="0 1 0 0"', 'quat="0.707 0 -0.707 0"')
xml = xml.replace('pos="-0.075 -0.015 0.268"', 'pos="-0.08 -0.023 0.263"')
xml = xml.replace('pos="-0.070 0.023 0.268"', 'pos="-0.08 0.023 0.263"')
xml = xml.replace('pos="-0.070 0.068 0.268"', 'pos="-0.08 0.068 0.263"')
open('test_scene_temp.xml', 'w').write(xml)

model = mujoco.MjModel.from_xml_path('test_scene_temp.xml')

# Test full finger curl
for finger_name, joint_indices in [
    ('Index', [0, 1, 2, 3]),
    ('Middle', [4, 5, 6, 7]),
    ('Ring', [8, 9, 10, 11]),
    ('Thumb', [12, 13, 14, 15]),
]:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    
    # All ctrl = open (0)
    # Set target finger joints to curl values
    for ji in joint_indices:
        if ji < 12:  # fingers
            if ji % 4 == 0:  # MCP
                data.ctrl[ji] = 1.8
            elif ji % 4 == 2:  # PIP
                data.ctrl[ji] = 1.5
            elif ji % 4 == 3:  # DIP
                data.ctrl[ji] = 1.5
            # ROT stays 0
        else:  # thumb
            thumb_vals = {12: 1.5, 13: 1.5, 14: 1.8, 15: 1.2}
            if ji in thumb_vals:
                data.ctrl[ji] = thumb_vals[ji]
    
    for i in range(300):
        mujoco.mj_step(model, data)
    
    # Get fingertip position
    tip_names = {0: 'if_ds', 4: 'mf_ds', 8: 'rf_ds', 12: 'th_ds'}
    tip_name = tip_names[joint_indices[0]]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tip_name)
    print(f'{finger_name} curled: tip at {data.xpos[bid]}')

# Also test uncurled
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)
for i in range(300):
    mujoco.mj_step(model, data)
print(f'\nAll open (ctrl=0):')
for finger, tip_name in [('Index', 'if_ds'), ('Middle', 'mf_ds'), ('Ring', 'rf_ds'), ('Thumb', 'th_ds')]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tip_name)
    print(f'  {finger} tip at {data.xpos[bid]}')

import os
os.remove('test_scene_temp.xml')
