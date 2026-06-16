"""Minimal runnable MuJoCo demo for Robothon 2026 submission-flow test.

Loads a tiny inline MJCF scene (a free-falling box on a plane) and steps the
physics for a moment, printing the box height so you can confirm MuJoCo runs.

Run:
    python3 -m pip install mujoco
    python3 demo.py
"""

import mujoco

MJCF = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="box" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" rgba="0.2 0.6 1 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(MJCF)
    data = mujoco.MjData(model)
    for step in range(200):
        mujoco.mj_step(model, data)
        if step % 50 == 0:
            print(f"step {step:3d}  box z = {data.qpos[2]:.3f}")
    print("MuJoCo OK — box settled at z =", round(float(data.qpos[2]), 3))


if __name__ == "__main__":
    main()
