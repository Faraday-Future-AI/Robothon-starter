"""Inspect body names in the scene model."""
import mujoco
from src.env.robot import build_scene_model

model = build_scene_model()

print("Bodies with 'hand' in name:")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if name and 'hand' in name.lower():
        print(f"  {i}: {name}")

print("\nBodies with 'finger' or 'thumb' in name:")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if name and ('finger' in name.lower() or 'thumb' in name.lower()):
        print(f"  {i}: {name}")

print("\nAll bodies containing 'ff' or 'th' (Allegro naming):")
for i in range(model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if name and ('_ff' in name or '_th' in name or name.startswith('hand_ff') or name.startswith('hand_th')):
        print(f"  {i}: {name}")
