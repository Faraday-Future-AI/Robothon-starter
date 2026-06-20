"""Check fingertip distances during GraspNeedle execution."""

import mujoco
import numpy as np
from src.env.robot import build_scene_model
from src.skills import GraspNeedle


def get_body_position(model, data, body_name):
    """Get the position of a body by name."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None
    return data.xpos[body_id].copy()


# Create scene
print("Building scene...")
model = build_scene_model()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# Initialize skill
skill = GraspNeedle(model, data)
skill.initialize(target_pos=(0.38, -0.08, 0.48), duration=4.0)

print("\nRunning GraspNeedle skill...")
print("="*80)

dt = 0.002
last_phase = None

for step in range(2500):
    result = skill.tick(dt)
    mujoco.mj_step(model, data)
    
    current_phase = getattr(skill, '_phase', 'unknown')
    phase_progress = getattr(skill, '_phase_progress', 0.0)
    
    # Report phase transitions
    if current_phase != last_phase:
        print(f"\n[Step {step}] Phase transition: {last_phase} -> {current_phase}")
        last_phase = current_phase
    
    # During close phase, report distances every 10%
    if current_phase == "close":
        progress_pct = int(phase_progress * 10) * 10
        if progress_pct % 20 == 0 and abs(phase_progress - progress_pct/100.0) < 0.05:
            needle_pos = get_body_position(model, data, "needle")
            ff_pos = get_body_position(model, data, "hand_ff_distal")
            th_pos = get_body_position(model, data, "hand_th_distal")
            
            if all(x is not None for x in [needle_pos, ff_pos, th_pos]):
                dist_ff = np.linalg.norm(ff_pos - needle_pos)
                dist_th = np.linalg.norm(th_pos - needle_pos)
                
                print(f"  [{progress_pct}%] Needle: {needle_pos}, FF: {dist_ff*1000:.1f}mm, TH: {dist_th*1000:.1f}mm")
    
    if result and result.status.name in ('SUCCESS', 'FAILED'):
        print(f"\n[Step {step}] Skill ended: {result.status.name}")
        if result.message:
            print(f"  Message: {result.message}")
        break

print("\n" + "="*80)
print("Done.")
