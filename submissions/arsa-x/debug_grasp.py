"""Debug script to observe grasp behavior."""
import mujoco
import numpy as np
from src.env.robot import build_scene_model
from src.skills import GraspNeedle

def get_body_position(model, data, body_name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None
    return data.xpos[body_id].copy()

# Build scene
model = build_scene_model()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# Initialize skill
skill = GraspNeedle(model, data)
skill.initialize(duration=4.0)

# Run and observe
dt = 0.002
for step in range(2000):
    skill.tick(dt)
    mujoco.mj_step(model, data)
    
    if hasattr(skill, '_phase'):
        phase = skill._phase
        progress = getattr(skill, '_phase_progress', 0.0)
        
        # Log at key moments
        if phase == "close" and 0.85 <= progress <= 0.95:
            needle_pos = get_body_position(model, data, "needle")
            ff_tip_pos = get_body_position(model, data, "hand_ff_tip")
            th_tip_pos = get_body_position(model, data, "hand_th_tip")
            
            if all(x is not None for x in [needle_pos, ff_tip_pos, th_tip_pos]):
                ff_dist = np.linalg.norm(ff_tip_pos - needle_pos)
                th_dist = np.linalg.norm(th_tip_pos - needle_pos)
                
                print(f"\nStep {step}, phase={phase}, progress={progress:.2f}")
                print(f"  Needle pos: {needle_pos}")
                print(f"  FF tip pos: {ff_tip_pos}, distance: {ff_dist*1000:.1f}mm")
                print(f"  TH tip pos: {th_tip_pos}, distance: {th_dist*1000:.1f}mm")
                
                # Check contacts
                needle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
                print(f"  Total contacts in scene: {data.ncon}")
                
                needle_contacts = []
                for i in range(data.ncon):
                    contact = data.contact[i]
                    if contact.geom1 == needle_geom_id or contact.geom2 == needle_geom_id:
                        g1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
                        g2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
                        needle_contacts.append((g1_name, g2_name, contact.dist))
                
                print(f"  Needle contacts: {len(needle_contacts)}")
                for g1, g2, dist in needle_contacts:
                    print(f"    {g1} <-> {g2}, dist={dist:.6f}")
        
        elif phase == "lift" and progress >= 0.5:
            # Check at mid-lift
            needle_pos = get_body_position(model, data, "needle")
            hand_pos = get_body_position(model, data, "attachment")
            
            if needle_pos is not None and hand_pos is not None:
                print(f"\nStep {step}, phase=lift, progress={progress:.2f}")
                print(f"  Needle pos: {needle_pos}")
                print(f"  Hand pos: {hand_pos}")
            break

print("\nDone.")
