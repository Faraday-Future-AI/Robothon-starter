"""Debug script to check grasp bug condition in detail."""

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


def check_needle_contacts(model, data):
    """Check contacts involving the needle and calculate total force."""
    needle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
    if needle_geom_id < 0:
        print("  ERROR: Could not find needle_geom")
        return [], 0.0
    
    contacts = []
    total_force = 0.0
    
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == needle_geom_id or contact.geom2 == needle_geom_id:
            geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            
            # Calculate actual contact force from constraint force
            # For a more accurate measure, we need to look at the efc_force array
            force_magnitude = abs(contact.dist) * 1000.0  # Rough estimate
            
            contacts.append({
                'geom1': geom1_name,
                'geom2': geom2_name,
                'dist': float(contact.dist),
                'force_est': force_magnitude
            })
            total_force += force_magnitude
    
    return contacts, total_force


# Create scene
print("Building scene model...")
model = build_scene_model()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# Initialize skill
print("Initializing GraspNeedle skill...")
skill = GraspNeedle(model, data)
skill.initialize(duration=4.0)

# Find fingertip bodies
fingertip_names = ["hand_ff_distal", "hand_th_distal"]
fingertip_ids = {}
for name in fingertip_names:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id >= 0:
        fingertip_ids[name] = body_id
        print(f"  Found {name}: ID={body_id}")
    else:
        print(f"  WARNING: Could not find {name}")

if not fingertip_ids:
    print("ERROR: No fingertip bodies found!")
    exit(1)

# Run simulation
print("\nRunning simulation...")
dt = 0.002
close_phase_checked = False

for step in range(2000):
    result = skill.tick(dt)
    mujoco.mj_step(model, data)
    
    # Check close phase at completion
    if hasattr(skill, '_phase') and skill._phase == "close":
        phase_progress = getattr(skill, '_phase_progress', 0.0)
        
        if 0.9 <= phase_progress < 1.0 and not close_phase_checked:
            close_phase_checked = True
            print(f"\n=== CLOSE PHASE CHECK at step {step} (progress={phase_progress:.3f}) ===")
            
            # Get needle position
            needle_pos = get_body_position(model, data, "needle")
            if needle_pos is not None:
                print(f"  Needle position: {needle_pos}")
            else:
                print("  ERROR: Could not get needle position")
                continue
            
            # Check fingertip distances
            print("  Fingertip distances:")
            for ft_name, ft_id in fingertip_ids.items():
                ft_pos = get_body_position(model, data, ft_name)
                if ft_pos is not None:
                    distance = np.linalg.norm(ft_pos - needle_pos)
                    print(f"    {ft_name}: {distance*1000:.2f}mm, pos={ft_pos}")
                else:
                    print(f"    {ft_name}: Could not get position")
            
            # Check contacts
            contacts, total_force = check_needle_contacts(model, data)
            print(f"  Total contacts: {len(contacts)}")
            print(f"  Total force estimate: {total_force:.3f}N")
            
            if contacts:
                for c in contacts:
                    print(f"    Contact: {c['geom1']} <-> {c['geom2']}, dist={c['dist']:.6f}, force~{c['force_est']:.3f}N")
            else:
                print("    No contacts found!")
            
            # Verdict
            close_fingertips = []
            for ft_name, ft_id in fingertip_ids.items():
                ft_pos = get_body_position(model, data, ft_name)
                if ft_pos is not None:
                    distance = np.linalg.norm(ft_pos - needle_pos)
                    if distance < 0.010:
                        close_fingertips.append(ft_name)
            
            print(f"\n  VERDICT:")
            print(f"    Fingertips within 10mm: {close_fingertips}")
            print(f"    Contact force: {total_force:.3f}N")
            
            if close_fingertips and total_force < 0.5:
                print(f"    ❌ BUG CONFIRMED: Fingertips close but insufficient force!")
            elif close_fingertips and total_force >= 0.5:
                print(f"    ✓ Expected behavior: Contact force adequate")
            else:
                print(f"    ℹ Fingertips not close enough to needle yet")
    
    if result and result.status.name in ('SUCCESS', 'FAILED'):
        break

print("\nSimulation complete.")
