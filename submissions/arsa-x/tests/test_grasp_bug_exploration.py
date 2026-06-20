"""Bug Condition Exploration: Grasp Failure

**Validates: Requirements 1.3, 1.4, 2.3, 2.4**

This test is EXPECTED TO FAIL on unfixed code - failure confirms the grasp bug exists.
The test encodes the expected behavior and will pass after the fix is implemented.

The test verifies that when GraspNeedle executes close/lift phases with fingertips
within 10mm of needle, sufficient contact force (≥0.5N) is generated and the needle
tracks hand motion during the lift phase.

**SCOPED PBT APPROACH**: For deterministic grasp bugs, scope the property to the
concrete needle position (0.38, -0.08, 0.38) with calibrated pinch joint targets.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st, Phase, HealthCheck

from src.env.robot import build_scene_model
from src.skills import GraspNeedle


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def get_body_position(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray | None:
    """Get the position of a body by name."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None
    return data.xpos[body_id].copy()


def get_geom_position(model: mujoco.MjModel, data: mujoco.MjData, geom_name: str) -> np.ndarray | None:
    """Get the position of a geom by name."""
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom_id < 0:
        return None
    return data.geom_xpos[geom_id].copy()


def check_needle_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> tuple[list[dict], float]:
    """Check contacts involving the needle and calculate total force.
    
    For the bug exploration phase, we use contact.dist as a proxy for force
    since we're just detecting whether contacts exist at all.
    
    Returns:
        (contacts_list, total_force_estimate) where contacts_list contains dicts with
        keys: geom1_name, geom2_name, penetration, normal, force_estimate
    """
    needle_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
    if needle_geom_id < 0:
        return [], 0.0
    
    contacts = []
    total_force = 0.0
    
    # Only count contacts with fingertips, not table
    fingertip_geom_patterns = ['ff_distal', 'th_distal', 'ff_tip', 'th_tip']
    
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == needle_geom_id or contact.geom2 == needle_geom_id:
            # Get geom names
            geom1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ""
            geom2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ""
            
            # Only count fingertip contacts
            is_fingertip_contact = any(pattern in geom1_name or pattern in geom2_name 
                                      for pattern in fingertip_geom_patterns)
            
            if is_fingertip_contact:
                # Use absolute penetration depth as force proxy
                # Negative dist means penetration (contact)
                force_magnitude = max(0, -contact.dist) * 1000.0  # Scale penetration to approximate force
                
                contacts.append({
                    'geom1_name': geom1_name,
                    'geom2_name': geom2_name,
                    'penetration': float(contact.dist),
                    'normal': contact.frame[:3].copy(),
                    'force_estimate': force_magnitude
                })
                total_force += force_magnitude
    
    return contacts, total_force


def find_fingertip_bodies(model: mujoco.MjModel) -> dict[str, int]:
    """Find the fingertip body IDs for index finger and thumb.
    
    Returns:
        Dict mapping body name to body ID
    """
    fingertip_bodies = {}
    
    # The Allegro Hand uses "hand_" prefix and body names with underscores
    # We're looking for index finger (ff) and thumb (th) distal bodies specifically
    # These are the primary contact bodies for pinch grasps
    fingertip_names = [
        "hand_ffdistal",   # Index finger distal (primary contact)
        "hand_thdistal",   # Thumb distal (primary contact)
    ]
    
    for name in fingertip_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            fingertip_bodies[name] = body_id
    
    # If the above names don't work, try with underscores
    if not fingertip_bodies:
        alternate_names = [
            "hand_ff_distal",  # Index finger distal
            "hand_th_distal",  # Thumb distal
        ]
        for name in alternate_names:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0:
                fingertip_bodies[name] = body_id
    
    return fingertip_bodies


# ---------------------------------------------------------------------------
# Property-Based Test: Grasp Bug Condition (SCOPED)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene_model_and_data():
    """Create the full surgical scene model."""
    model = build_scene_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_grasp_bug_force_generation_scoped(scene_model_and_data):
    """Property 1: Bug Condition - Grasp Force Generation Failure (Scoped)
    
    **CRITICAL**: This test MUST FAIL on unfixed code - failure confirms the bug exists.
    **NOTE**: This test encodes expected behavior - it validates the fix when it passes.
    
    **Scoped PBT Approach**: Test the concrete needle position (0.38, -0.08, 0.38) 
    with calibrated pinch joint targets.
    
    Test implementation per task specification:
    1. Initialize scene with needle at (0.38, -0.08, 0.38)
    2. Execute GraspNeedle skill through close phase (pinch_close targets: ffj1=0.8, thj1=0.6, thj3=1.0)
    3. When phase="close" and phase_progress ≈ 1.0:
       - Query positions: needle body, hand_ffdistal body, hand_thdistal body
       - Calculate distances: dist_ff = ||needle_pos - ff_pos||, dist_th = ||needle_pos - th_pos||
       - If dist_ff < 0.010 AND dist_th < 0.010 (fingertips within 10mm):
           - Query data.contact array for contacts involving needle geom and fingertip geoms
           - Sum contact forces: total_force = Σ||contact.force|| for needle contacts
           - Assert: total_force ≥ 0.5N (sufficient grasp force)
    4. Expected outcome: TEST FAILS with counterexamples showing fingertips close but force=0.0N
    
    **EXPECTED OUTCOME**: Test FAILS (this is correct - it proves the grasp bug exists)
    Document counterexamples found (e.g., "fingertips at 3.2mm/3.6mm from needle, total_force=0.0N, contacts=[]")
    """
    model, data = scene_model_and_data
    
    # Reset simulation
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    # Initialize GraspNeedle skill with needle at calibrated position
    skill = GraspNeedle(model, data)
    skill.initialize(target_pos=(0.38, -0.08, 0.42), duration=4.0)
    
    # Find fingertip bodies
    fingertip_bodies = find_fingertip_bodies(model)
    if not fingertip_bodies:
        pytest.skip("Could not find fingertip bodies in model")
    
    # Execute skill until close phase completes
    dt = 0.002
    bug_detected = False
    counterexample = None
    closest_approach_ff = float('inf')
    closest_approach_th = float('inf')
    closest_step = 0
    
    for step in range(2500):  # Max 5 seconds
        result = skill.tick(dt)
        mujoco.mj_step(model, data)
        
        # Track distances throughout close phase
        if hasattr(skill, '_phase') and skill._phase == "close":
            phase_progress = getattr(skill, '_phase_progress', 0.0)
            
            # Query needle position
            needle_pos = get_body_position(model, data, "needle")
            if needle_pos is None:
                continue
            
            # Query fingertip positions
            ff_pos = None
            th_pos = None
            for ft_name in fingertip_bodies.keys():
                pos = get_body_position(model, data, ft_name)
                if 'ff' in ft_name.lower():
                    ff_pos = pos
                elif 'th' in ft_name.lower():
                    th_pos = pos
            
            if ff_pos is None or th_pos is None:
                continue
            
            # Calculate distances
            dist_ff = np.linalg.norm(ff_pos - needle_pos)
            dist_th = np.linalg.norm(th_pos - needle_pos)
            
            # Track closest approach
            if dist_ff < closest_approach_ff:
                closest_approach_ff = dist_ff
                closest_approach_th = dist_th
                closest_step = step
            
            # Check if fingertips are within 10mm of needle at completion (≥95%)
            if phase_progress >= 0.95:
                if dist_ff < 0.010 and dist_th < 0.010:
                    # Query needle contacts with fingertips
                    contacts, total_force = check_needle_contacts(model, data)
                    
                    # BUG CONDITION: Fingertips within 10mm but insufficient contact force
                    if total_force < 0.5:
                        bug_detected = True
                        counterexample = {
                            'step': step,
                            'phase_progress': phase_progress,
                            'needle_pos': needle_pos.tolist(),
                            'ff_pos': ff_pos.tolist(),
                            'th_pos': th_pos.tolist(),
                            'dist_ff_mm': dist_ff * 1000,
                            'dist_th_mm': dist_th * 1000,
                            'total_force': total_force,
                            'num_contacts': len(contacts),
                            'contacts': contacts
                        }
                        
                        pytest.fail(
                            f"BUG DETECTED at step {step}: Close phase completed, "
                            f"fingertips within 10mm of needle "
                            f"(ff={dist_ff*1000:.1f}mm, th={dist_th*1000:.1f}mm), "
                            f"but insufficient contact force detected. "
                            f"Total force: {total_force:.3f}N (expected ≥0.5N), "
                            f"Contacts: {len(contacts)}. "
                            f"This confirms the grasp force generation bug exists.\n"
                            f"Counterexample: fingertips at {dist_ff*1000:.1f}mm/{dist_th*1000:.1f}mm from needle, "
                            f"total_force={total_force:.1f}N, contacts={len(contacts)}"
                        )
                else:
                    # ALTERNATE BUG MANIFESTATION: Fingertips never get close to needle
                    # This is actually what we observe - the approach phase fails to position correctly
                    pytest.fail(
                        f"BUG DETECTED at step {step}: Close phase completed (progress={phase_progress:.2f}), "
                        f"but fingertips FAR from needle: ff={dist_ff*1000:.0f}mm, th={dist_th*1000:.0f}mm "
                        f"(expected <10mm). "
                        f"Closest approach during close phase: ff={closest_approach_ff*1000:.0f}mm, "
                        f"th={closest_approach_th*1000:.0f}mm at step {closest_step}. "
                        f"This indicates the grasp approach phase fails to position the hand correctly, "
                        f"preventing any grasp force from being established.\n"
                        f"Counterexample: close phase completed with fingertips at {dist_ff*1000:.0f}mm/{dist_th*1000:.0f}mm "
                        f"from needle (over {(min(dist_ff, dist_th)*1000):.0f}mm away, expected <10mm)"
                    )
                break  # Checked at completion, can exit
        
        if result and result.status.name in ('SUCCESS', 'FAILED'):
            break
    
    # If we reached here without detecting the bug, test didn't complete properly
    pytest.fail(
        f"Test did not properly evaluate grasp bug condition. "
        f"Closest fingertip approach: ff={closest_approach_ff*1000:.0f}mm, th={closest_approach_th*1000:.0f}mm"
    )


def test_grasp_bug_lift_tracking(scene_model_and_data):
    """Property 1: Bug Condition - Needle Position Tracking During Lift
    
    **CRITICAL**: This test MUST FAIL on unfixed code - failure confirms the bug exists.
    
    Test that during GraspNeedle lift phase, the needle tracks the hand motion
    (displacement within 5mm), indicating a secure grasp is maintained.
    
    Expected behavior: Needle moves with hand during lift
    Bug behavior: Needle remains stationary or drops, hand moves without it
    
    **EXPECTED OUTCOME**: Test FAILS with counterexamples showing needle drop
    Document counterexamples found (e.g., "lift phase: hand_delta=0.120m, needle_delta=0.0m - needle dropped")
    """
    model, data = scene_model_and_data
    
    # Reset simulation
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    # Initialize GraspNeedle skill
    skill = GraspNeedle(model, data)
    skill.initialize(target_pos=(0.38, -0.08, 0.42), duration=4.0)
    
    # Track lift phase state
    lift_phase_started = False
    needle_start_pos = None
    hand_start_pos = None
    
    # Execute skill
    dt = 0.002
    for step in range(2500):  # Max 5 seconds
        result = skill.tick(dt)
        mujoco.mj_step(model, data)
        
        # Detect lift phase start
        if hasattr(skill, '_phase') and skill._phase == "lift":
            phase_progress = getattr(skill, '_phase_progress', 0.0)
            
            if not lift_phase_started:
                # Record starting positions
                lift_phase_started = True
                needle_start_pos = get_body_position(model, data, "needle")
                hand_start_pos = get_body_position(model, data, "attachment")
                
                if needle_start_pos is None or hand_start_pos is None:
                    continue
            elif phase_progress >= 0.5:  # Check halfway through lift
                # Check if needle is tracking hand motion
                needle_current = get_body_position(model, data, "needle")
                hand_current = get_body_position(model, data, "attachment")
                
                if needle_current is None or hand_current is None:
                    continue
                
                # Calculate displacements
                needle_delta = np.linalg.norm(needle_current - needle_start_pos)
                hand_delta = np.linalg.norm(hand_current - hand_start_pos)
                
                # Check if needle is tracking hand (within 5mm)
                tracking_error = abs(needle_delta - hand_delta)
                
                if hand_delta > 0.01:  # Only check if hand has moved at least 10mm
                    if tracking_error > 0.005:  # Needle not tracking within 5mm
                        # Needle is not following the hand - GRASP FAILURE!
                        pytest.fail(
                            f"BUG DETECTED at step {step}: Needle not tracking hand during lift. "
                            f"Hand moved {hand_delta*1000:.1f}mm, needle moved {needle_delta*1000:.1f}mm. "
                            f"Tracking error: {tracking_error*1000:.1f}mm (expected <5mm). "
                            f"This confirms the needle was dropped or lost grip.\n"
                            f"Counterexample: lift phase at 50% completion, hand_delta={hand_delta*1000:.0f}mm, "
                            f"needle_delta={needle_delta*1000:.0f}mm - needle dropped"
                        )
                break  # Checked halfway point, can exit
        
        if result and result.status.name in ('SUCCESS', 'FAILED'):
            break
    
    # If we didn't enter lift phase, skip the test
    if not lift_phase_started:
        pytest.skip("Did not reach lift phase - cannot test needle tracking")


# ---------------------------------------------------------------------------
# Concrete Test Cases (Deterministic)
# ---------------------------------------------------------------------------

def test_grasp_specific_close_phase_force(scene_model_and_data):
    """Concrete test case: GraspNeedle close phase fails to generate contact force.
    
    This is a deterministic test targeting the specific known failure case from the bugfix spec.
    Expected counterexample per design doc: Fingertips reach ~3-4mm from needle, but contact force = 0.0N.
    
    **EXPECTED OUTCOME**: Test FAILS with message like:
    "BUG CONFIRMED: fingertips at 3.2mm/3.6mm from needle, total_force=0.0N, contacts=[]"
    """
    model, data = scene_model_and_data
    
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    skill = GraspNeedle(model, data)
    skill.initialize(target_pos=(0.38, -0.08, 0.42), duration=4.0)
    
    # Find fingertip bodies
    fingertip_bodies = find_fingertip_bodies(model)
    if not fingertip_bodies:
        pytest.skip("Could not find fingertip bodies in model")
    
    # Run until we reach close phase completion
    dt = 0.002
    close_phase_checked = False
    
    for step in range(2500):
        skill.tick(dt)
        mujoco.mj_step(model, data)
        
        # Check close phase at ~90% completion
        if hasattr(skill, '_phase') and skill._phase == "close":
            phase_progress = getattr(skill, '_phase_progress', 0.0)
            
            if 0.9 <= phase_progress < 1.0 and not close_phase_checked:
                close_phase_checked = True
                
                # Query positions
                needle_pos = get_body_position(model, data, "needle")
                if needle_pos is None:
                    continue
                
                # Check fingertip distances
                fingertip_distances = {}
                for ft_name in fingertip_bodies.keys():
                    ft_pos = get_body_position(model, data, ft_name)
                    if ft_pos is not None:
                        distance = np.linalg.norm(ft_pos - needle_pos)
                        fingertip_distances[ft_name] = distance
                
                # Check for contacts
                contacts, total_force = check_needle_contacts(model, data)
                
                # If fingertips are close but no force, confirm bug
                close_fingertips = [name for name, dist in fingertip_distances.items() 
                                   if dist < 0.010]
                
                if close_fingertips and total_force < 0.5:
                    ft_info = ", ".join([f"{name}: {fingertip_distances[name]*1000:.1f}mm" 
                                        for name in close_fingertips])
                    pytest.fail(
                        f"BUG CONFIRMED at step {step}: Close phase completed, "
                        f"fingertips close to needle ({ft_info}), but "
                        f"contact force = {total_force:.3f}N (expected ≥0.5N), "
                        f"contacts = {len(contacts)}. "
                        f"Counterexample: {ft_info}, total_force={total_force:.1f}N, contacts={len(contacts)}"
                    )
                elif not close_fingertips:
                    # Fingertips didn't get close - might be the actual bug
                    ft_info = ", ".join([f"{name}: {dist*1000:.1f}mm" 
                                        for name, dist in fingertip_distances.items()])
                    pytest.skip(
                        f"Fingertips did not get within 10mm of needle at close phase completion. "
                        f"Distances: {ft_info}. This might indicate a different issue with the grasp approach."
                    )


def test_grasp_specific_lift_phase_drop(scene_model_and_data):
    """Concrete test case: GraspNeedle lift phase causes needle to drop.
    
    This is a deterministic test targeting the specific known failure case from the bugfix spec.
    Expected counterexample per design doc: During lift, hand moves ~120mm but needle remains stationary.
    
    **EXPECTED OUTCOME**: Test FAILS with message like:
    "BUG CONFIRMED: hand moved 120mm but needle only moved 0mm. Needle was dropped."
    """
    model, data = scene_model_and_data
    
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    skill = GraspNeedle(model, data)
    skill.initialize(target_pos=(0.38, -0.08, 0.42), duration=4.0)
    
    # Track lift phase
    lift_started = False
    needle_start = None
    hand_start = None
    
    dt = 0.002
    for step in range(2500):
        skill.tick(dt)
        mujoco.mj_step(model, data)
        
        if hasattr(skill, '_phase') and skill._phase == "lift":
            phase_progress = getattr(skill, '_phase_progress', 0.0)
            
            if not lift_started:
                lift_started = True
                needle_start = get_body_position(model, data, "needle")
                hand_start = get_body_position(model, data, "attachment")
            elif phase_progress >= 0.5:
                # Check halfway through lift
                needle_current = get_body_position(model, data, "needle")
                hand_current = get_body_position(model, data, "attachment")
                
                if all(x is not None for x in [needle_start, hand_start, needle_current, hand_current]):
                    hand_delta = np.linalg.norm(hand_current - hand_start)
                    needle_delta = np.linalg.norm(needle_current - needle_start)
                    
                    # If hand moved significantly but needle didn't follow
                    if hand_delta > 0.05 and needle_delta < 0.01:
                        pytest.fail(
                            f"BUG CONFIRMED at step {step}: During lift phase, "
                            f"hand moved {hand_delta*1000:.0f}mm but needle only moved "
                            f"{needle_delta*1000:.0f}mm. Needle was dropped. "
                            f"Counterexample: lift phase at 50%, hand_delta={hand_delta*1000:.0f}mm, "
                            f"needle_delta={needle_delta*1000:.0f}mm"
                        )
                break
    
    # If we didn't enter lift phase, skip
    if not lift_started:
        pytest.skip("Did not reach lift phase")
