"""Bug Condition Exploration: Collision Detection Failure

**Validates: Requirements 1.1, 1.2, 2.1, 2.2**

This test is EXPECTED TO FAIL on unfixed code - failure confirms the collision bug exists.
The test encodes the expected behavior and will pass after the fix is implemented.

The test verifies that when robot arm geoms (link3 through link7, Allegro Hand bodies)
occupy spatial coordinates overlapping the table_top geom bounding box, contacts are
generated in the data.contact array.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st, Phase, HealthCheck

from src.env.robot import build_scene_model
from src.skills import StabilizeTissue, GraspNeedle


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


def check_contacts_between(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom1_name: str,
    geom2_name: str
) -> list[dict]:
    """Check if contacts exist between two geoms.
    
    Returns:
        List of contact info dicts with keys: penetration, normal, force
    """
    geom1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom1_name)
    geom2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom2_name)
    
    if geom1_id < 0 or geom2_id < 0:
        return []
    
    contacts = []
    for i in range(data.ncon):
        contact = data.contact[i]
        if ((contact.geom1 == geom1_id and contact.geom2 == geom2_id) or
            (contact.geom1 == geom2_id and contact.geom2 == geom1_id)):
            contacts.append({
                'penetration': float(contact.dist),
                'normal': contact.frame[:3].copy(),
                'force': np.linalg.norm(contact.frame[3:6]) if hasattr(contact, 'frame') else 0.0
            })
    return contacts


def is_arm_geom_penetrating_table(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_geom_name: str,
    table_surface_z: float = 0.365,
    table_x_range: tuple[float, float] = (0.15, 0.85),
    table_y_range: tuple[float, float] = (-0.25, 0.25)
) -> tuple[bool, float]:
    """Check if an arm geom is penetrating the table surface.
    
    Returns:
        (is_penetrating, penetration_depth) tuple
    """
    geom_pos = get_geom_position(model, data, arm_geom_name)
    if geom_pos is None:
        return False, 0.0
    
    x, y, z = geom_pos
    
    # Check if geom is in the table's XY footprint and below the surface
    if (table_x_range[0] <= x <= table_x_range[1] and
        table_y_range[0] <= y <= table_y_range[1] and
        z < table_surface_z):
        penetration = table_surface_z - z
        return True, penetration
    
    return False, 0.0


# ---------------------------------------------------------------------------
# Property-Based Test: Collision Detection Bug Condition
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene_model_and_data():
    """Create the full surgical scene model."""
    model = build_scene_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    phases=[Phase.generate, Phase.target]
)
@given(
    # Use a small range of timesteps to keep the test focused on known collision scenarios
    timesteps=st.integers(min_value=50, max_value=500)
)
def test_collision_bug_stabilize_tissue(scene_model_and_data, timesteps):
    """Property 1: Bug Condition - Collision Detection Failure (StabilizeTissue)
    
    **CRITICAL**: This test MUST FAIL on unfixed code - failure confirms the bug exists.
    **NOTE**: This test encodes expected behavior - it validates the fix when it passes.
    
    Test that when robot arm geoms occupy spatial coordinates overlapping table_top
    geom bounding box, contacts are generated in data.contact array.
    
    Test implementation:
    - Initialize scene with robot at (0.08, 0.0, 0.0), table_top at (0.5, 0.0, 0.35)
    - Execute StabilizeTissue skill to trigger arm-table proximity
    - For each timestep, query arm geom positions
    - For arm geoms with z < 0.365 (table surface) AND x ∈ [0.15, 0.85] AND y ∈ [-0.25, 0.25]:
        - Query data.contact array for contacts between arm geom and table_top geom
        - Assert: len(contacts) > 0 (contacts generated)
        - Assert: contact normal points upward (+z direction)
        - Assert: penetration depth < 0.001m (1mm solver tolerance)
    
    **EXPECTED OUTCOME**: Test FAILS (this is correct - it proves the collision bug exists)
    """
    model, data = scene_model_and_data
    
    # Reset simulation
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    # Initialize StabilizeTissue skill
    skill = StabilizeTissue(model, data)
    skill.initialize(duration=2.0)
    
    # Track penetration cases
    penetrations_found = []
    
    # Execute skill for specified timesteps
    dt = 0.002  # 2ms timestep from scene config
    for step in range(timesteps):
        # Tick the skill
        result = skill.tick(dt)
        
        # Advance physics
        mujoco.mj_step(model, data)
        
        # Check critical arm geoms that might collide with table
        arm_geom_names = [
            "link5_collision",
            "link6_collision", 
            "link7_collision",
            "hand_base",
        ]
        
        # For each arm geom, check for penetration
        for geom_name in arm_geom_names:
            is_penetrating, penetration_depth = is_arm_geom_penetrating_table(
                model, data, geom_name
            )
            
            if is_penetrating:
                # Geom is penetrating table - check if contacts exist
                contacts = check_contacts_between(model, data, geom_name, "table_top")
                
                # Record this penetration case
                geom_pos = get_geom_position(model, data, geom_name)
                penetrations_found.append({
                    'step': step,
                    'geom': geom_name,
                    'position': geom_pos,
                    'penetration_depth': penetration_depth,
                    'contacts': contacts,
                    'num_contacts': len(contacts)
                })
                
                # CRITICAL ASSERTION: Contacts MUST exist when penetration occurs
                # This will FAIL on unfixed code (proving the bug exists)
                if len(contacts) > 0:
                    # Verify contact properties
                    for contact in contacts:
                        # Contact normal should point upward (+z direction)
                        assert contact['normal'][2] > 0.5, \
                            f"Contact normal should point upward, got {contact['normal']}"
                        
                        # Penetration should be within solver tolerance (1mm)
                        assert abs(contact['penetration']) < 0.001, \
                            f"Penetration {contact['penetration']}m exceeds 1mm tolerance"
                else:
                    # NO CONTACTS GENERATED - This is the BUG!
                    # On unfixed code, this assertion will fail, confirming the bug exists
                    pytest.fail(
                        f"BUG DETECTED at step {step}: {geom_name} penetrating table by "
                        f"{penetration_depth:.4f}m at position {geom_pos}, but NO contacts generated. "
                        f"This confirms the collision detection bug exists."
                    )
        
        # Stop if skill completed
        if result and result.status.name in ('SUCCESS', 'FAILED'):
            break
    
    # If we found penetrations without contacts, the bug is confirmed
    if penetrations_found:
        failed_cases = [p for p in penetrations_found if p['num_contacts'] == 0]
        if failed_cases:
            # Format counterexample message
            counterexamples = "\n".join([
                f"  - Step {p['step']}: {p['geom']} at z={p['position'][2]:.3f}, "
                f"penetration={p['penetration_depth']:.4f}m, contacts={p['num_contacts']}"
                for p in failed_cases[:3]  # Show first 3 examples
            ])
            pytest.fail(
                f"Collision bug confirmed: {len(failed_cases)} penetrations without contacts found:\n"
                f"{counterexamples}\n"
                f"Total penetrations: {len(penetrations_found)}, "
                f"Failed: {len(failed_cases)}"
            )


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    phases=[Phase.generate, Phase.target]
)
@given(
    timesteps=st.integers(min_value=50, max_value=800)
)
def test_collision_bug_grasp_needle_approach(scene_model_and_data, timesteps):
    """Property 1: Bug Condition - Collision Detection Failure (GraspNeedle)
    
    **CRITICAL**: This test MUST FAIL on unfixed code - failure confirms the bug exists.
    
    Test that during GraspNeedle approach phase, when the attachment body (hand palm)
    or arm links descend toward the table surface, collision detection prevents penetration.
    
    Expected behavior: Collision with table_top geom stops motion at z≥0.365
    Bug behavior: Links pass through table, no contact generated
    
    **EXPECTED OUTCOME**: Test FAILS with counterexamples showing penetration without contacts
    """
    model, data = scene_model_and_data
    
    # Reset simulation  
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    # Initialize GraspNeedle skill
    skill = GraspNeedle(model, data)
    skill.initialize(duration=4.0)
    
    penetrations_found = []
    
    # Execute skill
    dt = 0.002
    for step in range(min(timesteps, 2000)):  # Cap at 2000 steps (4 seconds)
        result = skill.tick(dt)
        mujoco.mj_step(model, data)
        
        # Check attachment body and nearby arm links
        critical_bodies = [
            "attachment",
            "link5",
            "link6", 
            "link7",
        ]
        
        for body_name in critical_bodies:
            body_pos = get_body_position(model, data, body_name)
            if body_pos is None:
                continue
            
            x, y, z = body_pos
            table_surface_z = 0.365
            
            # Check if body is below table surface and in table footprint
            # Only check for ACTUAL penetration (z < table_surface_z), not clearance zone
            if (0.15 <= x <= 0.85 and -0.25 <= y <= 0.25 and z < table_surface_z):
                # Body is penetrating table surface
                # Find geoms associated with this body
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                
                # Check for contacts involving this body's geoms with table_top
                has_contact = False
                for geom_id in range(model.ngeom):
                    if model.geom_bodyid[geom_id] == body_id:
                        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                        if geom_name:
                            contacts = check_contacts_between(model, data, geom_name, "table_top")
                            if contacts:
                                has_contact = True
                                break
                
                if not has_contact:
                    # Penetration without contact - BUG!
                    penetrations_found.append({
                        'step': step,
                        'body': body_name,
                        'position': body_pos,
                        'penetration_depth': table_surface_z - z,
                        'has_contact': has_contact
                    })
                    
                    pytest.fail(
                        f"BUG DETECTED at step {step}: {body_name} penetrated table surface at "
                        f"z={z:.3f} (table surface at z={table_surface_z}), "
                        f"penetration={table_surface_z - z:.4f}m, but NO contacts generated."
                    )
        
        if result and result.status.name in ('SUCCESS', 'FAILED'):
            break
    
    # Report if penetrations found
    if penetrations_found:
        counterexamples = "\n".join([
            f"  - Step {p['step']}: {p['body']} at z={p['position'][2]:.3f}, "
            f"penetration={p['penetration_depth']:.4f}m"
            for p in penetrations_found[:3]
        ])
        pytest.fail(
            f"Collision bug confirmed: {len(penetrations_found)} penetrations without contacts:\n"
            f"{counterexamples}"
        )


# ---------------------------------------------------------------------------
# Concrete Test Cases (Deterministic)
# ---------------------------------------------------------------------------

def test_collision_specific_stabilize_tissue_penetration(scene_model_and_data):
    """Concrete test case: StabilizeTissue causes link6 to penetrate table.
    
    This is a deterministic test targeting a specific known failure case.
    Expected: link6 reaches z=0.345 (20mm below table surface) with no collision response.
    """
    model, data = scene_model_and_data
    
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    
    skill = StabilizeTissue(model, data)
    skill.initialize(duration=2.0)
    
    # Run for 1 second (500 steps)
    dt = 0.002
    penetration_detected = False
    
    for step in range(500):
        skill.tick(dt)
        mujoco.mj_step(model, data)
        
        # Check link6 position
        link6_pos = get_body_position(model, data, "link6")
        if link6_pos is not None:
            z = link6_pos[2]
            if z < 0.365:
                # link6 is below table surface
                # Check for contacts
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link6")
                has_contact = False
                
                for geom_id in range(model.ngeom):
                    if model.geom_bodyid[geom_id] == body_id:
                        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                        if geom_name:
                            contacts = check_contacts_between(model, data, geom_name, "table_top")
                            if contacts:
                                has_contact = True
                                break
                
                if not has_contact:
                    penetration_detected = True
                    pytest.fail(
                        f"BUG CONFIRMED: link6 penetrated table at step {step}, "
                        f"z={z:.3f}, penetration={0.365 - z:.4f}m, NO contacts generated"
                    )
    
    # If no penetration detected in this run, the test passes
    # (which might happen if the collision is fixed, or if the motion didn't trigger it)
    # This is acceptable for exploration tests
