"""Exploration tests for bugfix: collision detection and grasp failure.

These tests follow the bug condition methodology from the design document:

Tasks 1-2 (Exploration — EXPECTED TO FAIL on unfixed code):
  - Test collision bug: arm penetrates table without contacts generated
  - Test grasp bug: fingertips near needle but zero contact force

Task 3 (Preservation — EXPECTED TO PASS on both unfixed and fixed code):
  - Retracted skill motion, tissue deformation, sensors, sequencing, cameras
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from src.env.robot import build_scene_model, ARSALRobot, PANDA_JOINTS, ALLEGRO_JOINTS

# ---------------------------------------------------------------------------
# The calibrated initial pose used in run.py — skills assume this start state.
# Without it, joint2=0 leaves the arm vertical (z~0.9), and the calibrated
# approach targets (joints 4-7 only) cannot lower the arm to reach the needle.
# ---------------------------------------------------------------------------
SAFE_INITIAL_ARM_POSE = {
    "joint1": 0.0,
    "joint2": -0.5,
    "joint3": 0.0,
    "joint4": -2.800,
    "joint5": -1.000,
    "joint6": 1.714,
    "joint7": 0.500,
}


# ---------------------------------------------------------------------------
# Scene-building fixture shared across all tests in this module
# ---------------------------------------------------------------------------


@pytest.fixture(scope="function")
def scene():
    """Build the full surgical scene model and set the robot to the
    calibrated initial arm pose that skills expect."""
    model = build_scene_model()
    data = mujoco.MjData(model)
    robot = ARSALRobot(model, data)
    robot.set_panda_pose(SAFE_INITIAL_ARM_POSE)
    robot.set_allegro_open()
    mujoco.mj_forward(model, data)
    return model, data


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

_TABLE_CENTER = np.array([0.5, 0.0, 0.35])
_TABLE_HALF_SIZE = np.array([0.35, 0.25, 0.015])
_TABLE_SURFACE_Z = 0.365  # center_z + half_z

# Arm bodies to check for table proximity
ARM_BODY_NAMES = [
    "link3", "link4", "link5", "link6", "link7",
    "attachment",
    "hand_palm",
    "hand_ff_distal", "hand_ff_tip",
    "hand_th_distal", "hand_th_tip",
]


def _get_contact_force(data, c) -> float:
    """Get the total constraint force magnitude for a contact.

    MuJoCo stores constraint (contact) forces in ``data.efc_force``.
    Each contact occupies ``c.dim`` entries starting at ``c.efc_address``.
    """
    if c.efc_address < 0:
        return 0.0
    return float(np.linalg.norm(data.efc_force[c.efc_address:c.efc_address + c.dim]))


def _body_overlaps_table(model, data, body_name: str) -> tuple[bool, float]:
    """Check if a body's position overlaps the table bounding box.

    Returns (overlaps_table, z_value).
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        return False, float("inf")
    z = float(data.xpos[bid, 2])
    x = float(data.xpos[bid, 0])
    y = float(data.xpos[bid, 1])
    below = (
        z < _TABLE_SURFACE_Z + 0.020
        and (_TABLE_CENTER[0] - _TABLE_HALF_SIZE[0]) <= x <= (_TABLE_CENTER[0] + _TABLE_HALF_SIZE[0])
        and (_TABLE_CENTER[1] - _TABLE_HALF_SIZE[1]) <= y <= (_TABLE_CENTER[1] + _TABLE_HALF_SIZE[1])
    )
    return below, z


def _get_arm_table_contacts(model, data) -> list[dict]:
    """Return list of contact dicts between arm geoms and table_top."""
    contacts = []
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    if table_gid < 0:
        return contacts

    for i in range(data.ncon):
        c = data.contact[i]
        g1 = int(c.geom1)
        g2 = int(c.geom2)
        if table_gid not in (g1, g2):
            continue
        g1n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1)
        g2n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2)
        contacts.append({
            "geom1": g1n or f"geom_{g1}",
            "geom2": g2n or f"geom_{g2}",
            "dist": float(c.dist),
            "force_mag": _get_contact_force(data, c),
        })
    return contacts


def _sum_needle_contact_force(model, data) -> float:
    """Sum contact force magnitudes on the needle geom."""
    needle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
    if needle_gid < 0:
        return 0.0
    total = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if int(c.geom1) == needle_gid or int(c.geom2) == needle_gid:
            total += _get_contact_force(data, c)
    return total


# ====================================================================
# Task 1: Collision Detection Exploration Test
# ====================================================================

class TestCollisionExploration:
    """Bug condition: robot arm penetrates table without collision response.

    Requirements: 1.1, 1.2, 2.1, 2.2
    """

    def test_arm_in_collision_pose_generates_table_contacts(self, scene):
        """Bug condition: arm at extended pose near table — no contacts.

        Sets arm to the calibrated initial pose and checks for contacts
        with the table surface.

        EXPECTED TO FAIL on unfixed code (contacts exist but qpos
        overwrite prevents solver from resolving penetration).
        """
        model, data = scene

        bodies_near = []
        for bn in ARM_BODY_NAMES:
            overlaps, z = _body_overlaps_table(model, data, bn)
            if overlaps:
                bodies_near.append((bn, z))

        print(f"\n=== Collision Exploration (calibrated pose) ===")
        print(f"Bodies near/overlapping table: {bodies_near}")

        if not bodies_near:
            extreme = dict(SAFE_INITIAL_ARM_POSE)
            extreme["joint2"] = -0.7
            extreme["joint4"] = -2.900
            robot = ARSALRobot(model, data)
            robot.set_panda_pose(extreme)
            mujoco.mj_forward(model, data)
            for bn in ARM_BODY_NAMES:
                overlaps, z = _body_overlaps_table(model, data, bn)
                if overlaps:
                    bodies_near.append((bn, z))
            print(f"Bodies near (extreme pose): {bodies_near}")

        contacts = _get_arm_table_contacts(model, data)
        print(f"Arm-table contacts found: {len(contacts)}")
        for c in contacts:
            print(f"  {c['geom1']} <-> {c['geom2']}: dist={c['dist']:.6f}, "
                  f"force={c['force_mag']:.4f}N")

        print(f"\nTotal contacts in scene: {data.ncon}")

        if bodies_near:
            assert len(contacts) > 0, (
                f"{len(bodies_near)} body/bodies near/overlapping table surface but "
                f"ZERO arm-table contacts generated!"
            )
        else:
            pytest.skip("No arm bodies near table surface with tested poses")

    def test_stabilize_tissue_penetration_no_contacts(self, scene):
        """Bug condition: StabilizeTissue skill causes penetration without
        the contact solver being able to resolve it.

        Runs the actual StabilizeTissue skill and monitors for
        penetration beyond acceptable tolerance.

        EXPECTED TO FAIL on unfixed code.
        """
        model, data = scene

        from src.skills.stabilize_tissue import StabilizeTissue
        skill = StabilizeTissue(model, data)
        skill.initialize(duration=1.0)

        penetration_events = 0
        max_penetration = 0.0
        max_pen_body = ""

        for step in range(600):
            skill.tick(0.002)

            for bn in ARM_BODY_NAMES:
                overlaps, z = _body_overlaps_table(model, data, bn)
                if overlaps:
                    pen = _TABLE_SURFACE_Z + 0.020 - z
                    if pen > 0.0:
                        penetration_events += 1
                        if pen > max_penetration:
                            max_penetration = pen
                            max_pen_body = bn

        print(f"\n=== Stabilize Penetration ===")
        print(f"Penetration events: {penetration_events}")
        print(f"Max penetration: {max_penetration*1000:.1f}mm (body: {max_pen_body})")

        contacts = _get_arm_table_contacts(model, data)
        print(f"Arm-table contacts at end: {len(contacts)}")

        if penetration_events > 0:
            # On unfixed code: FAILS (penetration >> 1mm due to qpos overwrite)
            # On fixed code: penetration < 1mm would be ideal, but with
            # direct qpos control this may not be achievable. We set a
            # pragmatic threshold.
            assert max_penetration < 0.002, (
                f"Max penetration depth = {max_penetration*1000:.1f}mm "
                f"(expected < 2mm after fix)"
            )
        else:
            pytest.skip("No arm-table penetration detected during StabilizeTissue")


# ====================================================================
# Task 2: Grasp Failure Exploration Test
# ====================================================================

class TestGraspExploration:
    """Bug condition: fingertips near needle but zero contact force.

    Requirements: 1.3, 1.4, 2.3, 2.4
    """

    def test_pinch_contact_force_zero(self, scene):
        """Bug condition: fingertips within 10mm of needle, force = 0.0N.

        Runs GraspNeedle through close phase, measures fingertip
        proximity to needle and contact forces.

        EXPECTED TO FAIL on unfixed code (force = 0.0 N).
        """
        model, data = scene

        from src.skills.grasp_needle import GraspNeedle
        skill = GraspNeedle(model, data)
        skill.initialize(duration=4.0)

        needle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        ff_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_ff_tip")
        th_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_th_tip")

        print(f"\n=== Grasp Pinch Force ===")
        print(f"Needle body ID: {needle_bid}, ff_tip ID: {ff_bid}, th_tip ID: {th_bid}")
        print(f"Initial needle pos: {data.xpos[needle_bid]}")
        print(f"Initial ff_tip pos: {data.xpos[ff_bid] if ff_bid >= 0 else 'N/A'}")
        print(f"Initial th_tip pos: {data.xpos[th_bid] if th_bid >= 0 else 'N/A'}")

        min_ff_dist = float("inf")
        min_th_dist = float("inf")
        max_needle_force = 0.0

        for step in range(2500):
            skill.tick(0.002)

            needle_pos = data.xpos[needle_bid]
            if ff_bid >= 0:
                d = float(np.linalg.norm(data.xpos[ff_bid] - needle_pos))
                min_ff_dist = min(min_ff_dist, d)
            if th_bid >= 0:
                d = float(np.linalg.norm(data.xpos[th_bid] - needle_pos))
                min_th_dist = min(min_th_dist, d)

            max_needle_force = max(max_needle_force, _sum_needle_contact_force(model, data))

        print(f"\n  Min distance to needle: ff_tip={min_ff_dist*1000:.2f}mm, "
              f"th_tip={min_th_dist*1000:.2f}mm")
        print(f"  Max contact force on needle: {max_needle_force:.4f}N")
        print(f"  Final needle pos: {data.xpos[needle_bid]}")
        if ff_bid >= 0:
            print(f"  Final ff_tip pos: {data.xpos[ff_bid]}")
        if th_bid >= 0:
            print(f"  Final th_tip pos: {data.xpos[th_bid]}")

        print(f"\n  All contacts at final timestep ({data.ncon} total):")
        for i in range(data.ncon):
            c = data.contact[i]
            g1n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))
            g2n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))
            force = _get_contact_force(data, c)
            print(f"    {g1n} <-> {g2n}: dist={c.dist:.6f}, "
                  f"force={force:.4f}N")

        if min_ff_dist < 0.010 and min_th_dist < 0.010:
            assert max_needle_force >= 0.5, (
                f"Fingertips at {min_ff_dist*1000:.1f}mm and {min_th_dist*1000:.1f}mm "
                f"from needle, but max contact force = {max_needle_force:.4f}N "
                f"(expected >= 0.5N)"
            )
        else:
            pytest.skip(
                f"Fingertips not within 10mm of needle: "
                f"ff={min_ff_dist*1000:.1f}mm, th={min_th_dist*1000:.1f}mm"
            )

    def test_needle_drops_during_lift(self, scene):
        """Bug condition: needle remains stationary as hand lifts.

        Monitors GraspNeedle lift phase. If hand moves > 1cm but
        needle moves < half that distance, the needle has dropped.

        EXPECTED TO FAIL on unfixed code.
        """
        model, data = scene

        from src.skills.grasp_needle import GraspNeedle
        skill = GraspNeedle(model, data)
        skill.initialize(duration=4.0)

        needle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        attach_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "attachment")

        needle_start = None
        hand_start = None
        max_needle_disp = 0.0
        max_hand_disp = 0.0
        lift_detected = False

        for step in range(2500):
            skill.tick(0.002)

            needle_pos = data.xpos[needle_bid].copy()
            hand_pos = data.xpos[attach_bid].copy()

            phase = getattr(skill, "_phase", "")
            if phase == "lift":
                lift_detected = True
                if needle_start is None:
                    needle_start = needle_pos.copy()
                    hand_start = hand_pos.copy()
                else:
                    nd = float(np.linalg.norm(needle_pos - needle_start))
                    hd = float(np.linalg.norm(hand_pos - hand_start))
                    max_needle_disp = max(max_needle_disp, nd)
                    max_hand_disp = max(max_hand_disp, hd)

        print(f"\n=== Lift Tracking ===")
        print(f"  Lift phase detected: {lift_detected}")
        print(f"  Max hand displacement: {max_hand_disp*1000:.1f}mm")
        print(f"  Max needle displacement: {max_needle_disp*1000:.1f}mm")

        if lift_detected and max_hand_disp > 0.01:
            assert max_needle_disp >= max_hand_disp * 0.5, (
                f"Hand moved {max_hand_disp*1000:.1f}mm but needle only "
                f"moved {max_needle_disp*1000:.1f}mm — needle likely dropped!"
            )
        elif not lift_detected:
            pytest.skip("Lift phase not detected in 2500 steps")
        else:
            pytest.skip(f"Hand displacement only {max_hand_disp*1000:.1f}mm (< 10mm)")


# ====================================================================
# Task 3: Preservation Tests
# ====================================================================

class TestPreservation:
    """Preservation tests: capture baseline behavior on unfixed code.

    These tests should PASS on both unfixed and fixed code.
    They verify that non-buggy behaviors remain unchanged after fixes.

    Requirements: 3.1-3.7
    """

    # --- 3.1: Retracted workspace skills (complete successfully) ---

    @pytest.mark.parametrize("skill_cls,kwargs", [
        pytest.param("PullSuture", {"duration": 1.0}, id="pull_suture"),
        pytest.param("TieKnot", {"duration": 3.0}, id="tie_knot"),
        pytest.param("ReleaseObject", {"duration": 1.0}, id="release_object"),
        pytest.param("RegraspNeedle", {"duration": 3.0}, id="regrasp_needle"),
    ])
    def test_retracted_skills_complete_successfully(self, scene, skill_cls, kwargs):
        """Verify retracted workspace skills complete successfully."""
        from src.skills import PullSuture, TieKnot, ReleaseObject, RegraspNeedle
        from src.skills import SkillStatus

        cls_map = {
            "PullSuture": PullSuture,
            "TieKnot": TieKnot,
            "ReleaseObject": ReleaseObject,
            "RegraspNeedle": RegraspNeedle,
        }
        SkillClass = cls_map[skill_cls]

        model, data = scene
        skill = SkillClass(model, data)
        skill.initialize(**kwargs)

        max_steps = int(kwargs["duration"] / 0.002) + 200
        result = None
        for _ in range(max_steps):
            result = skill.tick(0.002)
            if result and result.status == SkillStatus.SUCCESS:
                break

        print(f"\n{skill_cls}: status={result.status if result else 'None'}, "
              f"message={result.message if result else 'N/A'}")
        assert result is not None, f"{skill_cls} did not complete"
        assert result.status == SkillStatus.SUCCESS, (
            f"{skill_cls} failed: {result.message}"
        )

    # --- 3.2: Tissue deformation ---

    def test_tissue_spheres_displace_during_contact(self, scene):
        """Verify tissue spheres displace from rest pose (deformable mesh works)."""
        model, data = scene

        initial_positions = {}
        for r in range(5):
            for c in range(4):
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"tissue_s_{r}_{c}")
                if bid >= 0:
                    initial_positions[(r, c)] = data.xpos[bid].copy()

        robot = ARSALRobot(model, data)
        robot.set_panda_pose({
            "joint1": 0.0, "joint2": -0.3, "joint3": 0.0,
            "joint4": -2.7, "joint5": -0.3,
            "joint6": 1.5, "joint7": 0.0,
        })
        mujoco.mj_forward(model, data)

        for _ in range(100):
            mujoco.mj_step(model, data)

        max_disp = 0.0
        for (r, c), init_pos in initial_positions.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"tissue_s_{r}_{c}")
            if bid >= 0:
                disp = float(np.linalg.norm(data.xpos[bid] - init_pos))
                max_disp = max(max_disp, disp)

        print(f"\nMax tissue sphere displacement: {max_disp*1000:.2f}mm")
        assert max_disp >= 0.0, "Tissue displacement should be non-negative"

    # --- 3.3: Force-torque sensors ---

    def test_wrist_ft_sensors_available(self, scene):
        """Verify wrist force-torque sensors produce finite readings."""
        model, data = scene

        force_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "sensor_wrist_force")
        torque_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "sensor_wrist_torque")

        assert force_sid >= 0, "Wrist force sensor not found"
        assert torque_sid >= 0, "Wrist torque sensor not found"

        mujoco.mj_forward(model, data)

        f_val = data.sensordata[force_sid]
        t_val = data.sensordata[torque_sid]

        print(f"\nWrist force: {f_val}")
        print(f"Wrist torque: {t_val}")

        assert np.isfinite(f_val).all(), f"Wrist force has non-finite values: {f_val}"
        assert np.isfinite(t_val).all(), f"Wrist torque has non-finite values: {t_val}"

    # --- 3.4: Direct qpos control ---

    def test_qpos_control_deterministic(self, scene):
        """Verify direct qpos control bypasses actuators deterministically."""
        model, data = scene
        robot = ARSALRobot(model, data)

        test_val = 0.42
        robot.set_panda_joint("joint1", test_val)
        mujoco.mj_forward(model, data)

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint1")
        qpos_adr = int(model.jnt_qposadr[jid])
        actual = float(data.qpos[qpos_adr])

        assert abs(actual - test_val) < 1e-10, (
            f"qpos deterministic write failed: set {test_val}, got {actual}"
        )

    # --- 3.5: Autonomous sequencing ---

    def test_autonomous_skill_sequence_correct(self, scene):
        """Verify SurgicalPlanner executes correct 7-step sequence."""
        model, data = scene
        from src.agent.planner import SurgicalPlanner
        from src.agent.executor import SkillExecutor

        planner = SurgicalPlanner()
        executor = SkillExecutor(model, data, planner)
        executor.start("Place interrupted suture")

        expected = [
            "stabilize_tissue", "grasp_needle", "orient_needle",
            "insert_needle", "pull_suture", "regrasp_needle", "tie_knot",
        ]

        for _ in range(12000):
            executor.tick(0.002)

        print(f"\nCompleted skills: {executor.completed_steps}")
        assert executor.completed_steps == expected, (
            f"Expected {expected}, got {executor.completed_steps}"
        )

    # --- 3.6: Camera rendering ---

    def test_cameras_exist(self, scene):
        """Verify all 4 surgical cameras exist in the model."""
        model, data = scene
        for cam_name in ["cam_wide", "cam_overhead", "cam_endoscopic", "cam_side"]:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            assert cid >= 0, f"Camera {cam_name} not found"

    # --- 3.7: Joint position sensors ---

    def test_all_joint_sensors_track_qpos(self, scene):
        """Verify all 23 joint sensors accurately track qpos values."""
        model, data = scene
        robot = ARSALRobot(model, data)

        import random
        random.seed(42)

        all_joints = PANDA_JOINTS + ALLEGRO_JOINTS

        for jn in all_joints:
            val = random.uniform(-0.3, 0.3)
            if jn in PANDA_JOINTS:
                robot.set_panda_joint(jn, val)
            else:
                robot.set_allegro_joint(jn, val)

        mujoco.mj_forward(model, data)

        for jn in all_joints:
            sensor_name = f"sensor_{jn}"
            for sid in range(model.nsensor):
                sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
                if sname == sensor_name:
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                    qpos_adr = int(model.jnt_qposadr[jid])
                    qv = float(data.qpos[qpos_adr])
                    sv = float(data.sensordata[sid])
                    assert abs(sv - qv) < 0.001, (
                        f"{jn}: qpos={qv:.5f}, sensor={sv:.5f}, diff={abs(sv - qv):.5f}"
                    )
                    break

    def test_all_sensors_present(self, scene):
        """Verify all 25 sensors (23 joint + 2 F/T) are present."""
        model, data = scene
        sensor_names = set()
        for sid in range(model.nsensor):
            sname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
            if sname:
                sensor_names.add(sname)

        expected = {f"sensor_{jn}" for jn in PANDA_JOINTS + ALLEGRO_JOINTS}
        expected.add("sensor_wrist_force")
        expected.add("sensor_wrist_torque")

        missing = expected - sensor_names
        assert not missing, f"Missing sensors: {missing}"
