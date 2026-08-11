"""Physical claims the README makes, asserted against the simulation.

These are not smoke tests. Each one pins a specific statement that the write-up
relies on, so that if the scene drifts the claim fails loudly rather than
quietly becoming untrue.

Run with:  python -m pytest tests -q     (or: python tests/test_scene.py)
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightlag.kinematics import ArmIK, look_along  # noqa: E402
from lightlag.station import StationKeeper  # noqa: E402
from lightlag.task import HOME_ARM_Q, Episode, EpisodeConfig  # noqa: E402


def _fresh():
    ep = Episode()
    ep.reset(EpisodeConfig(seed=0, faulty="a", current_speed=0.10))
    return ep


def test_scene_starts_clean():
    """No self-inflicted contact at t=0.

    Worth pinning: at various points this scene started with 96 N of connector
    flange buried in a bore rail's end cap, and with 338 N of cue disc inside a
    bolt tab. Both were invisible until something downstream failed.
    """
    ep = _fresh()
    assert ep.scene.contact_force_on_hardware() < 1.0


def test_bolt_blocks_extraction():
    """A closed bolt physically prevents extraction — contact, not a flag."""
    ep = _fresh()
    s = ep.scene
    conn_dof = s.model.jnt_dofadr[s.model.joint("conn_a_slide").id]
    for _ in range(1500):
        # Pull hard on the connector directly, bypassing the arm entirely.
        s.data.qfrc_applied[conn_dof] = 120.0
        ep.step()
    s.data.qfrc_applied[conn_dof] = 0.0
    assert s.conn_travel("a") < 0.02, "closed bolt did not hold the connector"


def test_open_bolt_allows_extraction():
    """...and an open one does not. Otherwise the test above proves nothing."""
    ep = _fresh()
    s = ep.scene
    s.data.qpos[s.bolt_qadr["a"]] = -0.070
    mujoco.mj_forward(s.model, s.data)
    conn_dof = s.model.jnt_dofadr[s.model.joint("conn_a_slide").id]
    for _ in range(1500):
        s.data.qfrc_applied[conn_dof] = 120.0
        ep.step()
    s.data.qfrc_applied[conn_dof] = 0.0
    assert s.conn_travel("a") > 0.075, "open bolt still blocked the connector"


def test_open_bolt_does_not_block_its_neighbour():
    """The 70 mm stroke clears its own flange without reaching the next one.

    If it reached, opening bolt B would immobilise connector A and a wrong-part
    attempt would be silently prevented — corrupting the metric that the whole
    comparison turns on.
    """
    ep = _fresh()
    s = ep.scene
    s.data.qpos[s.bolt_qadr["b"]] = -0.070
    mujoco.mj_forward(s.model, s.data)
    conn_dof = s.model.jnt_dofadr[s.model.joint("conn_a_slide").id]
    before = s.conn_travel("a")
    for _ in range(800):
        s.data.qfrc_applied[conn_dof] = 120.0
        ep.step()
    s.data.qfrc_applied[conn_dof] = 0.0
    assert s.conn_travel("a") - before < 0.02, "bolt B is blocking connector A"


def test_seating_depth_is_geometrically_reachable():
    """A perfectly aligned plug can reach full engagement without interference."""
    ep = _fresh()
    s = ep.scene
    panel = s.data.xpos[s.panel_body].copy()
    tip_x = s.limits.seated_x
    s.data.qpos[s.spare_qadr : s.spare_qadr + 3] = panel + np.array(
        [tip_x - 0.052, -0.240, -0.020]
    )
    s.data.qpos[s.spare_qadr + 3 : s.spare_qadr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(s.model, s.data)
    hits = [
        i
        for i in range(s.data.ncon)
        if "spare" in s.model.geom(s.data.contact[i].geom1).name
        or "spare" in s.model.geom(s.data.contact[i].geom2).name
    ]
    assert not hits, "the seated pose is obstructed; insertion cannot succeed"


def test_thruster_allocation_is_well_conditioned():
    """Every 6-DOF wrench direction is actually achievable.

    The tangential 45-degree mounts matter: pointed radially the corner
    thrusters have a 0.007 N·m yaw lever and the allocation matrix collapses to a
    smallest singular value of 0.014, i.e. no practical yaw authority at all.
    """
    ep = _fresh()
    station = StationKeeper(ep.scene)
    smallest = float(np.linalg.svd(station.B, compute_uv=False)[-1])
    assert smallest > 0.15, f"allocation near-singular ({smallest:.3f})"


def test_cue_is_only_in_the_image():
    """Which connector is faulty exists as a material, not as state.

    If this ever fails, the perception stack has been handed the answer and the
    comparison between modes is meaningless.
    """
    ep = Episode()
    watched = "a"

    ep.reset(EpisodeConfig(seed=1, faulty=watched))
    as_faulty = int(ep.scene.model.geom_matid[ep.scene.band_geom[watched]])
    faulty_travel = ep.scene.conn_travel(watched)

    ep.reset(EpisodeConfig(seed=1, faulty="b", decoy=watched))
    as_decoy = int(ep.scene.model.geom_matid[ep.scene.band_geom[watched]])

    ep.reset(EpisodeConfig(seed=1, faulty="b"))
    as_healthy = int(ep.scene.model.geom_matid[ep.scene.band_geom[watched]])

    assert len({as_faulty, as_decoy, as_healthy}) == 3, (
        "corroded, stained and healthy must be three distinct materials"
    )
    # ...and nothing else about the connector encodes the answer.
    assert abs(faulty_travel - ep.scene.conn_travel(watched)) < 1e-9


def test_home_pose_is_contact_free_and_on_target():
    """The stored home keyframe still matches what IK says it should be."""
    ep = _fresh()
    s = ep.scene
    ik = ArmIK(s)
    q, pos_err, rot_err = ik.solve(np.array([0.60, -0.05, 0.66]), look_along([1, 0, 0]))
    assert pos_err < 0.002, f"standoff pose unreachable ({pos_err * 1000:.1f} mm)"
    assert np.max(np.abs(q - HOME_ARM_Q)) < 0.6, "home keyframe drifted from the IK solution"
    assert s.contact_force_on_hardware() < 1.0


def test_force_sign_and_limiting():
    """Commanding the tool into the panel yields a bounded, correctly-signed push.

    Two claims at once: the wrist estimate points back along -x when pushing at
    +x (so FORCE_SIGN is right), and the commanded wrench really is clamped
    rather than growing with the error.
    """
    ep = _fresh()
    arm = ep.arm
    arm.tare()
    target = np.array([0.86, -0.05, 0.66])  # 60 mm inside the panel plate
    mat = look_along([1, 0, 0])
    for _ in range(2500):
        arm.hold(target, mat, yield_enabled=False)
        arm.grip(0.0)
        ep.step()
    force = arm.contact_force
    assert force[0] < -20.0, f"contact force should oppose +x motion, got {force}"
    assert np.linalg.norm(force) < 1.6 * arm.gains.max_force, "force limiting failed"


def test_station_keeping_rejects_the_current():
    """The vehicle holds station against flow, and the arm holds a world target."""
    ep = _fresh()
    s = ep.scene
    arm, station = ep.arm, ep.station
    arm.tare()
    target = np.array([0.60, -0.05, 0.66])
    mat = look_along([1, 0, 0])
    errors, drifts = [], []
    for i in range(6000):
        arm.hold(target, mat, posture=HOME_ARM_Q)
        arm.grip(0.0)
        ep.step()
        if i > 3000:
            errors.append(float(np.linalg.norm(s.tcp_pos - target)))
            drifts.append(station.position_error)
    assert np.mean(errors) < 0.006, f"tool tracking {np.mean(errors) * 1000:.1f} mm"
    assert np.mean(drifts) < 0.05, f"station error {np.mean(drifts) * 1000:.1f} mm"


def test_buoyancy_compensation_matches_the_links():
    """Joint-space buoyancy projection is the right size.

    Compensating full gravity when buoyancy has already cancelled most of it
    leaves the arm with tens of newtons of phantom lift.
    """
    ep = _fresh()
    hydro = ep.hydro
    hydro.apply()
    tau = hydro.buoyancy_joint_torque(ep.scene.arm_dof)
    assert np.all(np.isfinite(tau))
    assert np.max(np.abs(tau)) < 30.0


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    print(f"\n{failures} failure(s)")
    raise SystemExit(1 if failures else 0)
