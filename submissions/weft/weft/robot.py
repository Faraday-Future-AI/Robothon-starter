"""Arm control: damped least-squares IK, jaw control, and cloth/rope grasping.

The arms are position-controlled. Every command in this module ends up writing
`data.ctrl`, never `data.qpos` — teleporting joints through a cloth is the
classic way to make a deformable sim look impressive and be physically
meaningless, and it also injects energy that shows up as an explosion two
seconds later.

Grasping deserves a note. A parallel jaw cannot actually pinch a zero-thickness
flex vertex in a way that holds: the contact patch is a point, and the vertex
slides out under any lateral load. Every cloth-manipulation sim resolves this
the same way — attach the vertex to the gripper with a constraint once the jaw
closes on it. We do that with welds that are declared inactive at compile time
and whose relative pose is written *at the moment of activation*, so the cloth
is held exactly where it happened to be rather than being snapped to a pose
baked in at compile time.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

# eq_data layout for a weld: anchor(3) | relpose pos(3) quat(4) | torquescale(1)
_EQ_ANCHOR = slice(0, 3)
_EQ_RELPOS = slice(3, 6)
_EQ_RELQUAT = slice(6, 10)
_EQ_TORQUESCALE = 10

JAW_OPEN = 0.018
JAW_CLOSED = -0.010

# Home configuration: pan 0, lift 20 deg, elbow 100 deg, pitch 60 deg, roll 0.
# lift + elbow + pitch = 180 deg, which is exactly the condition for the jaw to
# point straight down (all three rotate about the same local Y axis). Seeding IK
# from the zero pose instead means starting at the fully-extended vertical
# singularity, from which the solver reliably walks the wrist into its own limit
# and stalls ~100 mm short with no error raised.
HOME_Q = np.radians([0.0, 20.0, 100.0, 60.0, 0.0])


@dataclass
class ArmHandle:
    """Model/data indices for one arm, resolved once at reset."""

    name: str
    joint_ids: np.ndarray  # 5 arm joints, in kinematic order
    dof_ids: np.ndarray
    act_ids: np.ndarray  # actuators for the 5 arm joints
    jaw_act_ids: np.ndarray  # the two jaw actuators
    qpos_ids: np.ndarray
    site_id: int
    palm_body_id: int

    @property
    def n(self) -> int:
        return len(self.joint_ids)


_ARM_JOINTS = ("pan", "lift", "elbow", "pitch", "roll")


def make_handle(model: mujoco.MjModel, name: str) -> ArmHandle:
    jid = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_{j}")
         for j in _ARM_JOINTS]
    )
    if (jid < 0).any():
        raise ValueError(f"arm '{name}': missing joints in model")
    act = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_a_{j}")
         for j in ("pan", "lift", "elbow", "pitch", "roll")]
    )
    jaw = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_a_{s}")
         for s in ("gl", "gr")]
    )
    return ArmHandle(
        name=name,
        joint_ids=jid,
        dof_ids=model.jnt_dofadr[jid],
        act_ids=act,
        jaw_act_ids=jaw,
        qpos_ids=model.jnt_qposadr[jid],
        site_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_pinch"),
        palm_body_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_palm"),
    )


def _orientation_error(cur: np.ndarray, des: np.ndarray) -> np.ndarray:
    """Rotation-vector error between two 3x3 frames (Luh/Walker form)."""
    return 0.5 * (
        np.cross(cur[:, 0], des[:, 0])
        + np.cross(cur[:, 1], des[:, 1])
        + np.cross(cur[:, 2], des[:, 2])
    )


def approach_frame(direction: np.ndarray, roll_hint: np.ndarray | None = None) -> np.ndarray:
    """Build a gripper frame whose +Z (the jaw axis) points along `direction`.

    The jaws close along the frame's X axis, so `roll_hint` picks which way the
    pinch line is oriented — for cloth that decides whether you grab across the
    edge or along it, which is the difference between holding a corner and
    tearing a crease sideways.
    """
    z = np.asarray(direction, dtype=float)
    z = z / (np.linalg.norm(z) + 1e-12)
    hint = np.array([1.0, 0.0, 0.0]) if roll_hint is None else np.asarray(roll_hint, float)
    x = hint - z * float(hint @ z)
    if np.linalg.norm(x) < 1e-6:  # hint parallel to z: pick any perpendicular
        x = np.cross(z, [0.0, 1.0, 0.0])
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def ik_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: ArmHandle,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None = None,
    damping: float = 0.08,
    rot_weight: float = 0.35,
    max_step: float = 0.06,
) -> tuple[np.ndarray, float]:
    """One damped least-squares IK increment for `arm`.

    Returns (desired joint positions, position error norm). The caller decides
    what to do with the joint targets — normally write them to ctrl and let the
    position servos track, which keeps the arm compliant against the cloth.

    Damping matters here: the 5-DOF arm is singular whenever it stretches
    straight out, and an undamped pseudo-inverse produces a joint velocity
    spike that punches through the sheet in one timestep.
    """
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, arm.site_id)

    cur_pos = data.site_xpos[arm.site_id]
    err = [target_pos - cur_pos]
    jac = [jacp[:, arm.dof_ids]]

    if target_rot is not None:
        cur_rot = data.site_xmat[arm.site_id].reshape(3, 3)
        err.append(rot_weight * _orientation_error(cur_rot, target_rot))
        jac.append(rot_weight * jacr[:, arm.dof_ids])

    e = np.concatenate(err)
    j = np.vstack(jac)

    # dq = J^T (J J^T + λ²I)^-1 e
    jjt = j @ j.T
    dq = j.T @ np.linalg.solve(jjt + (damping**2) * np.eye(jjt.shape[0]), e)

    norm = np.linalg.norm(dq)
    if norm > max_step:
        dq *= max_step / norm

    q = data.qpos[arm.qpos_ids] + dq
    lo = model.jnt_range[arm.joint_ids, 0]
    hi = model.jnt_range[arm.joint_ids, 1]
    q = np.clip(q, lo, hi)
    return q, float(np.linalg.norm(target_pos - cur_pos))


def ik_solve(
    model: mujoco.MjModel,
    arm: ArmHandle,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None = None,
    q_init: np.ndarray | None = None,
    iters: int = 200,
    tol: float = 1e-4,
    scratch: mujoco.MjData | None = None,
    restarts: int = 6,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Solve IK *kinematically*, off to the side of the running simulation.

    This is the primitive the policies actually use. Chasing a Cartesian target
    with one IK increment per physics step makes the arm's speed a function of
    servo gains rather than of the plan, and it converges at whatever rate the
    position servo happens to track a 0.06 rad lead — roughly 4x slower than the
    arm can move. Solving the whole pose first and then commanding it once lets
    the servo do what it is good at.

    `scratch` is an MjData used purely as a kinematics scratchpad; pass one in
    to avoid reallocating (MjData for these scenes is not small).
    """
    sd = scratch if scratch is not None else mujoco.MjData(model)
    lo = model.jnt_range[arm.joint_ids, 0]
    hi = model.jnt_range[arm.joint_ids, 1]
    base = HOME_Q.copy() if q_init is None else np.asarray(q_init, float).copy()

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    rng = np.random.default_rng(seed)

    best_q, best_err = base.copy(), np.inf
    for attempt in range(max(1, restarts)):
        # Restarts exist because a wrist that walks into its limit stalls with a
        # plausible-looking 100 mm error and no exception, which is the worst
        # kind of failure — it silently turns every grasp into a near miss.
        #
        # Attempt 0 uses the seed (continuity: a plan's waypoints should stay on
        # one elbow branch), attempt 1 falls back to home, and the rest sample
        # the whole joint box. Perturbing *around* the seed is not enough — the
        # good basin for a target level with the shoulder is a long way from
        # home in elbow/pitch, and a local jiggle never crosses into it.
        if attempt == 0:
            sd.qpos[arm.qpos_ids] = base
        elif attempt == 1:
            sd.qpos[arm.qpos_ids] = HOME_Q
        else:
            sd.qpos[arm.qpos_ids] = rng.uniform(lo, hi)
        err = np.inf
        for _ in range(iters):
            mujoco.mj_kinematics(model, sd)
            mujoco.mj_comPos(model, sd)
            mujoco.mj_jacSite(model, sd, jacp, jacr, arm.site_id)

            e = [target_pos - sd.site_xpos[arm.site_id]]
            j = [jacp[:, arm.dof_ids]]
            if target_rot is not None:
                cur = sd.site_xmat[arm.site_id].reshape(3, 3)
                e.append(0.6 * _orientation_error(cur, target_rot))
                j.append(0.6 * jacr[:, arm.dof_ids])
            ev = np.concatenate(e)
            jm = np.vstack(j)

            err = float(np.linalg.norm(target_pos - sd.site_xpos[arm.site_id]))
            if err < tol:
                break

            jjt = jm @ jm.T
            dq = jm.T @ np.linalg.solve(jjt + 0.04 * np.eye(jjt.shape[0]), ev)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            sd.qpos[arm.qpos_ids] = np.clip(sd.qpos[arm.qpos_ids] + dq, lo, hi)

        if err < best_err:
            best_q, best_err = sd.qpos[arm.qpos_ids].copy(), err
        if best_err < tol:
            break

    return best_q, best_err


def command_arm(data: mujoco.MjData, arm: ArmHandle, q: np.ndarray) -> None:
    data.ctrl[arm.act_ids] = q


def command_jaw(data: mujoco.MjData, arm: ArmHandle, opening: float) -> None:
    """`opening` in metres; both jaws mirror, so this is per-jaw travel."""
    data.ctrl[arm.jaw_act_ids] = opening


class GraspManager:
    """Activates and releases the pre-declared weld constraints.

    One weld exists per (arm, graspable body) pair. Holding is a matter of
    picking the pair, writing the current relative pose into `model.eq_data`,
    and flipping `data.eq_active`.
    """

    def __init__(self, model: mujoco.MjModel, arms: list[ArmHandle],
                 targets: list[str]) -> None:
        self.model = model
        self.targets = targets
        self.body_ids = {
            t: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, t) for t in targets
        }
        missing = [t for t, i in self.body_ids.items() if i < 0]
        if missing:
            raise ValueError(f"grasp targets absent from model: {missing[:4]}")
        self.eq_ids = {
            (a.name, t): mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{a.name}_{t}"
            )
            for a in arms
            for t in targets
        }
        self.held: dict[str, str | None] = {a.name: None for a in arms}

    # -- queries ---------------------------------------------------------

    def target_positions(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.xpos[self.body_ids[t]] for t in self.targets])

    def nearest(self, data: mujoco.MjData, point: np.ndarray,
                exclude: set[str] | None = None) -> tuple[str, float]:
        """Closest graspable body to `point`, skipping any in `exclude`."""
        pos = self.target_positions(data)
        d = np.linalg.norm(pos - np.asarray(point), axis=1)
        if exclude:
            for i, t in enumerate(self.targets):
                if t in exclude:
                    d[i] = np.inf
        i = int(np.argmin(d))
        return self.targets[i], float(d[i])

    # -- actions ---------------------------------------------------------

    def grasp(self, data: mujoco.MjData, arm: ArmHandle, target: str) -> None:
        """Weld `target` to the arm's palm, preserving their current relative pose."""
        eq = self.eq_ids[(arm.name, target)]
        bid = self.body_ids[target]

        # relative pose of the held body in the palm frame
        palm_pos = data.xpos[arm.palm_body_id]
        palm_quat = data.xquat[arm.palm_body_id]
        inv_q = np.zeros(4)
        mujoco.mju_negQuat(inv_q, palm_quat)

        rel_pos = np.zeros(3)
        mujoco.mju_rotVecQuat(rel_pos, data.xpos[bid] - palm_pos, inv_q)
        rel_quat = np.zeros(4)
        mujoco.mju_mulQuat(rel_quat, inv_q, data.xquat[bid])

        eqd = self.model.eq_data[eq]
        eqd[_EQ_ANCHOR] = 0.0
        eqd[_EQ_RELPOS] = rel_pos
        eqd[_EQ_RELQUAT] = rel_quat
        eqd[_EQ_TORQUESCALE] = 1.0

        data.eq_active[eq] = 1
        self.held[arm.name] = target

    def release(self, data: mujoco.MjData, arm: ArmHandle) -> None:
        t = self.held.get(arm.name)
        if t is None:
            return
        data.eq_active[self.eq_ids[(arm.name, t)]] = 0
        self.held[arm.name] = None

    def release_all(self, data: mujoco.MjData) -> None:
        for eq in self.eq_ids.values():
            data.eq_active[eq] = 0
        for k in self.held:
            self.held[k] = None

    def holding(self, arm: ArmHandle) -> str | None:
        return self.held.get(arm.name)
