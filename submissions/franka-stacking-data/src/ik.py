"""
Small Jacobian-based IK helper for the Panda's 7 arm joints (numpy + MuJoCo's
own Jacobian computation -- no external IK dependency).

Solves for arm joint angles that bring a target body/frame (typically the
'hand' body) to a desired (position, quaternion) pose, using damped
least-squares on the stacked 6xN Jacobian (3 position rows + 3 orientation
rows). Finger joints are never touched here -- gripper open/close is a
separate, simpler control set elsewhere.
"""
import numpy as np
import mujoco

N_ARM_JOINTS = 7


def solve_ik(model, data, target_pos, target_quat, body_name="hand",
             max_iters=150, tol_pos=1e-3, tol_rot=2e-2,
             step_scale=0.5, damping=1e-1):
    """
    Solves for the 7 arm joint angles placing `body_name`'s frame at
    (target_pos, target_quat), searching on a scratch copy of `data` --
    the live `data` passed in is never mutated by the search itself.
    (Earlier version searched directly on the live `data.qpos`, which
    works fine with nothing grasped, but kinematically "teleports" the
    arm via repeated mj_forward calls with no real dynamics -- once an
    object was actually held, that teleport left it behind instead of
    carrying it along, since only real mj_step integrates the contact
    forces that keep a grasped object with the gripper.)
    Returns (joint_angles, achieved_pos_error, achieved_rot_error); the
    caller is responsible for driving the live data toward joint_angles
    via ctrl + mj_step.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id == -1:
        raise ValueError(f"body '{body_name}' not found")

    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    arm_dofs = list(range(N_ARM_JOINTS))

    pos_err_norm = None
    rot_err_norm = None

    for _ in range(max_iters):
        mujoco.mj_forward(model, scratch)

        cur_pos = scratch.xpos[body_id].copy()
        cur_quat = scratch.xquat[body_id].copy()

        pos_err = np.asarray(target_pos) - cur_pos

        neg_cur_quat = np.zeros(4)
        mujoco.mju_negQuat(neg_cur_quat, cur_quat)
        quat_err = np.zeros(4)
        mujoco.mju_mulQuat(quat_err, np.asarray(target_quat), neg_cur_quat)
        rot_err = np.zeros(3)
        mujoco.mju_quat2Vel(rot_err, quat_err, 1.0)

        pos_err_norm = np.linalg.norm(pos_err)
        rot_err_norm = np.linalg.norm(rot_err)
        if pos_err_norm < tol_pos and rot_err_norm < tol_rot:
            break

        mujoco.mj_jacBody(model, scratch, jacp, jacr, body_id)
        Jp = jacp[:, arm_dofs]
        Jr = jacr[:, arm_dofs]
        J = np.vstack([Jp, Jr])
        err = np.concatenate([pos_err, rot_err])

        JJt = J @ J.T
        lam = damping * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt + lam, err)

        scratch.qpos[arm_dofs] += step_scale * dq

        lo = model.jnt_range[0:N_ARM_JOINTS, 0]
        hi = model.jnt_range[0:N_ARM_JOINTS, 1]
        has_range = model.jnt_limited[0:N_ARM_JOINTS].astype(bool)
        clipped = np.clip(scratch.qpos[arm_dofs], lo, hi)
        scratch.qpos[arm_dofs] = np.where(has_range, clipped, scratch.qpos[arm_dofs])

    return scratch.qpos[arm_dofs].copy(), pos_err_norm, rot_err_norm
