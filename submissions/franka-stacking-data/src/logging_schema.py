"""
Per-timestep data logging (Sec 3.6). Accumulates in memory during the
episode (a single episode can run to 10,000-20,000+ physics steps, so
per-step disk writes would be both slow and needless); flushed once at
episode end to a compressed per-episode .npz (numeric arrays -- no new
dependency beyond numpy, which is already required) alongside a small
per-episode .json for the episode-level record from Sec 3.6.
"""
import os
import json
import numpy as np
import mujoco

from randomize import BLOCK_NAMES


class EpisodeLogger:
    def __init__(self, model):
        self.model = model
        self.finger_geom_ids = []
        for bname in ("left_finger", "right_finger"):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == bid:
                    self.finger_geom_ids.append(g)
        self.block_geom_ids = {}
        for bname in BLOCK_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == bid:
                    self.block_geom_ids[bname] = g

        self.timesteps = []
        self.joint_positions = []
        self.joint_velocities = []
        self.gripper_state = []
        self.actions = []
        self.object_poses = []       # per step: (3 blocks) x (pos3 + quat4) = 21
        self.contact_forces = []     # per step: one aggregated normal-force magnitude per block

    def _gripper_block_contact_forces(self, data):
        forces = {bname: 0.0 for bname in BLOCK_NAMES}
        force_buf = np.zeros(6)
        for i in range(data.ncon):
            c = data.contact[i]
            for bname, bgeom in self.block_geom_ids.items():
                if (c.geom1 == bgeom and c.geom2 in self.finger_geom_ids) or \
                   (c.geom2 == bgeom and c.geom1 in self.finger_geom_ids):
                    mujoco.mj_contactForce(self.model, data, i, force_buf)
                    forces[bname] += abs(force_buf[0])  # normal force component
        return [forces[b] for b in BLOCK_NAMES]

    def log_step(self, model, data):
        self.timesteps.append(int(round(data.time / model.opt.timestep)))
        self.joint_positions.append(data.qpos[0:7].copy())
        self.joint_velocities.append(data.qvel[0:7].copy())
        self.gripper_state.append(data.qpos[7:9].copy())
        self.actions.append(data.ctrl[0:8].copy())
        poses = []
        for bname in BLOCK_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            poses.append(np.concatenate([data.xpos[bid], data.xquat[bid]]))
        self.object_poses.append(np.concatenate(poses))
        self.contact_forces.append(self._gripper_block_contact_forces(data))

    def n_steps(self):
        return len(self.timesteps)

    def save(self, output_dir, episode_record):
        os.makedirs(output_dir, exist_ok=True)
        ep_id = episode_record["episode_id"]

        np.savez_compressed(
            os.path.join(output_dir, f"{ep_id}_timesteps.npz"),
            timestep=np.asarray(self.timesteps, dtype=np.int32),
            joint_positions=np.asarray(self.joint_positions, dtype=np.float32),
            joint_velocities=np.asarray(self.joint_velocities, dtype=np.float32),
            gripper_state=np.asarray(self.gripper_state, dtype=np.float32),
            action=np.asarray(self.actions, dtype=np.float32),
            object_poses=np.asarray(self.object_poses, dtype=np.float32),
            contact_forces=np.asarray(self.contact_forces, dtype=np.float32),
        )
        with open(os.path.join(output_dir, f"{ep_id}.json"), "w") as f:
            json.dump(episode_record, f, indent=2)
