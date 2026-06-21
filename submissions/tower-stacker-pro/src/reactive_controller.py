import numpy as np
import mujoco

class ReactiveOSCController:
    def __init__(self, model, data, config=None):
        self.model = model
        self.data = data
        self.config = config
        
        # Site ID for end-effector pinch point
        self.pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        if self.pinch_site_id < 0:
            raise ValueError("ReactiveOSCController: pinch site not found in model.")
            
        # Get IDs for arm joints
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.joint_qposadr = [model.jnt_qposadr[jid] for jid in self.joint_ids]
        self.joint_dofadr = [model.jnt_dofadr[jid] for jid in self.joint_ids]
        
        # Home config for null-space control
        if config and 'robot' in config and 'home_qpos' in config['robot']:
            self.home_qpos = np.array(config['robot']['home_qpos'])
        else:
            self.home_qpos = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
            
        # Controller gains
        self.Kp_pos = 400.0
        self.Kd_pos = 40.0
        self.Kp_ori = 400.0
        self.Kd_ori = 40.0
        self.damping = 0.15  # Damping factor lambda for DLS
        
        # Null-space gains
        self.Kp_null = 10.0
        self.Kd_null = 2.0

        # Sensor noise configuration
        self.sensor_noise = False
        if config and 'randomization' in config and config['randomization'].get('sensor_noise', False):
            self.sensor_noise = True
            rand_cfg = config['randomization']
            self.noise_qpos = rand_cfg.get('sensor_noise_qpos_std', 0.001)
            self.noise_qvel = rand_cfg.get('sensor_noise_qvel_std', 0.01)
            self.noise_site = rand_cfg.get('sensor_noise_site_std', 0.002)

    def compute_torques(self, target_pos, target_mat):
        """
        Computes the joint torques for the 7-DOF arm using Operational Space Control.
        """
        # 1. Get current EE position and orientation
        pos_curr = self.data.site_xpos[self.pinch_site_id].copy()
        mat_curr = self.data.site_xmat[self.pinch_site_id].copy().reshape(3, 3)
        
        # 2. Get current joint positions and velocities
        q_curr = np.array([self.data.qpos[qadr] for qadr in self.joint_qposadr])
        qvel_curr = np.array([self.data.qvel[dofadr] for dofadr in self.joint_dofadr])

        # Apply sensor noise if enabled
        if self.sensor_noise:
            pos_curr += np.random.normal(0.0, self.noise_site, 3)
            q_curr += np.random.normal(0.0, self.noise_qpos, len(q_curr))
            qvel_curr += np.random.normal(0.0, self.noise_qvel, len(qvel_curr))
        
        # 3. Compute Cartesian tracking error
        err_pos = target_pos - pos_curr
        
        # Orientation error: axis-angle representation
        err_rot = 0.5 * (
            np.cross(mat_curr[:, 0], target_mat[:, 0]) +
            np.cross(mat_curr[:, 1], target_mat[:, 1]) +
            np.cross(mat_curr[:, 2], target_mat[:, 2])
        )
        
        # 4. Compute Jacobian
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.pinch_site_id)
        
        # Extract the columns corresponding to the 7 arm joints
        # The Franka arm joints are the first 7 dofs in this model
        J_pos = jacp[:, :7]
        J_rot = jacr[:, :7]
        J = np.vstack([J_pos, J_rot])
        
        # 5. Compute task space velocity
        dx_dot = J @ qvel_curr
        
        # 6. Compute task-space desired acceleration (PD control)
        a_task_pos = self.Kp_pos * err_pos - self.Kd_pos * dx_dot[:3]
        a_task_rot = self.Kp_ori * err_rot - self.Kd_ori * dx_dot[3:]
        a_task = np.concatenate([a_task_pos, a_task_rot])
        
        # 7. Damped Least-Squares (DLS) Pseudo-inverse: J* = J.T @ inv(J @ J.T + lambda^2 * I)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (self.damping**2) * np.eye(6))
        
        # 8. Get Joint Space Inertia Matrix (Mass Matrix)
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        M_arm = M_full[:7, :7]
        
        # 9. Compute joint-space acceleration command
        qacc_cmd = J_pinv @ a_task
        
        # 10. Compute torques with gravity & Coriolis bias compensation
        # qfrc_bias contains Coriolis, centrifugal, and gravity forces
        bias_forces = self.data.qfrc_bias[:7]
        tau = M_arm @ qacc_cmd + bias_forces
        
        # 11. Add Null-Space control to pull redundant joints to home configuration
        # Null-space projection matrix: P = I - J_pinv @ J
        I_joint = np.eye(7)
        P_null = I_joint - J_pinv @ J
        
        a_null = self.Kp_null * (self.home_qpos - q_curr) - self.Kd_null * qvel_curr
        tau_null = M_arm @ (P_null @ a_null)
        tau += tau_null
        
        # Clip torques to actuator limits for the first 7 joints
        # Franka joint torque limits are typically in the range [-87, 87] for joints 1-4 and [-12, 12] for joints 5-7.
        torque_limits = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
        tau = np.clip(tau, -torque_limits, torque_limits)
        
        return tau
