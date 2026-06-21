import numpy as np
import mujoco
from src.reactive_controller import ReactiveOSCController

class HybridOSCController(ReactiveOSCController):
    def __init__(self, model, data, config=None):
        super().__init__(model, data, config)
        
        # Get sensor address for grip_force
        self.sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "grip_force")
        if self.sensor_id >= 0:
            self.sensor_adr = model.sensor_adr[self.sensor_id]
            self.sensor_dim = model.sensor_dim[self.sensor_id]
        else:
            self.sensor_adr = -1
            self.sensor_dim = 0
            
        # Force control gains
        self.Kp_force = 40.0
        self.target_force = 0.5  # Target downward force of 0.5N

        # Force sensor noise
        if self.sensor_noise:
            rand_cfg = config.get('randomization', {})
            self.noise_force = rand_cfg.get('sensor_noise_force_std', 0.05)

    def compute_torques(self, target_pos, target_mat, force_control=False, cube_mass=0.05):
        """
        Computes OSC torques, optionally with Z-axis hybrid force control.
        """
        if not force_control or self.sensor_adr < 0:
            return super().compute_torques(target_pos, target_mat)
            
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
        
        # 3. Compute Cartesian tracking error (only X, Y for position)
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
        
        J_pos = jacp[:, :7]
        J_rot = jacr[:, :7]
        J = np.vstack([J_pos, J_rot])
        
        # 5. Compute task space velocity
        dx_dot = J @ qvel_curr
        
        # 6. Compute task-space desired acceleration
        # Position control for X, Y, and orientation
        a_task_pos_x = self.Kp_pos * err_pos[0] - self.Kd_pos * dx_dot[0]
        a_task_pos_y = self.Kp_pos * err_pos[1] - self.Kd_pos * dx_dot[1]
        
        # Force control for Z
        # Read current vertical force from F/T sensor
        force_data = self.data.sensordata[self.sensor_adr : self.sensor_adr + 3].copy()
        if self.sensor_noise:
            force_data += np.random.normal(0.0, self.noise_force, 3)
        
        # Compensate for gravity of the held cube
        # Pulling down is negative Z, so adding gravity_force offsets the weight
        gravity_force = cube_mass * 9.80665
        f_actual = force_data[2] + gravity_force
        
        # Clip to positive range (we only care about compression contact force)
        f_actual = np.clip(f_actual, 0.0, 2.0)
        
        err_force = self.target_force - f_actual
        
        # Use lower gain (e.g. 15.0) and clip target force acceleration to prevent instability
        a_task_pos_z = -15.0 * err_force
        a_task_pos_z = np.clip(a_task_pos_z, -5.0, 5.0)  # Safe acceleration bounds
        
        a_task_pos = np.array([a_task_pos_x, a_task_pos_y, a_task_pos_z])
        a_task_rot = self.Kp_ori * err_rot - self.Kd_ori * dx_dot[3:]
        a_task = np.concatenate([a_task_pos, a_task_rot])
        
        # 7. Damped Least-Squares (DLS) Pseudo-inverse
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (self.damping**2) * np.eye(6))
        
        # 8. Get Mass Matrix
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        M_arm = M_full[:7, :7]
        
        # 9. Compute joint-space acceleration command
        qacc_cmd = J_pinv @ a_task
        
        # 10. Compute torques with gravity & Coriolis bias compensation
        bias_forces = self.data.qfrc_bias[:7]
        tau = M_arm @ qacc_cmd + bias_forces
        
        # 11. Add Null-Space control
        I_joint = np.eye(7)
        P_null = I_joint - J_pinv @ J
        a_null = self.Kp_null * (self.home_qpos - q_curr) - self.Kd_null * qvel_curr
        tau_null = M_arm @ (P_null @ a_null)
        tau += tau_null
        
        # Clip torques to actuator limits
        torque_limits = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
        tau = np.clip(tau, -torque_limits, torque_limits)
        
        return tau
