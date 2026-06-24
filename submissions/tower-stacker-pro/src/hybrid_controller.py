import numpy as np
import mujoco
from src.reactive_controller import ReactiveOSCController

class HybridOSCController(ReactiveOSCController):
    """
    Extends ReactiveOSCController with Z-axis hybrid force-position control
    for gentle cube placement. Force control is ONLY active when the
    controller is in HEALTHY regime — near singularity, force direction
    from the Jacobian is unreliable so we fall back to pure position control.
    """
    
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
        
        # F/T sensor lowpass filter state
        self._ft_filtered = None
        self._ft_alpha = 0.15

        # Force sensor noise
        if self.sensor_noise:
            rand_cfg = config.get('randomization', {})
            self.noise_force = rand_cfg.get('sensor_noise_force_std', 0.05)

    def compute_torques(self, target_pos, target_mat, force_control=False, cube_mass=0.05, disable_scaling=False):
        """
        Computes OSC torques, optionally with Z-axis hybrid force control.
        Force control is gated by controller regime — only active when HEALTHY.
        """
        # Cache nominal values
        if not hasattr(self, '_nominal_Kp_ori'):
            self._nominal_Kp_ori = self.Kp_ori
            self._nominal_Kd_ori = self.Kd_ori
            
        # Scale orientation gains based on target Z to allow gripper tilt near workspace boundaries
        z_target = target_pos[2]
        if z_target > 0.63 and not disable_scaling:
            scale = max(0.005, 10.0 ** (-2.0 * (z_target - 0.63) / 0.08))
        else:
            scale = 1.0
            
        self.Kp_ori = self._nominal_Kp_ori * scale
        self.Kd_ori = self._nominal_Kd_ori * scale

        # Safety gate: bypass force control if not in HEALTHY regime
        # or if no sensor is available
        if not force_control or self.sensor_adr < 0:
            return super().compute_torques(target_pos, target_mat, disable_scaling=disable_scaling)
        
        # Run parent's compute first to get regime info (updates self.diag)
        # We need the regime check BEFORE deciding force vs position
        # So we peek at the Jacobian conditioning first
        pos_curr = self.data.site_xpos[self.pinch_site_id].copy()
        mat_curr = self.data.site_xmat[self.pinch_site_id].copy().reshape(3, 3)
        q_curr = np.array([self.data.qpos[qadr] for qadr in self.joint_qposadr])
        qvel_curr = np.array([self.data.qvel[dofadr] for dofadr in self.joint_dofadr])

        # Apply sensor noise if enabled
        if self.sensor_noise:
            pos_curr += np.random.normal(0.0, self.noise_site, 3)
            q_curr += np.random.normal(0.0, self.noise_qpos, len(q_curr))
            qvel_curr += np.random.normal(0.0, self.noise_qvel, len(qvel_curr))
        
        # Quick Jacobian SVD check for regime
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.pinch_site_id)
        J_pos = jacp[:, :7]
        J_rot = jacr[:, :7]
        J = np.vstack([J_pos, J_rot])
        
        U, S, Vt = np.linalg.svd(J, full_matrices=False)
        s_min = S[-1]
        self.diag["s_min"] = float(s_min)
        
        # If not in HEALTHY regime, fall back to parent's adaptive control
        if s_min <= self.SIGMA_HEALTHY:
            return super().compute_torques(target_pos, target_mat, disable_scaling=disable_scaling)
        
        self.diag["regime"] = "HEALTHY"
        self.diag["fallback_active"] = False
        
        # ─── HYBRID FORCE-POSITION CONTROL (HEALTHY only) ───
        
        # Compute tracking errors
        err_pos = target_pos - pos_curr
        err_rot = 0.5 * (
            np.cross(mat_curr[:, 0], target_mat[:, 0]) +
            np.cross(mat_curr[:, 1], target_mat[:, 1]) +
            np.cross(mat_curr[:, 2], target_mat[:, 2])
        )
        self.diag["task_err_norm"] = float(np.linalg.norm(err_pos))
        
        # Task-space velocity
        dx_dot = J @ qvel_curr
        
        # Position control for X, Y
        a_task_pos_x = self.Kp_pos * err_pos[0] - self.Kd_pos * dx_dot[0]
        a_task_pos_y = self.Kp_pos * err_pos[1] - self.Kd_pos * dx_dot[1]
        
        # Force control for Z — read and filter sensor
        force_data = self.data.sensordata[self.sensor_adr : self.sensor_adr + 3].copy()
        if self.sensor_noise:
            force_data += np.random.normal(0.0, self.noise_force, 3)
        
        # Lowpass filter F/T readings
        force_data = self._lowpass_ft(force_data)
        
        # Safety: bail out if force is implausibly high (crash condition)
        if np.linalg.norm(force_data) > 30.0:
            return super().compute_torques(target_pos, target_mat, disable_scaling=disable_scaling)
        
        # Compensate for gravity of the held cube
        gravity_force = cube_mass * 9.80665
        f_actual = force_data[2] + gravity_force
        f_actual = np.clip(f_actual, 0.0, 2.0)
        
        err_force = self.target_force - f_actual
        
        # Use lower gain and clip to prevent instability
        a_task_pos_z = -15.0 * err_force
        a_task_pos_z = np.clip(a_task_pos_z, -5.0, 5.0)
        
        a_task_pos = np.array([a_task_pos_x, a_task_pos_y, a_task_pos_z])
        a_task_rot = self.Kp_ori * err_rot - self.Kd_ori * dx_dot[3:]
        a_task = np.concatenate([a_task_pos, a_task_rot])
        
        # DLS pseudo-inverse (guaranteed HEALTHY here, use low damping)
        lam = self.damping
        S_damped_inv = S / (S**2 + lam**2)
        J_pinv = Vt.T @ np.diag(S_damped_inv) @ U.T
        
        qdd_task = J_pinv @ a_task
        
        # Null-space posture task
        N = np.eye(7) - J_pinv @ J
        a_null = self.Kp_null * (self.q_posture - q_curr) - self.Kd_null * qvel_curr
        a_null += self._joint_limit_avoidance(q_curr)
        qdd_null = N @ a_null
        
        qdd_cmd = qdd_task + qdd_null
        tau = self._inverse_dynamics(qdd_cmd)
        
        # Clip torques to actuator limits
        tau = np.clip(tau, -self.torque_limits, self.torque_limits)
        
        return tau
    
    def _lowpass_ft(self, ft_raw):
        """Exponential moving average filter for F/T sensor readings."""
        if self._ft_filtered is None:
            self._ft_filtered = ft_raw.copy()
        self._ft_filtered = self._ft_alpha * ft_raw + (1 - self._ft_alpha) * self._ft_filtered
        return self._ft_filtered.copy()
