import numpy as np
import mujoco

class ReactiveOSCController:
    """
    Operational Space Controller with Selectively-Damped Least-Squares (SDLS)
    and automatic joint-space fallback near kinematic singularities.
    
    Three regimes based on smallest singular value of Jacobian:
    - HEALTHY (s_min > 0.10): Standard DLS with low damping
    - DEGRADED (0.015 < s_min < 0.10): SDLS with per-axis damping  
    - CRITICAL (s_min < 0.015): Joint-space PD fallback
    """
    
    # Singularity regime thresholds
    SIGMA_HEALTHY = 0.10
    SIGMA_DEGRADED = 0.04
    SIGMA_CRITICAL = 0.015
    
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
            
        # Controller gains (INCREASED for better tracking)
        self.Kp_pos = 1200.0
        self.Kd_pos = 80.0
        self.Kp_ori = 800.0
        self.Kd_ori = 60.0
        self.damping = 0.01
        
        # Null-space gains (INCREASED for stronger posture control)
        self.Kp_null = 20.0
        self.Kd_null = 8.0
        
        # Posture target: elbow down, joints away from limits
        self.q_posture = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

        # Sensor noise configuration
        self.sensor_noise = False
        if config and 'randomization' in config and config['randomization'].get('sensor_noise', False):
            self.sensor_noise = True
            rand_cfg = config['randomization']
            self.noise_qpos = rand_cfg.get('sensor_noise_qpos_std', 0.001)
            self.noise_qvel = rand_cfg.get('sensor_noise_qvel_std', 0.01)
            self.noise_site = rand_cfg.get('sensor_noise_site_std', 0.002)
        
        # Joint limits cache
        self.q_min = np.array([model.jnt_range[jid][0] for jid in self.joint_ids])
        self.q_max = np.array([model.jnt_range[jid][1] for jid in self.joint_ids])
        
        # Torque limits per joint (Franka specs)
        self.torque_limits = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
        
        # Diagnostics (read by robot_controller for state decisions)
        self.diag = {
            "regime": "HEALTHY",
            "s_min": 1.0,
            "task_err_norm": 0.0,
            "fallback_active": False,
        }
        
        # Stuck detection state
        self._err_history = []
        self._stuck_steps = 0

    def compute_torques(self, target_pos, target_mat, disable_scaling=False):
        """
        Computes joint torques for the 7-DOF arm using adaptive OSC.
        Automatically switches between 3 control regimes based on Jacobian conditioning.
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
        
        self.diag["task_err_norm"] = float(np.linalg.norm(err_pos))
        
        # 4. Compute Jacobian
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.pinch_site_id)
        
        J_pos = jacp[:, :7]
        J_rot = jacr[:, :7]
        J = np.vstack([J_pos, J_rot])
        
        # 5. SVD for singularity analysis
        U, S, Vt = np.linalg.svd(J, full_matrices=False)
        s_min = S[-1]
        self.diag["s_min"] = float(s_min)
        
        # 6. Choose control regime based on smallest singular value
        if s_min > self.SIGMA_HEALTHY:
            self.diag["regime"] = "HEALTHY"
            self.diag["fallback_active"] = False
            tau = self._compute_osc_dls(J, err_pos, err_rot, qvel_curr, U, S, Vt, q_curr)
            
        elif s_min > self.SIGMA_CRITICAL:
            self.diag["regime"] = "DEGRADED"
            self.diag["fallback_active"] = False
            tau = self._compute_osc_sdls(J, err_pos, err_rot, qvel_curr, U, S, Vt, q_curr, target_pos)
            
        else:
            self.diag["regime"] = "CRITICAL"
            self.diag["fallback_active"] = True
            tau = self._compute_joint_fallback(q_curr, qvel_curr, target_pos)
        
        # 7. Clip torques to actuator limits
        tau = np.clip(tau, -self.torque_limits, self.torque_limits)
        
        return tau
    
    # ─────────────────────────────────────────────────────
    # CONTROL REGIME: HEALTHY — Standard DLS
    # ─────────────────────────────────────────────────────
    
    def _compute_osc_dls(self, J, err_pos, err_rot, qvel, U, S, Vt, q):
        """Standard DLS with constant low damping. Used when far from singularity."""
        lam = self.damping
        
        # Damped pseudo-inverse via SVD (numerically stable)
        S_damped_inv = S / (S**2 + lam**2)
        J_pinv = Vt.T @ np.diag(S_damped_inv) @ U.T
        
        # Task-space desired acceleration (PD control)
        dx_dot = J @ qvel
        a_pos = self.Kp_pos * err_pos - self.Kd_pos * dx_dot[:3]
        a_rot = self.Kp_ori * err_rot - self.Kd_ori * dx_dot[3:]
        a_task = np.concatenate([a_pos, a_rot])
        
        qdd_task = J_pinv @ a_task
        
        # Null-space posture task
        N = np.eye(7) - J_pinv @ J
        a_null = self.Kp_null * (self.q_posture - q) - self.Kd_null * qvel
        a_null += self._joint_limit_avoidance(q)
        qdd_null = N @ a_null
        
        qdd_cmd = qdd_task + qdd_null
        return self._inverse_dynamics(qdd_cmd)
    
    # ─────────────────────────────────────────────────────
    # CONTROL REGIME: DEGRADED — Selectively-Damped LS
    # ─────────────────────────────────────────────────────
    
    def _compute_osc_sdls(self, J, err_pos, err_rot, qvel, U, S, Vt, q, target_pos):
        """
        Selectively-Damped Least-Squares (SDLS): damp ONLY the directions
        corresponding to small singular values. Other directions retain full gain.
        This preserves motion in non-singular directions while damping only the
        problematic one(s).
        """
        dx_dot = J @ qvel
        a_pos = self.Kp_pos * err_pos - self.Kd_pos * dx_dot[:3]
        a_rot = self.Kp_ori * err_rot - self.Kd_ori * dx_dot[3:]
        a_task = np.concatenate([a_pos, a_rot])
        
        # Per-singular-value adaptive damping
        qdd_task = np.zeros(7)
        for i, s_i in enumerate(S):
            if s_i < self.SIGMA_HEALTHY:
                # Quadratic ramp from base_damping to 0.30 as s → SIGMA_CRITICAL
                ratio = (self.SIGMA_HEALTHY - s_i) / (self.SIGMA_HEALTHY - self.SIGMA_CRITICAL)
                ratio = min(ratio, 1.0)
                lam_i = self.damping + (0.30 - self.damping) * (ratio ** 2)
            else:
                lam_i = self.damping
            
            s_inv = s_i / (s_i**2 + lam_i**2)
            u_i = U[:, i]
            v_i = Vt[i, :]
            qdd_task += s_inv * (u_i @ a_task) * v_i
        
        # Stronger nullspace in degraded regime (helps escape singular config)
        S_inv_proj = S / (S**2 + 0.05**2)
        J_pinv_proj = Vt.T @ np.diag(S_inv_proj) @ U.T
        N = np.eye(7) - J_pinv_proj @ J
        a_null = 3.0 * self.Kp_null * (self.q_posture - q) - 1.5 * self.Kd_null * qvel
        a_null += self._joint_limit_avoidance(q)
        qdd_null = N @ a_null
        
        qdd_cmd = qdd_task + qdd_null
        return self._inverse_dynamics(qdd_cmd)
    
    # ─────────────────────────────────────────────────────
    # CONTROL REGIME: CRITICAL — Joint-Space Fallback
    # ─────────────────────────────────────────────────────
    
    def _compute_joint_fallback(self, q, qvel, target_pos):
        """
        Joint-space PD controller — used when Jacobian is near-singular.
        Drives joints toward a safe posture biased toward the target direction.
        This naturally moves the arm OUT of singular configurations.
        """
        q_goal = self.q_posture.copy()
        
        # Bias joint 1 (base yaw) toward target azimuth
        target_yaw = np.arctan2(target_pos[1], target_pos[0])
        q_goal[0] = target_yaw
        
        # Bias joint 4 toward middle of range (escape from upper limit)
        q_goal[3] = 0.5 * (self.q_min[3] + self.q_max[3])
        
        # If target is far horizontally, slightly extend
        target_dist = np.linalg.norm(target_pos[:2])
        if target_dist > 0.55:
            q_goal[1] = -0.4
            q_goal[3] = -1.8
        
        # Joint-space PD (high gains, no Jacobian needed)
        Kp_j = np.array([300.0, 300.0, 200.0, 300.0, 100.0, 100.0, 80.0])
        Kd_j = np.array([30.0, 30.0, 25.0, 30.0, 15.0, 15.0, 10.0])
        
        qdd_cmd = Kp_j * (q_goal - q) - Kd_j * qvel
        qdd_cmd = np.clip(qdd_cmd, -20.0, 20.0)
        return self._inverse_dynamics(qdd_cmd)
    
    # ─────────────────────────────────────────────────────
    # HELPER METHODS
    # ─────────────────────────────────────────────────────
    
    def _inverse_dynamics(self, qdd_cmd):
        """Full inverse dynamics: tau = M * qdd + qfrc_bias."""
        bias = self.data.qfrc_bias[:7].copy()
        M_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, M_full, self.data.qM)
        M = M_full[:7, :7]
        return M @ qdd_cmd + bias
    
    def _joint_limit_avoidance(self, q):
        """Quadratic spring force near joint limits (stable formulation)."""
        a = np.zeros(7)
        buffer = 0.15  # 0.15 rad buffer zone
        k_limit = 400.0  # spring constant
        for i in range(7):
            jid = self.joint_ids[i]
            if self.model.jnt_limited[jid]:
                low, high = self.model.jnt_range[jid]
                dist_low = q[i] - low
                dist_high = high - q[i]
                
                if dist_low < buffer:
                    a[i] += k_limit * (buffer - dist_low)**2
                elif dist_high < buffer:
                    a[i] -= k_limit * (buffer - dist_high)**2
        return a
    
    # ─────────────────────────────────────────────────────
    # STUCK DETECTION (called by robot_controller)
    # ─────────────────────────────────────────────────────
    
    def update_stuck_detection(self, err_norm, window=200, eps=1e-3):
        """
        Returns True if controller appears stuck (error not decreasing).
        Called at 500Hz from the state machine.
        """
        self._err_history.append(err_norm)
        if len(self._err_history) > window:
            self._err_history.pop(0)
        
        if len(self._err_history) < window:
            return False
        
        # Stuck = err barely changing over window while still large
        recent_range = max(self._err_history) - min(self._err_history)
        if recent_range < eps and err_norm > 0.05:
            self._stuck_steps += 1
            return self._stuck_steps > 150  # confirmed stuck for 150 checks (~0.3s after 0.4s window)
        else:
            self._stuck_steps = 0
            return False
    
    def reset_stuck(self):
        """Reset stuck detection state."""
        self._err_history.clear()
        self._stuck_steps = 0
