import math
import numpy as np
import mujoco
from src.hybrid_controller import HybridOSCController
from src.adaptive_grip import AdaptiveGripController

# ═══════════════════════════════════════════════════════
# REACHABILITY UTILITIES (Layer 1: Prevention)
# ═══════════════════════════════════════════════════════

# Franka effective workspace constraints (measured from base)
FRANKA_REACH_MAX = 1.15      # safe 3D reach with orientation compliance
FRANKA_Z_MAX = 0.95           # max Z (8 cubes at 5cm each on 0.5m platform = 0.90)
FRANKA_Z_MIN = 0.10          # min Z (table height)
FRANKA_BASE_XY = np.array([0.0, 0.0])  # base position in XY

# Hover offsets — ADAPTIVE (replaces fixed 0.06m)
HOVER_OFFSET_BASE = 0.04     # default hover above place target
HOVER_OFFSET_MIN = 0.025     # minimum when near workspace edge


def is_reachable(target_xyz, margin=0.02):
    """
    Check if a Cartesian target is within Franka's safe workspace.
    Returns: (bool, str) — (reachable, reason if not)
    """
    dx = target_xyz[0] - FRANKA_BASE_XY[0]
    dy = target_xyz[1] - FRANKA_BASE_XY[1]
    horizontal = np.sqrt(dx**2 + dy**2)
    z = target_xyz[2]
    
    # Sphere check (3D reach from base)
    full_reach = np.sqrt(horizontal**2 + z**2)
    if full_reach > FRANKA_REACH_MAX - margin:
        return False, f"out_of_sphere(r={full_reach:.3f})"
    
    if z > FRANKA_Z_MAX - margin:
        return False, f"z_too_high({z:.3f})"
    if z < FRANKA_Z_MIN + margin:
        return False, f"z_too_low({z:.3f})"
    
    # Inner deadzone (Franka can't fold to itself)
    if horizontal < 0.15:
        return False, f"too_close_to_base(r={horizontal:.3f})"
    
    return True, "ok"


def project_to_reachable(target_xyz):
    """
    If target is outside reach sphere, project it radially inward.
    Returns: projected_target, was_modified
    """
    dx = target_xyz[0] - FRANKA_BASE_XY[0]
    dy = target_xyz[1] - FRANKA_BASE_XY[1]
    z = target_xyz[2]
    
    full_reach = np.sqrt(dx**2 + dy**2 + z**2)
    safe_reach = FRANKA_REACH_MAX - 0.02
    
    if full_reach <= safe_reach:
        return target_xyz.copy(), False
    
    # Project radially inward
    scale = safe_reach / full_reach
    projected = np.array([
        FRANKA_BASE_XY[0] + dx * scale,
        FRANKA_BASE_XY[1] + dy * scale,
        max(z * scale, FRANKA_Z_MIN + 0.05),
    ])
    return projected, True


def compute_adaptive_hover(place_target_xyz):
    """
    Reduce hover offset when place target is near workspace edge.
    Prevents hover-target from being unreachable.
    """
    dx = place_target_xyz[0] - FRANKA_BASE_XY[0]
    dy = place_target_xyz[1] - FRANKA_BASE_XY[1]
    z = place_target_xyz[2]
    full_reach = np.sqrt(dx**2 + dy**2 + z**2)
    
    margin_to_edge = FRANKA_REACH_MAX - full_reach
    
    if margin_to_edge < 0.04:
        return HOVER_OFFSET_MIN
    elif margin_to_edge < 0.10:
        ratio = (margin_to_edge - 0.04) / 0.06
        return HOVER_OFFSET_MIN + ratio * (HOVER_OFFSET_BASE - HOVER_OFFSET_MIN)
    else:
        return HOVER_OFFSET_BASE


class RobotController:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        
        # Get IDs for arm joints and actuators
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 9)]
        self.joint_qposadr = [model.jnt_qposadr[jid] for jid in self.joint_ids]
        self.joint_dofadr = [model.jnt_dofadr[jid] for jid in self.joint_ids]
        
        # Site ID for end-effector pinch point
        self.pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        
        # Instantiate hybrid OSC controller
        self.osc_controller = HybridOSCController(model, data, config)
        
        # Instantiate adaptive grip controller
        self.adaptive_grip = AdaptiveGripController(model, data)
        
        # Deactivate position actuators for the first 7 arm joints (force them to zero gain/bias)
        for i in range(7):
            act_id = self.actuator_ids[i]
            model.actuator_gainprm[act_id, :] = 0.0
            model.actuator_biasprm[act_id, :] = 0.0
            
        # Get body IDs of cubes
        self.cube_body_ids = []
        for i in range(1, 9):
            cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube{i}")
            if cube_id >= 0:
                self.cube_body_ids.append(cube_id)
                
        # Home joints configuration
        self.home_qpos = np.array(self.config['robot']['home_qpos'])
        
        # Trajectory execution state (Cartesian and Joint Space variables)
        self.q_start = np.zeros(7)
        self.q_target = np.zeros(7)
        self.q_cmd = np.zeros(7)
        self.pos_start = np.zeros(3)
        self.pos_target = np.zeros(3)
        self.pos_cmd = np.zeros(3)
        self.traj_duration = 1.0
        self.traj_time = 0.0
        self.in_trajectory = False
        self.control_mode = "JointPD"
        
        # State machine states
        self.STATE_IDLE = 0
        self.STATE_MOVE_HOVER_PICK = 1
        self.STATE_DESCEND_PICK = 2
        self.STATE_CLOSE_GRIPPER = 3
        self.STATE_LIFT_PICK = 4
        self.STATE_MOVE_HOVER_PLACE = 5
        self.STATE_DESCEND_PLACE = 6
        self.STATE_OPEN_GRIPPER = 7
        self.STATE_LIFT_PLACE = 8
        self.STATE_RETRACT = 9
        self.STATE_DONE = 10
        self.STATE_RECOVERY = 11  # recovery: retract to safe waypoint
        
        self.state = self.STATE_IDLE
        self.state_time = 0.0
        
        # Stacking task tracking
        self.cube_index = 0
        self.cubes_stacked = 0
        self.max_cubes = 3
        self.retry_count = 0
        self.max_retries = 2
        self.current_cube_body_id = -1
        
        # Recovery tracking
        self._critical_start_time = None  # sim time when CRITICAL regime started
        self._recovery_retry = 0          # retry counter per recovery
        
        # Store home site orientation to use as target orientation
        self.target_rotation_matrix = None
        self.home_pinch_xmat = None
        self.place_pos = None
        self.place_mat = None
        self.place_hover_pos = None
        self.reset_to_home()


    def reset_to_home(self):
        # Set joints to home pose
        for i, jid in enumerate(self.joint_ids):
            qaddr = self.model.jnt_qposadr[jid]
            self.data.qpos[qaddr] = self.home_qpos[i]
            
        # Set gripper to open
        finger1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1")
        finger2_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2")
        self.data.qpos[self.model.jnt_qposadr[finger1_id]] = 0.04
        self.data.qpos[self.model.jnt_qposadr[finger2_id]] = 0.04
        
        # Reset actuators
        self.data.ctrl[0:7] = self.home_qpos
        self.data.ctrl[7] = 255 # Open
        
        # Reset applied force vector
        self.data.qfrc_applied[:] = 0.0
        
        # Update simulation forward kinematics
        mujoco.mj_forward(self.model, self.data)
        
        # Capture vertical home rotation matrix
        self.target_rotation_matrix = self.data.site_xmat[self.pinch_site_id].copy().reshape(3, 3)
        self.home_pinch_xmat = self.target_rotation_matrix.copy()
        
        # Reset control states
        self.in_trajectory = False
        self.state = self.STATE_IDLE
        self.state_time = 0.0
        self.cube_index = 0
        self.cubes_stacked = 0
        self.retry_count = 0
        self._critical_start_time = None
        self._recovery_retry = 0
        
        # Set initial commands
        self.control_mode = "JointPD"
        self.pos_cmd = self.data.site_xpos[self.pinch_site_id].copy()
        self.pos_target = self.pos_cmd.copy()
        self.q_cmd = self.home_qpos.copy()
        self.q_target = self.home_qpos.copy()

    def solve_ik(self, target_pos):
        # Kept for reference or backward compatibility
        q = np.zeros(7)
        for i, jid in enumerate(self.joint_ids):
            q[i] = self.data.qpos[self.model.jnt_qposadr[jid]]
        temp_data = mujoco.MjData(self.model)
        temp_data.qpos[:] = self.data.qpos[:]
        step_size = self.config['control']['ik_step_size']
        max_iters = self.config['control']['ik_max_iters']
        tol = self.config['control']['ik_tol']
        damping = self.config['control']['damping']
        target_mat = self.target_rotation_matrix
        success = False
        for iter_idx in range(max_iters):
            mujoco.mj_forward(self.model, temp_data)
            curr_pos = temp_data.site_xpos[self.pinch_site_id]
            err_pos = target_pos - curr_pos
            curr_mat = temp_data.site_xmat[self.pinch_site_id].reshape(3, 3)
            err_rot = 0.5 * (
                np.cross(curr_mat[:, 0], target_mat[:, 0]) +
                np.cross(curr_mat[:, 1], target_mat[:, 1]) +
                np.cross(curr_mat[:, 2], target_mat[:, 2])
            )
            err = np.concatenate([err_pos, err_rot])
            if np.linalg.norm(err) < tol:
                success = True
                break
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, temp_data, jacp, jacr, self.pinch_site_id)
            J = np.vstack([jacp, jacr])
            J_arm = J[:, :7]
            dq = np.linalg.solve(J_arm.T @ J_arm + damping**2 * np.eye(7), J_arm.T @ err)
            dq = np.clip(dq, -0.4, 0.4)
            for i, jid in enumerate(self.joint_ids):
                qaddr = self.model.jnt_qposadr[jid]
                temp_data.qpos[qaddr] += dq[i] * step_size
                if self.model.jnt_limited[jid]:
                    low, high = self.model.jnt_range[jid]
                    temp_data.qpos[qaddr] = np.clip(temp_data.qpos[qaddr], low, high)
        q_solved = np.zeros(7)
        for i, jid in enumerate(self.joint_ids):
            q_solved[i] = temp_data.qpos[self.model.jnt_qposadr[jid]]
        return q_solved, success

    def start_trajectory(self, target_pos, duration):
        self.pos_start = self.data.site_xpos[self.pinch_site_id].copy()
        self.pos_target = np.array(target_pos)
        self.traj_duration = duration
        self.traj_time = 0.0
        self.in_trajectory = True
        self.control_mode = "OSC"
        return True

    def start_joint_trajectory(self, target_qpos, duration):
        self.q_start = np.array([self.data.qpos[self.model.jnt_qposadr[jid]] for jid in self.joint_ids])
        self.q_target = np.array(target_qpos)
        self.traj_duration = duration
        self.traj_time = 0.0
        self.in_trajectory = True
        self.control_mode = "JointPD"
        return True

    def update_trajectory(self, dt):
        if not self.in_trajectory:
            return
            
        self.traj_time += dt
        if self.traj_time >= self.traj_duration:
            self.traj_time = self.traj_duration
            self.in_trajectory = False
            
        # Cosine s-curve profile for smooth interpolation
        s = self.traj_time / self.traj_duration
        s_smooth = 0.5 * (1.0 - math.cos(math.pi * s))
        
        if self.control_mode == "OSC":
            self.pos_cmd = self.pos_start + s_smooth * (self.pos_target - self.pos_start)
            
            # Early termination check:
            # If we've completed at least 40% of the duration and we are very close to the target
            if self.traj_time > 0.4 * self.traj_duration:
                pos_curr = self.data.site_xpos[self.pinch_site_id]
                err_dist = np.linalg.norm(self.pos_target - pos_curr)
                # Compute orientation error
                mat_curr = self.data.site_xmat[self.pinch_site_id].reshape(3, 3)
                err_rot = 0.5 * (
                    np.cross(mat_curr[:, 0], self.target_rotation_matrix[:, 0]) +
                    np.cross(mat_curr[:, 1], self.target_rotation_matrix[:, 1]) +
                    np.cross(mat_curr[:, 2], self.target_rotation_matrix[:, 2])
                )
                err_rot_norm = np.linalg.norm(err_rot)
                
                # If within 6mm distance error and 0.04 rad rotation error, we can transition early
                if err_dist < 0.006 and err_rot_norm < 0.04:
                    self.in_trajectory = False
        elif self.control_mode == "JointPD":
            self.q_cmd = self.q_start + s_smooth * (self.q_target - self.q_start)
            if self.traj_time > 0.4 * self.traj_duration:
                q_curr = np.array([self.data.qpos[qadr] for qadr in self.joint_qposadr])
                err_q = np.linalg.norm(self.q_target - q_curr)
                if err_q < 0.02:
                    self.in_trajectory = False

    def compute_joint_pd_torques(self, q_target):
        q_curr = np.array([self.data.qpos[qadr] for qadr in self.joint_qposadr])
        qvel_curr = np.array([self.data.qvel[dofadr] for dofadr in self.joint_dofadr])
        
        Kp_joint = 200.0
        Kd_joint = 20.0
        
        tau = Kp_joint * (q_target - q_curr) - Kd_joint * qvel_curr + self.data.qfrc_bias[:7]
        return tau

    def start_stacking(self, cube_count):
        self.max_cubes = cube_count
        self.cubes_stacked = 0
        self.cube_index = 0
        self.retry_count = 0
        self.state = self.STATE_MOVE_HOVER_PICK
        self.state_time = 0.0
        self.plan_next_pick()

    def compute_optimal_yaw(self, cube_pos):
        """
        Computes the optimal yaw rotation around Z-axis for picking a cube
        to maximize clearance between the open gripper fingers and the closest obstacle
        (either the platform or another active cube on the table).
        """
        obstacles = []
        
        # 1. Platform position
        platform_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "platform")
        if platform_id >= 0:
            obstacles.append(self.data.xpos[platform_id][:2].copy())
            
        # 2. Other cubes currently on the table (not yet stacked)
        for idx, body_id in enumerate(self.cube_body_ids):
            if idx != self.cube_index:
                pos = self.data.xpos[body_id].copy()
                if pos[2] < 0.55: # only if it is still on the table
                    obstacles.append(pos[:2])
                    
        # Find closest obstacle
        closest_obs = None
        min_dist = float('inf')
        for obs in obstacles:
            dist = np.linalg.norm(cube_pos[:2] - obs)
            if dist < min_dist:
                min_dist = dist
                closest_obs = obs
                
        if closest_obs is None or min_dist > 0.18:
            return 0.0 # default home orientation (yaw = 0)
            
        # Vector from closest obstacle to cube
        d = cube_pos[:2] - closest_obs
        alpha = np.arctan2(d[1], d[0])
        
        # Line connecting fingers is along local Y at yaw=0.
        # We want the fingers perpendicular to d, which means theta = alpha.
        theta = alpha
        
        # Gripper is symmetric under 180 deg rotation, wrap to [-pi/2, pi/2]
        theta = (theta + np.pi/2) % np.pi - np.pi/2
        return theta

    def plan_next_pick(self):
        self.current_cube_body_id = self.cube_body_ids[self.cube_index]
        cube_pos = self.data.xpos[self.current_cube_body_id].copy()
        
        # Compute optimal yaw rotation to avoid platform or other cubes
        theta = self.compute_optimal_yaw(cube_pos)
        R_z = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
        self.target_rotation_matrix = self.home_pinch_xmat @ R_z
        
        # Keep hover Z high (0.72m) to clear the tower during horizontal motion
        hover_pos = np.array([cube_pos[0], cube_pos[1], 0.72])
        self.start_trajectory(hover_pos, 1.2)
        # Open gripper
        self.data.ctrl[7] = 255 

    def get_dynamic_placement_pose(self):
        """
        Computes the target position and orientation for placement dynamically
        based on the actual platform pose (if no cubes are stacked) or the top
        cube of the stack (if cubes are stacked).
        """
        # Capture platform center pos and orientation
        platform_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "platform")
        plat_pos = self.data.xpos[platform_id]
        plat_mat = self.data.xmat[platform_id].reshape(3, 3)
        stack_normal = plat_mat[:, 2]

        if self.cubes_stacked == 0:
            # Platform thickness: size 0.08 0.08 0.01 (half size) means 0.01 thick.
            # Cube size: 0.025 (half size).
            # Total local Z offset of cube center from platform center: 0.01 + 0.025 = 0.035
            # Add 0.015 offset because we grasp 1.5cm above the cube center: 0.035 + 0.015 = 0.050
            place_pos = plat_pos + stack_normal * 0.050
            place_mat = plat_mat @ self.home_pinch_xmat
        else:
            # Top cube pose
            top_cube_body_id = self.cube_body_ids[self.cubes_stacked - 1]
            top_pos = self.data.xpos[top_cube_body_id]
            
            # The next cube's center should be at top_pos + stack_normal * 0.05
            # Add 0.015 offset because we grasp 1.5cm above the cube center: 0.05 + 0.015 = 0.065
            place_pos = top_pos + stack_normal * 0.065
            place_mat = plat_mat @ self.home_pinch_xmat
            
        return place_pos, place_mat

    def step(self, dt):
        self.state_time += dt
        
        # Update interpolation commands
        if self.in_trajectory:
            self.update_trajectory(dt)
        else:
            if self.control_mode == "OSC":
                self.pos_cmd = self.pos_target.copy()
            elif self.control_mode == "JointPD":
                self.q_cmd = self.q_target.copy()
                
        # Compute joint torques and write to qfrc_applied
        if self.control_mode == "OSC":
            force_ctrl = False
            if self.state == self.STATE_DESCEND_PLACE:
                sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "grip_force")
                if sensor_id >= 0:
                    sensor_adr = self.model.sensor_adr[sensor_id]
                    force_val = np.linalg.norm(self.data.sensordata[sensor_adr : sensor_adr + 3])
                    # Switch to force control only after contact is detected
                    if force_val > 0.15:
                        force_ctrl = True
                        
            cube_mass = 0.05
            if self.current_cube_body_id >= 0:
                cube_mass = self.model.body_mass[self.current_cube_body_id]
            # Enable orientation scaling only during placement states to prevent snap-back and sweep collisions
            disable_scale = (self.state not in [
                self.STATE_MOVE_HOVER_PLACE, 
                self.STATE_DESCEND_PLACE, 
                self.STATE_OPEN_GRIPPER, 
                self.STATE_LIFT_PLACE
            ])
            tau = self.osc_controller.compute_torques(
                self.pos_cmd, self.target_rotation_matrix, 
                force_control=force_ctrl, cube_mass=cube_mass,
                disable_scaling=disable_scale
            )
        else:
            tau = self.compute_joint_pd_torques(self.q_cmd)
            
        self.data.qfrc_applied[:7] = tau
        
        # ─── Layer 2+3: Stuck & singularity detection ───
        if self.control_mode == "OSC" and self.state not in [
            self.STATE_IDLE, self.STATE_DONE, self.STATE_RECOVERY,
            self.STATE_CLOSE_GRIPPER, self.STATE_OPEN_GRIPPER
        ]:
            diag = self.osc_controller.diag
            err_norm = diag.get("task_err_norm", 0.0)
            regime = diag.get("regime", "HEALTHY")
            
            # Check stuck (error plateaued while still large)
            is_stuck = self.osc_controller.update_stuck_detection(err_norm)
            if is_stuck:
                print(f"[RECOVERY] Stuck detected in state {self.state}, err={err_norm:.4f}")
                return self._enter_recovery()
            
            # Check prolonged CRITICAL regime (>0.5s in singularity)
            if regime == "CRITICAL":
                if self._critical_start_time is None:
                    self._critical_start_time = self.data.time
                elif self.data.time - self._critical_start_time > 0.5:
                    print(f"[RECOVERY] CRITICAL singularity >0.5s in state {self.state}, s_min={diag.get('s_min', 0):.4f}")
                    return self._enter_recovery()
            else:
                self._critical_start_time = None
        
        # Update adaptive gripper control and get status
        grip_status, grip_done = self.adaptive_grip.update(self.state, self.state_time, dt)
        
        if not hasattr(self, 'step_count'):
            self.step_count = 0
        self.step_count += 1
        if self.step_count % 100 == 0:
            pos_curr = self.data.site_xpos[self.pinch_site_id]
            diag = self.osc_controller.diag
            print(f"[DEBUG step] state={self.state} mode={self.control_mode} cmd={self.pos_cmd.round(3)} curr={pos_curr.round(3)} err={np.linalg.norm(self.pos_cmd - pos_curr):.4f}")
            print(f"             regime={diag.get('regime','?')} s_min={diag.get('s_min',0):.4f} fallback={diag.get('fallback_active',False)}")
            print(f"             gripper: {grip_status}")
            
        # If still in trajectory, do not trigger state machine transitions yet
        if self.in_trajectory:
            if "Slip" in grip_status:
                return f"Moving ({grip_status})"
            return "Moving"
            
        # Ensure we actually reached the target position before transitioning (for free-space motions)
        if self.control_mode == "OSC" and self.state in [
            self.STATE_MOVE_HOVER_PICK, 
            self.STATE_LIFT_PICK, 
            self.STATE_MOVE_HOVER_PLACE, 
            self.STATE_LIFT_PLACE,
            self.STATE_DESCEND_PICK,
            self.STATE_DESCEND_PLACE,
        ]:
            pos_curr = self.data.site_xpos[self.pinch_site_id]
            err_dist = np.linalg.norm(self.pos_target - pos_curr)
            # Per-state convergence thresholds (tighter for picking/placing)
            converge_thresholds = {
                self.STATE_MOVE_HOVER_PICK: 0.035,
                self.STATE_DESCEND_PICK: 0.020,
                self.STATE_MOVE_HOVER_PLACE: 0.035,
                self.STATE_DESCEND_PLACE: 0.008,
                self.STATE_LIFT_PICK: 0.040,
                self.STATE_LIFT_PLACE: 0.040,
            }
            # Per-state timeouts
            timeout_map = {
                self.STATE_MOVE_HOVER_PICK: 1.8,
                self.STATE_DESCEND_PICK: 1.2,
                self.STATE_MOVE_HOVER_PLACE: 2.0,
                self.STATE_DESCEND_PLACE: 1.2,
                self.STATE_LIFT_PICK: 1.2,
                self.STATE_LIFT_PLACE: 1.2,
            }
            threshold = converge_thresholds.get(self.state, 0.025)
            timeout = timeout_map.get(self.state, 4.0)
            
            # Check contact force for descend place early exit
            contact_made = False
            if self.state == self.STATE_DESCEND_PLACE:
                sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "grip_force")
                if sensor_id >= 0:
                    sensor_adr = self.model.sensor_adr[sensor_id]
                    force_val = np.linalg.norm(self.data.sensordata[sensor_adr : sensor_adr + 3])
                    if force_val > 0.15:
                        contact_made = True
            
            # Compute orientation error
            mat_curr = self.data.site_xmat[self.pinch_site_id].reshape(3, 3)
            err_rot = 0.5 * (
                np.cross(mat_curr[:, 0], self.target_rotation_matrix[:, 0]) +
                np.cross(mat_curr[:, 1], self.target_rotation_matrix[:, 1]) +
                np.cross(mat_curr[:, 2], self.target_rotation_matrix[:, 2])
            )
            err_rot_norm = np.linalg.norm(err_rot)
            
            ori_converged = True
            if self.state in [self.STATE_MOVE_HOVER_PICK, self.STATE_MOVE_HOVER_PLACE]:
                ori_converged = (err_rot_norm < 0.08)
                
            if (err_dist > threshold or not ori_converged) and not contact_made:
                if self.state_time < timeout:
                    return f"Waiting to reach target (err={err_dist:.4f}, rot_err={err_rot_norm:.4f})"
                else:
                    # ─── CRITICAL SAFETY GATE ───
                    # If DESCEND_PLACE timed out with large err, do NOT release
                    if self.state == self.STATE_DESCEND_PLACE and err_dist > 0.03:
                        print(f"[RECOVERY] DESCEND_PLACE timeout with err={err_dist:.4f} > 0.03 — refusing to release")
                        return self._enter_recovery()
                    print(f"[WARNING] State {self.state} timeout. Err={err_dist:.4f}, rot_err={err_rot_norm:.4f}")
            
        # State Machine logic when trajectory finishes
        if self.state == self.STATE_MOVE_HOVER_PICK:
            self.state = self.STATE_DESCEND_PICK
            self.state_time = 0.0
            cube_pos = self.data.xpos[self.current_cube_body_id].copy()
            # Descend to center of the cube (1.5cm offset above center to avoid finger collisions)
            grasp_pos = cube_pos + np.array([0.0, 0.0, 0.015])
            self.start_trajectory(grasp_pos, 0.8)
            return "Descending to cube"
            
        elif self.state == self.STATE_DESCEND_PICK:
            # Gripper is at cube. Close it.
            self.state = self.STATE_CLOSE_GRIPPER
            self.state_time = 0.0
            return "Grasping cube"
            
        elif self.state == self.STATE_CLOSE_GRIPPER:
            # Wait for gripper to stabilize contact
            if grip_done:
                # Lift cube to a safe height clearing any stacked cubes (dynamic Z offset)
                self.state = self.STATE_LIFT_PICK
                self.state_time = 0.0
                cube_pos = self.data.xpos[self.current_cube_body_id].copy()
                lift_z = max(0.72, 0.51 + 0.05 * self.cubes_stacked + 0.05)
                lift_pos = np.array([cube_pos[0], cube_pos[1], lift_z])
                self.start_trajectory(lift_pos, 0.8)
                return "Lifting cube"
            return grip_status
            
        elif self.state == self.STATE_LIFT_PICK:
            # Grasp check: verify if the cube was successfully lifted
            cube_pos = self.data.xpos[self.current_cube_body_id]
            pinch_pos = self.data.site_xpos[self.pinch_site_id]
            distance = np.linalg.norm(cube_pos - pinch_pos)
            print(f"DEBUG GRASP check: cube {self.cube_index+1} pos={cube_pos.round(4)}, pinch={pinch_pos.round(4)}, dist={distance:.4f}")
            
            if distance > 0.05: # Cube is not in gripper (it fell or missed)
                if self.retry_count < self.max_retries:
                    self.retry_count += 1
                    self.state = self.STATE_MOVE_HOVER_PICK
                    self.state_time = 0.0
                    self.plan_next_pick()
                    return f"Grasp failed! Retrying pick (attempt {self.retry_count})"
                else:
                    # Retry limit exceeded, skip this cube
                    self.state = self.STATE_RETRACT
                    self.state_time = 0.0
                    self.start_joint_trajectory(self.home_qpos, 1.5)
                    return "Pick failed. Retracting."
            
            # Successfully lifted! Now move to hover above platform
            self.state = self.STATE_MOVE_HOVER_PLACE
            self.state_time = 0.0
            self.osc_controller.reset_stuck()
            self._critical_start_time = None
            
            self.place_pos, self.place_mat = self.get_dynamic_placement_pose()
            self.target_rotation_matrix = self.place_mat.copy()
            platform_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "platform")
            normal = self.data.xmat[platform_id].reshape(3, 3)[:, 2]
            
            # ─── ADAPTIVE HOVER HEIGHT (Layer 1: Prevention) ───
            hover_offset = compute_adaptive_hover(self.place_pos)
            self.place_hover_pos = self.place_pos + normal * hover_offset
            
            # ─── REACHABILITY VALIDATION ───
            reachable, reason = is_reachable(self.place_hover_pos)
            if not reachable:
                print(f"[REACHABILITY] Hover target unreachable: {reason}")
                self.place_hover_pos, modified = project_to_reachable(self.place_hover_pos)
                if modified:
                    print(f"[REACHABILITY] Projected hover to {self.place_hover_pos.round(3)}")
            
            # Also validate the place target itself
            reachable_place, reason_place = is_reachable(self.place_pos)
            if not reachable_place:
                print(f"[REACHABILITY] Place target unreachable: {reason_place}")
                self.place_pos, _ = project_to_reachable(self.place_pos)
            
            self.start_trajectory(self.place_hover_pos, 1.2)
            return "Moving to stack"
            
        elif self.state == self.STATE_MOVE_HOVER_PLACE:
            # Hovering above stack. Descend to place.
            self.state = self.STATE_DESCEND_PLACE
            self.state_time = 0.0
            
            self.target_rotation_matrix = self.place_mat.copy()
            self.start_trajectory(self.place_pos, 0.8)
            return "Placing cube"
            
        elif self.state == self.STATE_DESCEND_PLACE:
            # ─── CONVERGENCE GATE: verify we actually reached the place target ───
            pos_curr = self.data.site_xpos[self.pinch_site_id]
            err_place = np.linalg.norm(self.place_pos - pos_curr)
            
            # Read force sensor
            sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "grip_force")
            contact_made = False
            if sensor_id >= 0:
                sensor_adr = self.model.sensor_adr[sensor_id]
                force_val = np.linalg.norm(self.data.sensordata[sensor_adr : sensor_adr + 3])
                if force_val > 0.15:
                    contact_made = True
            
            if not contact_made and err_place > 0.03:
                # Didn't reach target and no contact made — do NOT release, enter recovery
                print(f"[SAFETY] DESCEND_PLACE converged check failed: err={err_place:.4f} > 0.03 and no contact")
                return self._enter_recovery()
            
            # Placed. Release gripper.
            self.state = self.STATE_OPEN_GRIPPER
            self.state_time = 0.0
            self.data.ctrl[7] = 255 # Open gripper
            return "Releasing cube"
            
        elif self.state == self.STATE_OPEN_GRIPPER:
            # Wait for gripper to open (0.5s)
            if self.state_time >= 0.5:
                # Lift gripper away
                self.state = self.STATE_LIFT_PLACE
                self.state_time = 0.0
                curr_pos = self.data.site_xpos[self.pinch_site_id].copy()
                
                platform_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "platform")
                normal = self.data.xmat[platform_id].reshape(3, 3)[:, 2]
                
                # Lift straight up along the normal (by 0.08m) to clear the cube safely before moving horizontally
                lift_away_pos = curr_pos + normal * 0.08
                self.start_trajectory(lift_away_pos, 0.8)
                # Register success
                self.cubes_stacked += 1
                return "Lifting gripper away"
            return "Opening gripper"
            
        elif self.state == self.STATE_LIFT_PLACE:
            # Prepare next cube or end
            self.cube_index += 1
            self.retry_count = 0
            if self.cube_index < self.max_cubes:
                self.state = self.STATE_MOVE_HOVER_PICK
                self.state_time = 0.0
                self.plan_next_pick()
                return f"Staging cube {self.cube_index+1}"
            else:
                self.state = self.STATE_RETRACT
                self.state_time = 0.0
                # Solve IK back to home position
                self.start_joint_trajectory(self.home_qpos, 1.5)
                return "Stacking completed! Retracting home."
                
        elif self.state == self.STATE_RETRACT:
            # Finished stacking, return to idle
            self.state = self.STATE_DONE
            self.state_time = 0.0
            return "Done"
            
        elif self.state == self.STATE_RECOVERY:
            # Recovery state: wait until trajectory to safe waypoint completes
            pos_curr = self.data.site_xpos[self.pinch_site_id]
            safe_target = np.array([0.4, 0.0, 0.55])
            err_safe = np.linalg.norm(safe_target - pos_curr)
            
            if not self.in_trajectory and (err_safe < 0.05 or self.state_time > 3.0):
                # Reached safe waypoint — decide: retry or skip
                self._recovery_retry += 1
                if self._recovery_retry <= 2:
                    # Retry: go back to pick this cube again
                    print(f"[RECOVERY] Retry {self._recovery_retry}/2 for cube {self.cube_index+1}")
                    self.state = self.STATE_MOVE_HOVER_PICK
                    self.state_time = 0.0
                    self.osc_controller.reset_stuck()
                    self._critical_start_time = None
                    self.plan_next_pick()
                    return f"Recovery retry {self._recovery_retry}"
                else:
                    # Skip this cube
                    print(f"[RECOVERY] Cube {self.cube_index+1} failed {self._recovery_retry}x, skipping")
                    self.cube_index += 1
                    self._recovery_retry = 0
                    self.retry_count = 0
                    if self.cube_index < self.max_cubes:
                        self.state = self.STATE_MOVE_HOVER_PICK
                        self.state_time = 0.0
                        self.osc_controller.reset_stuck()
                        self._critical_start_time = None
                        self.plan_next_pick()
                        return f"Skipped cube, staging cube {self.cube_index+1}"
                    else:
                        self.state = self.STATE_RETRACT
                        self.state_time = 0.0
                        self.start_joint_trajectory(self.home_qpos, 1.5)
                        return "All cubes attempted. Retracting."
            return "Recovering..."
            
        elif self.state == self.STATE_DONE:
            return "Done"
            
        return "Idle"
    
    # ═══════════════════════════════════════════════════════
    # RECOVERY (Layer 3: Safety)
    # ═══════════════════════════════════════════════════════
    
    def _enter_recovery(self):
        """
        Emergency recovery: retract to a known-safe waypoint in the center
        of the workspace, then retry or skip the current cube.
        """
        self.state = self.STATE_RECOVERY
        self.state_time = 0.0
        self.osc_controller.reset_stuck()
        self._critical_start_time = None
        
        # Target: center of workspace, safe height (guaranteed non-singular)
        safe_target = np.array([0.4, 0.0, 0.55])
        # Reset target orientation to home vertical
        self.target_rotation_matrix = self.home_pinch_xmat.copy()
        self.start_trajectory(safe_target, 1.5)
        
        # Open gripper to release any held cube
        self.data.ctrl[7] = 255
        
        return "Entering recovery"
