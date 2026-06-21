import math
import numpy as np
import mujoco
from src.hybrid_controller import HybridOSCController
from src.adaptive_grip import AdaptiveGripController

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
        
        self.state = self.STATE_IDLE
        self.state_time = 0.0
        
        # Stacking task tracking
        self.cube_index = 0
        self.cubes_stacked = 0
        self.max_cubes = 3
        self.retry_count = 0
        self.max_retries = 2
        self.current_cube_body_id = -1
        
        # Store home site orientation to use as target orientation
        self.target_rotation_matrix = None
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
        
        # Reset control states
        self.in_trajectory = False
        self.state = self.STATE_IDLE
        self.state_time = 0.0
        self.cube_index = 0
        self.cubes_stacked = 0
        self.retry_count = 0
        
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
        elif self.control_mode == "JointPD":
            self.q_cmd = self.q_start + s_smooth * (self.q_target - self.q_start)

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

    def plan_next_pick(self):
        self.current_cube_body_id = self.cube_body_ids[self.cube_index]
        cube_pos = self.data.xpos[self.current_cube_body_id].copy()
        
        # Target is hover above cube
        hover_pos = cube_pos + np.array([0.0, 0.0, 0.12])
        self.start_trajectory(hover_pos, 1.5)
        # Open gripper
        self.data.ctrl[7] = 255 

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
            force_ctrl = (self.state == self.STATE_DESCEND_PLACE)
            cube_mass = 0.05
            if self.current_cube_body_id >= 0:
                cube_mass = self.model.body_mass[self.current_cube_body_id]
            tau = self.osc_controller.compute_torques(
                self.pos_cmd, self.target_rotation_matrix, 
                force_control=force_ctrl, cube_mass=cube_mass
            )
        else:
            tau = self.compute_joint_pd_torques(self.q_cmd)
            
        self.data.qfrc_applied[:7] = tau
        
        # Update adaptive gripper control and get status
        grip_status, grip_done = self.adaptive_grip.update(self.state, self.state_time, dt)
        
        if not hasattr(self, 'step_count'):
            self.step_count = 0
        self.step_count += 1
        if self.step_count % 100 == 0:
            pos_curr = self.data.site_xpos[self.pinch_site_id]
            print(f"[DEBUG step] state={self.state} mode={self.control_mode} cmd={self.pos_cmd.round(3)} curr={pos_curr.round(3)} err={np.linalg.norm(self.pos_cmd - pos_curr):.4f}")
            print(f"             qfrc_applied: {self.data.qfrc_applied[:7].round(1)}")
            print(f"             actuator_force: {self.data.actuator_force[:8].round(1)}")
            print(f"             gripper: {grip_status}")
            
        # If still in trajectory, do not trigger state machine transitions yet
        if self.in_trajectory:
            if "Slip" in grip_status:
                return f"Moving ({grip_status})"
            return "Moving"
            
        # State Machine logic when trajectory finishes
        if self.state == self.STATE_MOVE_HOVER_PICK:
            # Gripper is hovering above the cube. Now descend.
            self.state = self.STATE_DESCEND_PICK
            self.state_time = 0.0
            cube_pos = self.data.xpos[self.current_cube_body_id].copy()
            # Descend to center of the cube
            grasp_pos = cube_pos + np.array([0.0, 0.0, 0.005]) # offset slightly above center
            self.start_trajectory(grasp_pos, 1.0)
            return "Descending to cube"
            
        elif self.state == self.STATE_DESCEND_PICK:
            # Gripper is at cube. Close it.
            self.state = self.STATE_CLOSE_GRIPPER
            self.state_time = 0.0
            return "Grasping cube"
            
        elif self.state == self.STATE_CLOSE_GRIPPER:
            # Wait for gripper to stabilize contact
            if grip_done:
                # Lift cube
                self.state = self.STATE_LIFT_PICK
                self.state_time = 0.0
                cube_pos = self.data.xpos[self.current_cube_body_id].copy()
                lift_pos = cube_pos + np.array([0.0, 0.0, 0.16])
                self.start_trajectory(lift_pos, 1.2)
                return "Lifting cube"
            return grip_status
            
        elif self.state == self.STATE_LIFT_PICK:
            # Grasp check: verify if the cube was successfully lifted
            cube_pos = self.data.xpos[self.current_cube_body_id]
            pinch_pos = self.data.site_xpos[self.pinch_site_id]
            distance = np.linalg.norm(cube_pos - pinch_pos)
            print(f"DEBUG GRASP check: cube {self.cube_index+1} pos={cube_pos.round(4)}, pinch={pinch_pos.round(4)}, dist={distance:.4f}")
            
            if distance > 0.08: # Cube is not in gripper (it fell or missed)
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
            
            platform_pos = np.array(self.config['robot']['platform_pos'])
            # Compute hover height based on current tower size
            # Platform base top is around z=0.51, each cube height is 0.05
            stack_height_m = self.cubes_stacked * 0.05
            place_hover_pos = platform_pos + np.array([0.0, 0.0, 0.01 + stack_height_m + 0.12])
            
            self.start_trajectory(place_hover_pos, 1.8)
            return "Moving to stack"
            
        elif self.state == self.STATE_MOVE_HOVER_PLACE:
            # Hovering above stack. Descend to place.
            self.state = self.STATE_DESCEND_PLACE
            self.state_time = 0.0
            
            platform_pos = np.array(self.config['robot']['platform_pos'])
            stack_height_m = self.cubes_stacked * 0.05
            # Target place height: platform surface + stack + half cube size
            place_pos = platform_pos + np.array([0.0, 0.0, 0.01 + stack_height_m + 0.026])
            
            self.start_trajectory(place_pos, 1.0)
            return "Placing cube"
            
        elif self.state == self.STATE_DESCEND_PLACE:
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
                lift_away_pos = curr_pos + np.array([0.0, 0.0, 0.10])
                self.start_trajectory(lift_away_pos, 1.0)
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
            
        elif self.state == self.STATE_DONE:
            return "Done"
            
        return "Idle"
