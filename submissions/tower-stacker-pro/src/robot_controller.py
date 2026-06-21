import math
import numpy as np
import mujoco

class RobotController:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        
        # Get IDs for arm joints and actuators
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        self.actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 9)]
        
        # Site ID for end-effector pinch point
        self.pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        
        # Get body IDs of cubes
        self.cube_body_ids = []
        for i in range(1, 9):
            cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube{i}")
            if cube_id >= 0:
                self.cube_body_ids.append(cube_id)
                
        # Home joints configuration
        self.home_qpos = np.array(self.config['robot']['home_qpos'])
        
        # Trajectory execution state
        self.q_start = np.zeros(7)
        self.q_target = np.zeros(7)
        self.traj_duration = 1.0
        self.traj_time = 0.0
        self.in_trajectory = False
        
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

    def solve_ik(self, target_pos):
        # Damped Least-Squares numerical IK solver to target_pos with home orientation
        q = np.zeros(7)
        for i, jid in enumerate(self.joint_ids):
            q[i] = self.data.qpos[self.model.jnt_qposadr[jid]]
            
        # Temporary model state for IK solving
        temp_data = mujoco.MjData(self.model)
        temp_data.qpos[:] = self.data.qpos[:]
        
        step_size = self.config['control']['ik_step_size']
        max_iters = self.config['control']['ik_max_iters']
        tol = self.config['control']['ik_tol']
        damping = self.config['control']['damping']
        
        target_mat = self.target_rotation_matrix
        
        # Debug prints
        init_pos = temp_data.site_xpos[self.pinch_site_id].copy()
        init_err = np.linalg.norm(target_pos - init_pos)
        
        success = False
        for iter_idx in range(max_iters):
            mujoco.mj_forward(self.model, temp_data)
            
            curr_pos = temp_data.site_xpos[self.pinch_site_id]
            err_pos = target_pos - curr_pos
            
            curr_mat = temp_data.site_xmat[self.pinch_site_id].reshape(3, 3)
            # Orientation error vector (axis-angle representation)
            err_rot = 0.5 * (
                np.cross(curr_mat[:, 0], target_mat[:, 0]) +
                np.cross(curr_mat[:, 1], target_mat[:, 1]) +
                np.cross(curr_mat[:, 2], target_mat[:, 2])
            )
            
            err = np.concatenate([err_pos, err_rot])
            if np.linalg.norm(err) < tol:
                success = True
                break
                
            # Get Jacobians
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, temp_data, jacp, jacr, self.pinch_site_id)
            J = np.vstack([jacp, jacr])
            
            # Extract first 7 columns for the arm joints
            J_arm = J[:, :7]
            
            # Solve DLS
            dq = np.linalg.solve(J_arm.T @ J_arm + damping**2 * np.eye(7), J_arm.T @ err)
            dq = np.clip(dq, -0.4, 0.4)
            
            # Update temp data qpos
            for i, jid in enumerate(self.joint_ids):
                qaddr = self.model.jnt_qposadr[jid]
                temp_data.qpos[qaddr] += dq[i] * step_size
                if self.model.jnt_limited[jid]:
                    low, high = self.model.jnt_range[jid]
                    temp_data.qpos[qaddr] = np.clip(temp_data.qpos[qaddr], low, high)
                    
        q_solved = np.zeros(7)
        for i, jid in enumerate(self.joint_ids):
            q_solved[i] = temp_data.qpos[self.model.jnt_qposadr[jid]]
        print(f"DEBUG solve_ik: target={target_pos.round(4)} success={success} err_norm={np.linalg.norm(err):.4f} iters={iter_idx+1}")
        return q_solved, success

    def start_trajectory(self, target_pos, duration):
        q_end, success = self.solve_ik(target_pos)
        self.q_start = np.array([self.data.qpos[self.model.jnt_qposadr[jid]] for jid in self.joint_ids])
        self.q_target = q_end
        self.traj_duration = duration
        self.traj_time = 0.0
        self.in_trajectory = True
        return success

    def start_joint_trajectory(self, target_qpos, duration):
        self.q_start = np.array([self.data.qpos[self.model.jnt_qposadr[jid]] for jid in self.joint_ids])
        self.q_target = np.array(target_qpos)
        self.traj_duration = duration
        self.traj_time = 0.0
        self.in_trajectory = True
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
        
        q_curr = self.q_start + s_smooth * (self.q_target - self.q_start)
        
        # Apply positions to actuators
        self.data.ctrl[0:7] = q_curr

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
        
        # Update joint trajectory interpolation
        if self.in_trajectory:
            self.update_trajectory(dt)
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
            self.data.ctrl[7] = 0 # Close gripper
            return "Grasping cube"
            
        elif self.state == self.STATE_CLOSE_GRIPPER:
            # Wait for gripper to close (0.6s)
            if self.state_time >= 0.6:
                # Lift cube
                self.state = self.STATE_LIFT_PICK
                self.state_time = 0.0
                cube_pos = self.data.xpos[self.current_cube_body_id].copy()
                lift_pos = cube_pos + np.array([0.0, 0.0, 0.16])
                self.start_trajectory(lift_pos, 1.2)
                return "Lifting cube"
            return "Securing grasp"
            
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
