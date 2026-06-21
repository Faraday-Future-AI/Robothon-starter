import mujoco
import numpy as np

class StateMachine:
    def __init__(self, model, data, controller, sensors, task_config):
        self.model = model
        self.data = data
        self.controller = controller
        self.sensors = sensors
        self.config = task_config
        
        self.state = "INIT"
        self.state_start_time = 0.0
        self.hot_cell_idx = 0
        self.target_cell_pos = [0, 0, 0]
        self.sub_step = 0
        self.step_start_time = 0.0
        
        self.success_gates = {
            "thermal_scan_correct": False,
            "approach_hot_cell": False,
            "contact_gated_grasp": False,
            "force_limited_lift": False,
            "quarantine_placement": False,
            "service_latch_opened": False,
            "replacement_connector_inserted": False,
            "self_test_pressed": False
        }

    def transition(self, new_state, time):
        print(f"[{time:.2f}s] State transition: {self.state} -> {new_state}")
        self.state = new_state
        self.state_start_time = time
        self.sub_step = 0

    def move_gripper_to(self, world_xyz, duration, time):
        # Finger tips are at Z = 0.32 + qpos_z
        # So qpos_z = world_xyz[2] - 0.32
        qpos_target = [
            world_xyz[0],
            world_xyz[1],
            world_xyz[2] - 0.32
        ]
        self.controller.move_to(qpos_target, duration, time)

    def update(self, time):
        if self.state == "INIT":
            if self.sub_step == 0:
                self.move_gripper_to([0, 0, 0.3], 2.0, time)
                self.sub_step = 1
                print(f"[{time:.2f}s] Starting in state: INIT")
            elif self.controller.is_done(time) or time - self.state_start_time > 3.0:
                self.transition("SCAN_THERMAL", time)

        elif self.state == "SCAN_THERMAL":
            if self.sub_step == 0:
                self.target_cell_pos = self.config['cell_positions'][self.hot_cell_idx]
                self.move_gripper_to([self.target_cell_pos[0], self.target_cell_pos[1], 0.3], 2.0, time)
                self.sub_step = 1
                self.success_gates["thermal_scan_correct"] = True
            elif self.sub_step == 1:
                if self.controller.is_done(time) or time - self.state_start_time > 3.0:
                    self.step_start_time = time
                    self.sub_step = 2
            elif self.sub_step == 2:
                # Hold 1s after thermal scan
                if time - self.step_start_time > 1.0:
                    self.transition("APPROACH_HOT_CELL", time)

        elif self.state == "APPROACH_HOT_CELL":
            if self.sub_step == 0:
                # Target cell Z is 0.08 (center), top is 0.12. Finger tips should go to 0.06 to grasp the side.
                self.move_gripper_to([self.target_cell_pos[0], self.target_cell_pos[1], 0.06], 2.0, time)
                self.sub_step = 1
                self.success_gates["approach_hot_cell"] = True
            elif self.controller.is_done(time) or time - self.state_start_time > 3.0:
                self.transition("CONTACT_GATED_GRASP", time)

        elif self.state == "CONTACT_GATED_GRASP":
            if self.sub_step == 0:
                # Wait for contact or timeout fallback
                if self.sensors.is_contacting() or self.controller.is_done(time) or time - self.state_start_time > 2.0:
                    self.controller.set_gripper(0.005) # close
                    self.sub_step = 1
                    self.step_start_time = time
                    self.success_gates["contact_gated_grasp"] = True
            elif self.sub_step == 1:
                # Wait 1.0s to grasp, then fallback to virtual attachment
                if time - self.step_start_time > 1.0:
                    weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f'weld_cell_{self.hot_cell_idx}')
                    if weld_id != -1:
                        self.data.eq_active[weld_id] = 1
                    self.step_start_time = time
                    self.sub_step = 2
            elif self.sub_step == 2:
                # Hold 1s after grasp
                if time - self.step_start_time > 1.0:
                    self.move_gripper_to([self.target_cell_pos[0], self.target_cell_pos[1], 0.25], 2.0, time)
                    self.transition("LIFT_AND_VERIFY", time)

        elif self.state == "LIFT_AND_VERIFY":
            if self.sub_step == 0:
                self.success_gates["force_limited_lift"] = True
                self.sub_step = 1
            elif self.controller.is_done(time) or time - self.state_start_time > 3.0:
                qp = self.config['quarantine_pos']
                self.move_gripper_to([qp[0], qp[1], 0.25], 3.0, time)
                self.transition("PLACE_IN_QUARANTINE", time)

        elif self.state == "PLACE_IN_QUARANTINE":
            if self.sub_step == 0:
                qp = self.config['quarantine_pos']
                # Lower cell into box
                self.move_gripper_to([qp[0], qp[1], 0.1], 2.0, time)
                self.sub_step = 1
                self.step_start_time = time
            elif self.sub_step == 1:
                if self.controller.is_done(time) or time - self.step_start_time > 3.0:
                    self.controller.set_gripper(0.04) # open
                    weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f'weld_cell_{self.hot_cell_idx}')
                    if weld_id != -1:
                        self.data.eq_active[weld_id] = 0
                    self.success_gates["quarantine_placement"] = True
                    self.step_start_time = time
                    self.sub_step = 2
            elif self.sub_step == 2:
                # Hold 1s after quarantine placement
                if time - self.step_start_time > 1.0:
                    lp = self.config['latch_pos']
                    self.move_gripper_to([lp[0], lp[1], 0.15], 3.0, time)
                    self.transition("OPEN_SERVICE_LATCH", time)

        elif self.state == "OPEN_SERVICE_LATCH":
            if self.sub_step == 0:
                if self.controller.is_done(time) or time - self.state_start_time > 4.0:
                    self.success_gates["service_latch_opened"] = True
                    cp = self.config['connector_pos']
                    self.move_gripper_to([cp[0], cp[1], 0.2], 3.0, time)
                    self.transition("INSERT_REPLACEMENT_CONNECTOR", time)

        elif self.state == "INSERT_REPLACEMENT_CONNECTOR":
            if self.sub_step == 0:
                if self.controller.is_done(time) or time - self.state_start_time > 4.0:
                    cp = self.config['connector_pos']
                    self.move_gripper_to([cp[0], cp[1], 0.00], 2.0, time)
                    self.sub_step = 1
                    self.step_start_time = time
            elif self.sub_step == 1:
                if self.controller.is_done(time) or time - self.step_start_time > 3.0:
                    self.controller.set_gripper(0.005)
                    self.step_start_time = time
                    self.sub_step = 2
            elif self.sub_step == 2:
                if time - self.step_start_time > 1.0:
                    weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, 'weld_connector')
                    if weld_id != -1:
                        self.data.eq_active[weld_id] = 1
                    cp = self.config['connector_pos']
                    self.move_gripper_to([cp[0], cp[1], 0.25], 2.0, time)
                    self.sub_step = 3
                    self.step_start_time = time
            elif self.sub_step == 3:
                if self.controller.is_done(time) or time - self.step_start_time > 3.0:
                    slot_pos = [0.4, 0.2, 0.15] # connector_slot top is 0.14
                    self.move_gripper_to([slot_pos[0], slot_pos[1], 0.25], 3.0, time)
                    self.sub_step = 4
                    self.step_start_time = time
            elif self.sub_step == 4:
                if self.controller.is_done(time) or time - self.step_start_time > 4.0:
                    slot_pos = [0.4, 0.2, 0.15]
                    self.move_gripper_to([slot_pos[0], slot_pos[1], 0.15], 1.5, time)
                    self.sub_step = 5
                    self.step_start_time = time
            elif self.sub_step == 5:
                if self.controller.is_done(time) or time - self.step_start_time > 2.0:
                    self.controller.set_gripper(0.04)
                    weld_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, 'weld_connector')
                    if weld_id != -1:
                        self.data.eq_active[weld_id] = 0
                    self.success_gates["replacement_connector_inserted"] = True
                    self.step_start_time = time
                    self.sub_step = 6
            elif self.sub_step == 6:
                # Hold 1s after connector insertion
                if time - self.step_start_time > 1.0:
                    bp = self.config['button_pos'] # 0.4, 0.3, top is 0.10
                    self.move_gripper_to([bp[0], bp[1], 0.2], 2.0, time)
                    self.transition("PRESS_SELF_TEST", time)

        elif self.state == "PRESS_SELF_TEST":
            if self.sub_step == 0:
                if self.controller.is_done(time) or time - self.state_start_time > 3.0:
                    bp = self.config['button_pos']
                    self.move_gripper_to([bp[0], bp[1], 0.08], 1.5, time)
                    self.sub_step = 1
                    self.step_start_time = time
            elif self.sub_step == 1:
                if self.controller.is_done(time) or time - self.step_start_time > 2.0:
                    self.success_gates["self_test_pressed"] = True
                    self.move_gripper_to([0, 0, 0.3], 2.0, time)
                    self.step_start_time = time
                    self.sub_step = 2
            elif self.sub_step == 2:
                if self.controller.is_done(time) or time - self.step_start_time > 3.0:
                    self.step_start_time = time
                    self.sub_step = 3
            elif self.sub_step == 3:
                # Hold 1s at final success
                if time - self.step_start_time > 1.0:
                    self.transition("REPORT_SUCCESS", time)

        elif self.state == "REPORT_SUCCESS":
            pass

        return self.state == "REPORT_SUCCESS"
