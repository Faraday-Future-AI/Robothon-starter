import numpy as np
import mujoco

class AdaptiveGripController:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        
        # Get sensor addresses for the 8 touch sensors
        self.sensor_names = [
            "touch_l1", "touch_l2", "touch_l3", "touch_l4",
            "touch_r1", "touch_r2", "touch_r3", "touch_r4"
        ]
        self.sensor_adrs = []
        for name in self.sensor_names:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid >= 0:
                self.sensor_adrs.append(model.sensor_adr[sid])
            else:
                self.sensor_adrs.append(-1)
                
        self.grip_target = 255.0  # Open initially
        self.initial_grasp_tactile_sum = 0.0
        self.grip_settled = False
        self.settled_time = 0.0

    def get_tactile_readings(self):
        """
        Reads and returns individual taxel values, active pad count, and total force.
        """
        tactile_forces = []
        active_pads = 0
        for adr in self.sensor_adrs:
            if adr >= 0:
                f = self.data.sensordata[adr]
                tactile_forces.append(f)
                if f > 0.02:  # Threshold for active contact
                    active_pads += 1
            else:
                tactile_forces.append(0.0)
        return np.array(tactile_forces), active_pads, sum(tactile_forces)

    def update(self, state, state_time, dt):
        """
        Closed-loop gripper force regulation and slip detection.
        Returns a status string and whether the grasp has settled/succeeded.
        """
        tactile_forces, active_pads, total_force = self.get_tactile_readings()
        
        # Gripper closing state (adaptive closed-loop force regulation)
        if state == 3:  # STATE_CLOSE_GRIPPER
            self.grip_settled = False
            # Squeeze progressively
            # The control range 0-255 corresponds to closed-open
            # Decreasing self.grip_target closes the fingers
            if active_pads < 6 or total_force < 1.0:
                # Squeeze tighter
                self.grip_target = max(0.0, self.grip_target - 280.0 * dt)
            elif total_force > 1.5:
                # Squeeze slightly less (back off to avoid crushing / joint lock)
                self.grip_target = min(255.0, self.grip_target + 80.0 * dt)
            else:
                # Force is in target range [1.0, 1.5] N and >=6 pads active. Settle.
                self.settled_time += dt
                if self.settled_time >= 0.2:  # Must remain stable for 0.2s
                    self.grip_settled = True
                    
            self.data.ctrl[7] = self.grip_target
            
            # Grasp succeeds if settled or if we timeout (to prevent getting stuck)
            if self.grip_settled or state_time >= 0.8:
                self.initial_grasp_tactile_sum = total_force
                self.settled_time = 0.0
                return f"Grasp stabilized ({active_pads} pads, {total_force:.2f}N)", True
                
            return f"Closing: force={total_force:.2f}N active={active_pads}", False
            
        # Gripper open states (reset target)
        elif state in [0, 7, 8, 9, 10]:  # STATE_IDLE, STATE_OPEN_GRIPPER, STATE_LIFT_PLACE, STATE_RETRACT, STATE_DONE
            self.grip_target = 255.0
            self.data.ctrl[7] = 255.0
            self.initial_grasp_tactile_sum = 0.0
            self.grip_settled = False
            return "Gripper open", False
            
        # Gripper carrying states (slip monitoring)
        elif state in [4, 5, 6]:  # STATE_LIFT_PICK, STATE_MOVE_HOVER_PLACE, STATE_DESCEND_PLACE
            # Slip detection: 40% sudden drop in total contact force compared to initial grasp
            if self.initial_grasp_tactile_sum > 0.2:
                if total_force < 0.6 * self.initial_grasp_tactile_sum:
                    # Squeeze tighter!
                    self.grip_target = max(0.0, self.grip_target - 60.0)
                    self.data.ctrl[7] = self.grip_target
                    self.initial_grasp_tactile_sum = total_force  # Update baseline
                    return f"Slip detected! Squeezing (force={total_force:.2f}N)", False
            return f"Holding: force={total_force:.2f}N active={active_pads}", False
            
        return "Idle", False
