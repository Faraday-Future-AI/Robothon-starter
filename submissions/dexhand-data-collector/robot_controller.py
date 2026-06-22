"""Robot Controller for FFAI Robothon Summer 2026"""

import numpy as np
from typing import Dict, Tuple, Optional, List

class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, 
                 min_output: float = -np.inf, max_output: float = np.inf):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
        self.integral = 0.0
        self.last_error = 0.0
        
    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0
        
    def compute(self, error: float, dt: float) -> float:
        self.integral += error * dt
        derivative = (error - self.last_error) / dt if dt > 0 else 0.0
        self.last_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(output, self.min_output, self.max_output)

class SlipDetector:
    """Detect slip using tactile and force sensors."""
    def __init__(self, slip_threshold: float = 0.1, window_size: int = 10):
        self.slip_threshold = slip_threshold
        self.window_size = window_size
        self.force_history = []
        self.touch_history = []
        self.slip_detected = False
        self.slip_magnitude = 0.0
        
    def update(self, forces: np.ndarray, touch: np.ndarray):
        """Update slip detector with new sensor data."""
        self.force_history.append(np.mean(np.abs(forces)))
        self.touch_history.append(np.mean(touch))
        
        if len(self.force_history) > self.window_size:
            self.force_history.pop(0)
            self.touch_history.pop(0)
        
        if len(self.force_history) >= self.window_size:
            force_std = np.std(self.force_history)
            touch_diff = np.diff(self.touch_history)
            
            if force_std > self.slip_threshold or np.any(np.abs(touch_diff) > 0.05):
                self.slip_detected = True
                self.slip_magnitude = force_std
            else:
                self.slip_detected = False
                self.slip_magnitude = 0.0
        
        return self.slip_detected, self.slip_magnitude

class SlipRecoveryController:
    """Fast slip recovery mechanism (4ms response time)."""
    def __init__(self, recovery_strength: float = 0.5, recovery_duration: float = 0.004):
        self.recovery_strength = recovery_strength
        self.recovery_duration = recovery_duration
        self.recovering = False
        self.recovery_timer = 0.0
        self.original_grip = 0.0
        
    def trigger_recovery(self, current_grip: float):
        """Trigger slip recovery."""
        self.recovering = True
        self.recovery_timer = 0.0
        self.original_grip = current_grip
        
    def update(self, dt: float) -> float:
        """Update recovery and return grip adjustment."""
        if not self.recovering:
            return 0.0
        
        self.recovery_timer += dt
        
        if self.recovery_timer >= self.recovery_duration:
            self.recovering = False
            return 0.0
        
        progress = self.recovery_timer / self.recovery_duration
        adjustment = self.recovery_strength * (1 - np.cos(progress * np.pi)) / 2
        
        return adjustment

class RobotController:
    """Main robot controller class for MuJoCo simulation."""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.nu = model.nu
        self.nq = model.nq
        self.actuator_names = [model.actuator(i).name for i in range(model.nu)]
        
        # Initialize controllers
        self.slip_detector = SlipDetector()
        self.slip_recovery = SlipRecoveryController()
        
        # Control parameters
        self.grip_value = 0.0
        self.grasp_state = 'idle'
        
    def set_actuator_targets(self, targets: np.ndarray):
        """Set actuator control targets."""
        if len(targets) == self.nu:
            self.data.ctrl[:] = targets
            
    def get_actuator_targets(self) -> np.ndarray:
        """Get current actuator targets."""
        return np.copy(self.data.ctrl)
    
    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions."""
        return np.copy(self.data.qpos)
    
    def get_joint_velocities(self) -> np.ndarray:
        """Get current joint velocities."""
        return np.copy(self.data.qvel)
    
    def open_hand(self):
        """Open all fingers."""
        self.data.ctrl[:] = 0.0
        self.grip_value = 0.0
        
    def close_hand(self, grip_strength: float = 1.0):
        """Close hand with specified grip strength."""
        targets = np.zeros(self.nu)
        
        # Default finger positions for a 24-DOF hand
        if self.nu >= 19:
            # Thumb
            targets[0:3] = [0.0, 1.0, 1.2]
            # Index
            targets[3:7] = [0.0, 1.2, 1.0, 0.8]
            # Middle
            targets[7:11] = [0.0, 1.2, 1.0, 0.8]
            # Ring
            targets[11:15] = [0.0, 1.0, 0.9, 0.7]
            # Pinky
            targets[15:19] = [-0.2, 0.9, 0.8, 0.6]
        
        self.data.ctrl[:] = targets * grip_strength
        self.grip_value = grip_strength
    
    def set_grip(self, grip_value: float):
        """Set grip value between 0 and 1."""
        self.close_hand(grip_strength=np.clip(grip_value, 0, 1))
    
    def update(self, sensor_data: Optional[np.ndarray] = None, dt: float = 0.001):
        """Main update function for closed-loop control."""
        if sensor_data is None:
            sensor_data = np.zeros(5)
            
        touch_sensors = sensor_data[-5:] if len(sensor_data) >= 5 else np.zeros(5)
        current_forces = self.data.actuator_force if hasattr(self.data, 'actuator_force') else np.zeros(self.nu)
        
        # Update slip detection
        slip_detected, slip_magnitude = self.slip_detector.update(current_forces, touch_sensors)
        
        # Handle slip recovery
        if slip_detected:
            self.slip_recovery.trigger_recovery(self.grip_value)
        
        recovery_adjustment = self.slip_recovery.update(dt)
        
        # Apply recovery adjustment
        if recovery_adjustment > 0:
            new_grip = min(1.0, self.grip_value + recovery_adjustment)
            self.set_grip(new_grip)
        
        return {
            'slip_detected': slip_detected,
            'slip_magnitude': slip_magnitude,
            'grip_value': self.grip_value,
            'recovery_adjustment': recovery_adjustment
        }
    
    def run_trajectory(self, trajectory: List[np.ndarray], dt: float):
        """Run a predefined joint trajectory."""
        for target_pos in trajectory:
            self.data.ctrl[:len(target_pos)] = target_pos
            yield self.data.ctrl.copy()

class AutoGraspController(RobotController):
    """Automatic grasping controller."""
    
    def __init__(self, model, data):
        super().__init__(model, data)
        self.phase = 0
        self.max_phases = 200
        
    def update(self, *args, **kwargs):
        """Update grasping phase."""
        self.phase = (self.phase + 1) % self.max_phases
        
        if self.phase < 50:
            self.open_hand()
        elif self.phase < 150:
            progress = (self.phase - 50) / 100
            self.set_grip(progress)
        else:
            self.close_hand()
            
        return {
            'phase': self.phase,
            'progress': self.phase / self.max_phases,
            'grip_value': self.grip_value
        }