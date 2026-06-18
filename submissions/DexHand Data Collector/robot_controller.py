import numpy as np
from mujoco import MjModel, MjData

class DexterousHandController:
    def __init__(self, model: MjModel, data: MjData):
        self.model = model
        self.data = data
        self.n_joints = model.nv
        self.target_positions = np.zeros(self.n_joints)
        self.target_velocities = np.zeros(self.n_joints)
        
        # PID gains
        self.Kp = np.ones(self.n_joints) * 100
        self.Kd = np.ones(self.n_joints) * 10
        self.Ki = np.ones(self.n_joints) * 1
        
        self.integral_errors = np.zeros(self.n_joints)
        
    def set_target_positions(self, positions: np.ndarray):
        """Set target joint positions"""
        self.target_positions = np.clip(positions, -1.5, 1.5)
    
    def set_target_velocities(self, velocities: np.ndarray):
        """Set target joint velocities"""
        self.target_velocities = velocities
    
    def compute_pid_control(self) -> np.ndarray:
        """Compute PID control torques"""
        # Get current joint positions and velocities
        qpos = self.data.qpos[:self.n_joints]
        qvel = self.data.qvel[:self.n_joints]
        
        # Compute errors
        position_error = self.target_positions - qpos
        velocity_error = self.target_velocities - qvel
        
        # Integral term
        self.integral_errors += position_error * 0.001
        self.integral_errors = np.clip(self.integral_errors, -1, 1)
        
        # Compute control torques
        torques = (self.Kp * position_error +
                   self.Kd * velocity_error +
                   self.Ki * self.integral_errors)
        
        # Clip torques to safe limits
        return np.clip(torques, -5, 5)
    
    def compute_impedance_control(self, target_positions: np.ndarray, stiffness: float = 200, damping: float = 20) -> np.ndarray:
        """Compute impedance control torques"""
        qpos = self.data.qpos[:self.n_joints]
        qvel = self.data.qvel[:self.n_joints]
        
        # Spring-damper model
        torques = stiffness * (target_positions - qpos) - damping * qvel
        
        return np.clip(torques, -5, 5)
    
    def grasp_object(self, object_name: str, force: float = 2.0):
        """Execute grasping motion"""
        # Simple grasping sequence
        self.set_target_positions(np.ones(self.n_joints) * 0.5)
        
    def release_object(self):
        """Release grasped object"""
        self.set_target_positions(np.zeros(self.n_joints))
    
    def update(self):
        """Update controller and apply forces"""
        torques = self.compute_pid_control()
        self.data.ctrl[:] = torques

class AdaptiveGraspingController(DexterousHandController):
    def __init__(self, model: MjModel, data: MjData):
        super().__init__(model, data)
        self.tactile_threshold = 0.5
        self.max_grasp_force = 5.0
    
    def adaptive_grasp(self, tactile_sensors: np.ndarray):
        """Adapt grasp force based on tactile feedback"""
        avg_tactile = np.mean(tactile_sensors)
        
        if avg_tactile < self.tactile_threshold:
            # Increase grasp force
            self.Kp = np.ones(self.n_joints) * 150
        else:
            # Maintain steady force
            self.Kp = np.ones(self.n_joints) * 80
        
        return avg_tactile

def create_controller(model: MjModel, data: MjData, controller_type: str = "pid") -> DexterousHandController:
    """Create controller based on type"""
    if controller_type == "adaptive":
        return AdaptiveGraspingController(model, data)
    else:
        return DexterousHandController(model, data)
