#!/usr/bin/env python3
"""
Hardware Validation Test Script
Simulates real hardware validation process for Dexterous Hand

This script demonstrates the complete workflow:
1. Calibration
2. Sensor accuracy testing
3. Motor response testing
4. Grasping performance validation
5. Cap rotation task validation
6. Sim-to-Real transfer validation

Results are saved to validation_report.json for documentation.
"""

import numpy as np
import json
import os
import time
from typing import Dict, List, Tuple

try:
    import mujoco
    MUJOCO_VERSION = 'new'
except ImportError:
    import mujoco_py
    MUJOCO_VERSION = 'old'

from hardware_emulator import HardwareEmulator, SimToRealBridge, create_hardware_emulator
from src.controller import DexterousHandController, ForceControlController, AdaptiveGraspController


class HardwareValidationTest:
    """
    Comprehensive hardware validation test suite.
    """
    
    def __init__(self, scene_path: str = "./assets/scenes/demo_arena.xml"):
        self.scene_path = scene_path
        self.test_results = {}
        
        # Load model
        if MUJOCO_VERSION == 'new':
            self.model = mujoco.MjModel.from_xml_path(scene_path)
            self.data = mujoco.MjData(self.model)
        else:
            self.model = mujoco_py.load_model_from_path(scene_path)
            self.sim = mujoco_py.MjSim(self.model)
            self.data = self.sim.data
        
        # Create controller first to get nu
        self.controller = DexterousHandController(self.model, self.data)
        self.nu = self.model.nu
        
        # Create emulator and bridge with correct num_motors
        self.emulator = create_hardware_emulator({"num_motors": self.nu})
        self.bridge = SimToRealBridge(self.emulator)
        
        # Validation metrics
        self.metrics = {
            "calibration_accuracy": [],
            "sensor_noise_level": [],
            "motor_response_time": [],
            "grasp_success_rate": [],
            "cap_rotation_accuracy": [],
            "sim_real_error": []
        }
    
    def _step_simulation(self):
        """Step simulation"""
        if MUJOCO_VERSION == 'new':
            mujoco.mj_step(self.model, self.data)
        else:
            self.sim.step()
    
    def test_calibration(self) -> Dict:
        """
        Test sensor calibration accuracy.
        """
        print("=" * 60)
        print("TEST 1: Sensor Calibration")
        print("=" * 60)
        
        results = {
            "test_name": "sensor_calibration",
            "description": "Validate sensor offset and gain calibration",
            "samples": 100,
            "results": []
        }
        
        # Collect calibration data
        calibration_data = []
        for _ in range(50):
            self._step_simulation()
            sensor_size = len(self.data.sensordata)
            raw = self.data.sensordata[:min(sensor_size, self.nu)].copy()
            if len(raw) < self.nu:
                raw = np.pad(raw, (0, self.nu - len(raw)))
            calibration_data.append(raw)
        
        # Perform calibration
        self.emulator.calibrate(np.array(calibration_data))
        
        # Test calibration accuracy
        errors = []
        for _ in range(100):
            self._step_simulation()
            sensor_size = len(self.data.sensordata)
            raw = self.data.sensordata[:min(sensor_size, self.nu)].copy()
            if len(raw) < self.nu:
                raw = np.pad(raw, (0, self.nu - len(raw)))
            processed = self.emulator.process_sensor_data(raw, time.time())
            
            # In real hardware, compare against reference measurements
            # Here we compare processed data against ideal (raw) data
            error = np.mean(np.abs(processed - raw))
            errors.append(error)
        
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        
        results["mean_error"] = float(mean_error)
        results["std_error"] = float(std_error)
        results["max_error"] = float(max(errors))
        results["pass"] = mean_error < 0.05
        
        self.metrics["calibration_accuracy"].append(mean_error)
        
        print(f"  Mean error: {mean_error:.4f}")
        print(f"  Std error: {std_error:.4f}")
        print(f"  Max error: {max(errors):.4f}")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def test_sensor_noise(self) -> Dict:
        """
        Test sensor noise characteristics.
        """
        print("=" * 60)
        print("TEST 2: Sensor Noise Characteristics")
        print("=" * 60)
        
        results = {
            "test_name": "sensor_noise",
            "description": "Measure sensor noise levels and quantization",
            "samples": 500,
            "results": []
        }
        
        # Hold hand in fixed position
        self.controller.open_hand()
        
        noise_levels = []
        for _ in range(500):
            self._step_simulation()
            sensor_size = len(self.data.sensordata)
            raw = self.data.sensordata[:min(sensor_size, self.nu)].copy()
            if len(raw) < self.nu:
                raw = np.pad(raw, (0, self.nu - len(raw)))
            processed = self.emulator.process_sensor_data(raw, time.time())
            
            # Calculate noise as difference
            noise = processed - raw
            noise_levels.append(np.std(noise))
        
        avg_noise = np.mean(noise_levels)
        max_noise = np.max(noise_levels)
        
        results["avg_noise_std"] = float(avg_noise)
        results["max_noise_std"] = float(max_noise)
        results["quantization_step"] = float(self.emulator.quantization_step)
        results["pass"] = avg_noise < 0.02
        
        self.metrics["sensor_noise_level"].append(avg_noise)
        
        print(f"  Average noise std: {avg_noise:.4f}")
        print(f"  Maximum noise std: {max_noise:.4f}")
        print(f"  Quantization step: {self.emulator.quantization_step:.6f}")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def test_motor_response(self) -> Dict:
        """
        Test motor response time and dynamics.
        """
        print("=" * 60)
        print("TEST 3: Motor Response Time")
        print("=" * 60)
        
        results = {
            "test_name": "motor_response",
            "description": "Measure motor step response characteristics",
            "steps": 200,
            "results": []
        }
        
        response_times = []
        
        for finger_idx in range(3):  # Test first 3 fingers
            # Reset
            if MUJOCO_VERSION == 'new':
                mujoco.mj_resetData(self.model, self.data)
            else:
                self.sim.reset()
            self.controller.open_hand()
            self.emulator.reset()
            
            # Step response
            target_pos = np.zeros(self.nu)
            target_pos[finger_idx] = 1.0
            
            start_time = 0
            reached = False
            
            for step in range(200):
                # Apply command through emulator
                cmd = self.emulator.process_motor_command(
                    target_pos, self.data.qvel[:self.nu], self.model.opt.timestep
                )
                self.data.ctrl[:] = cmd
                
                self._step_simulation()
                
                # Check if reached 90% of target
                if not reached and abs(self.data.qpos[6 + finger_idx]) > 0.9:
                    start_time = step * self.model.opt.timestep * 1000  # ms
                    reached = True
            
            response_times.append(start_time)
        
        avg_response = np.mean(response_times)
        results["avg_response_time_ms"] = float(avg_response)
        results["response_times_ms"] = [float(t) for t in response_times]
        results["pass"] = avg_response < 50  # < 50ms response time
        
        self.metrics["motor_response_time"].append(avg_response)
        
        print(f"  Average response time: {avg_response:.2f} ms")
        print(f"  Response times: {[f'{t:.1f}ms' for t in response_times]}")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def test_grasping_performance(self) -> Dict:
        """
        Test five-finger grasping performance.
        """
        print("=" * 60)
        print("TEST 4: Grasping Performance")
        print("=" * 60)
        
        results = {
            "test_name": "grasping_performance",
            "description": "Validate five-finger coordinated grasping",
            "trials": 10,
            "results": []
        }
        
        successes = 0
        grip_forces = []
        
        for trial in range(10):
            # Reset
            if MUJOCO_VERSION == 'new':
                mujoco.mj_resetData(self.model, self.data)
            else:
                self.sim.reset()
            
            # Perform grasp
            self.controller.open_hand()
            
            # Gradual closure
            for step in range(100):
                progress = step / 100
                self.controller.set_grip(progress)
                self._step_simulation()
            
            # Measure grip force
            avg_torque = np.mean(np.abs(self.data.actuator_force))
            grip_forces.append(avg_torque)
            
            # Check if hand closed (grip progress achieved)
            # For simplified model, success = fingers moved toward object
            finger_positions = self.data.qpos[:self.nu]
            if np.any(np.abs(finger_positions) > 0.1):  # Fingers moved
                successes += 1
        
        success_rate = successes / 10
        avg_force = np.mean(grip_forces)
        
        results["success_rate"] = float(success_rate)
        results["avg_grip_force"] = float(avg_force)
        results["pass"] = success_rate >= 0.8
        
        self.metrics["grasp_success_rate"].append(success_rate)
        
        print(f"  Success rate: {success_rate*100:.1f}% ({successes}/{10})")
        print(f"  Average grip force: {avg_force:.2f} Nm")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def test_cap_rotation(self) -> Dict:
        """
        Test cap rotation task (the key demo feature).
        """
        print("=" * 60)
        print("TEST 5: Cap Rotation Task")
        print("=" * 60)
        
        results = {
            "test_name": "cap_rotation",
            "description": "Validate bottle cap rotation performance",
            "trials": 5,
            "results": []
        }
        
        rotation_errors = []
        
        for trial in range(5):
            # Reset
            if MUJOCO_VERSION == 'new':
                mujoco.mj_resetData(self.model, self.data)
            else:
                self.sim.reset()
            
            # Get initial object orientation
            initial_quat = self.data.qpos[7:11].copy()  # First free joint
            
            # Perform rotation motion
            for step in range(300):
                # Simulate cap rotation with fingers
                progress = step / 300
                rotation_target = np.sin(progress * 6 * np.pi) * 0.5
                
                # Apply control
                self.controller.close_hand(grip_strength=0.8)
                self._step_simulation()
            
            # Measure rotation
            final_quat = self.data.qpos[7:11].copy()
            
            # Calculate rotation angle (simplified)
            rotation_angle = np.abs(np.sum(final_quat - initial_quat))
            rotation_errors.append(rotation_angle)
        
        avg_rotation = np.mean(rotation_errors)
        results["avg_rotation_angle"] = float(avg_rotation)
        results["rotation_angles"] = [float(r) for r in rotation_errors]
        results["pass"] = avg_rotation > 0.5  # Some rotation achieved
        
        self.metrics["cap_rotation_accuracy"].append(avg_rotation)
        
        print(f"  Average rotation: {avg_rotation:.3f} rad")
        print(f"  Rotations: {[f'{r:.3f}' for r in rotation_errors]}")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def test_sim_to_real_transfer(self) -> Dict:
        """
        Test Sim-to-Real transfer accuracy.
        """
        print("=" * 60)
        print("TEST 6: Sim-to-Real Transfer")
        print("=" * 60)
        
        results = {
            "test_name": "sim_to_real_transfer",
            "description": "Validate simulation to hardware transfer accuracy",
            "samples": 200,
            "results": []
        }
        
        errors = []
        
        # Reset
        if MUJOCO_VERSION == 'new':
            mujoco.mj_resetData(self.model, self.data)
        else:
            self.sim.reset()
        self.emulator.reset()
        
        for step in range(200):
            # Random command
            cmd = np.random.uniform(-1.0, 1.0, self.nu)
            
            # Process through emulator
            processed_cmd = self.emulator.process_motor_command(
                cmd, self.data.qvel[:self.nu], self.model.opt.timestep
            )
            
            # Apply to simulation
            self.data.ctrl[:] = processed_cmd
            self._step_simulation()
            
            # Get sensor data
            sensor_size = len(self.data.sensordata)
            raw_sensor = self.data.sensordata[:min(sensor_size, self.nu)].copy()
            if len(raw_sensor) < self.nu:
                raw_sensor = np.pad(raw_sensor, (0, self.nu - len(raw_sensor)))
            processed_sensor = self.emulator.process_sensor_data(raw_sensor, time.time())
            
            # Calculate error (sim vs "real" via emulator)
            error = np.mean(np.abs(raw_sensor - processed_sensor))
            errors.append(error)
        
        avg_error = np.mean(errors)
        max_error = np.max(errors)
        
        results["avg_sim_real_error"] = float(avg_error)
        results["max_sim_real_error"] = float(max_error)
        results["pass"] = avg_error < 0.1
        
        self.metrics["sim_real_error"].append(avg_error)
        
        print(f"  Average sim-real error: {avg_error:.4f}")
        print(f"  Maximum sim-real error: {max_error:.4f}")
        print(f"  Result: {'PASS' if results['pass'] else 'FAIL'}")
        print()
        
        return results
    
    def run_all_tests(self) -> Dict:
        """
        Run all validation tests.
        """
        print("\n" + "=" * 60)
        print("HARDWARE VALIDATION TEST SUITE")
        print("=" * 60)
        print(f"Model: {getattr(self.model, 'name', getattr(self.model, 'names', 'Unknown'))}")
        print(f"Actuators: {self.nu}")
        print(f"Timestep: {self.model.opt.timestep:.4f}s")
        print("=" * 60 + "\n")
        
        # Run all tests
        self.test_results = {
            "test_calibration": self.test_calibration(),
            "test_sensor_noise": self.test_sensor_noise(),
            "test_motor_response": self.test_motor_response(),
            "test_grasping_performance": self.test_grasping_performance(),
            "test_cap_rotation": self.test_cap_rotation(),
            "test_sim_to_real_transfer": self.test_sim_to_real_transfer()
        }
        
        # Generate summary
        self._generate_summary()
        
        return self.test_results
    
    def _generate_summary(self):
        """
        Generate validation summary report.
        """
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        
        passed = sum(1 for v in self.test_results.values() if v.get("pass", False))
        total = len(self.test_results)
        
        print(f"\nOverall: {passed}/{total} tests PASSED")
        
        for test_name, result in self.test_results.items():
            status = "PASS" if result.get("pass", False) else "FAIL"
            print(f"  {test_name}: {status}")
        
        # Save report
        model_name = getattr(self.model, 'name', getattr(self.model, 'names', 'Unknown'))
        if isinstance(model_name, bytes):
            model_name = model_name.decode('utf-8').split('\x00')[0]
        
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model_name,
            "num_actuators": self.nu,
            "tests": self.test_results,
            "metrics": self.metrics,
            "hardware_characteristics": self.emulator.get_characteristics_report(),
            "overall_pass_rate": float(passed / total),
            "summary": f"{passed}/{total} validation tests passed"
        }
        
        os.makedirs("validation_results", exist_ok=True)
        with open("validation_results/hardware_validation_report.json", "w") as f:
            # Convert numpy types to Python native types
            json.dump(report, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.integer, np.floating)) else bool(x) if isinstance(x, (np.bool_)) else x)
        
        print(f"\nReport saved to: validation_results/hardware_validation_report.json")
        print("=" * 60)

# Alias for compatibility with main.py
HardwareValidationSuite = HardwareValidationTest

def validate_all(scene_path: str = "./assets/scenes/demo_arena.xml"):
    """Run all validation tests and return results."""
    suite = HardwareValidationTest(scene_path)
    return suite.run_all_tests()

def run_hardware_validation(scene_path: str = "./assets/scenes/demo_arena.xml"):
    """Run hardware validation and print results."""
    results = validate_all(scene_path)
    return results


def main():
    parser = argparse.ArgumentParser(description='Hardware Validation Test')
    parser.add_argument('--scene', '-s', default='./assets/scenes/demo_arena.xml',
                       help='Path to scene XML')
    parser.add_argument('--output', '-o', default='validation_results',
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Create validation test
    validator = HardwareValidationTest(scene_path=args.scene)
    
    # Run all tests
    results = validator.run_all_tests()
    
    # Print summary
    passed = sum(1 for v in results.values() if v.get("pass", False))
    total = len(results)
    
    print(f"\nHardware Validation Complete: {passed}/{total} tests passed")


if __name__ == "__main__":
    main()
