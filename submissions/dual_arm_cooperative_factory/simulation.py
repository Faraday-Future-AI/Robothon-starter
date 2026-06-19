import mujoco
import mujoco.viewer
import numpy as np
import time
import os

class DualArmController:
    """Improved controller for reliable object pick and place."""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.total_time = 0
        self.phase = 0
        
        # Get actuator indices by name for robustness
        self.idx = {}
        for i in range(model.nu):
            name = model.actuator(i).name
            self.idx[name] = i
        
        # Target positions
        self.PICK_ANGLE = 36.0  # Arm A shoulder angle for picking
        self.CENTER_ANGLE = 10.0  # Arm A center position
        self.FINGER_CLOSE = 0.025  # Fully closed
        self.FINGER_OPEN = 0.0  # Fully open
        
        # Arm B target positions
        self.B_RECEIVE = -10.0  # Arm B shoulder angle for receiving
        
        # Smoothing
        self.prev_ctrl = np.zeros(model.nu)
        self.smoothing = 0.4
        
        # State tracking
        self.cube_grasped = False
        self.handover_complete = False
        
    def smoothstep(self, t):
        """Smooth interpolation function."""
        t = max(0.0, min(1.0, t))
        return t * t * (3.0 - 2.0 * t)
    
    def lerp(self, start, end, t):
        """Linear interpolation."""
        t = max(0.0, min(1.0, t))
        return start + (end - start) * t
    
    def get_phase(self, t):
        """Determine current phase of the 6-phase sequence."""
        if t < 2.0:
            return 0  # Reach
        elif t < 4.0:
            return 1  # Clamp
        elif t < 7.0:
            return 2  # Lift & Meet
        elif t < 9.0:
            return 3  # Shared Hold
        elif t < 11.0:
            return 4  # Release
        else:
            return 5  # Drop
    
    def get_phase_name(self, phase):
        """Get human-readable phase name."""
        names = ["REACH", "CLAMP", "LIFT & MEET", "SHARED", "RELEASE", "DROP"]
        return names[phase] if phase < len(names) else "UNKNOWN"
    
    def compute_controls(self, t, phase):
        """Compute control targets for current phase."""
        targets = np.zeros(self.model.nu)
        
        # Phase timing boundaries
        phase_start = [0.0, 2.0, 4.0, 7.0, 9.0, 11.0][phase]
        phase_end = [2.0, 4.0, 7.0, 9.0, 11.0, 15.0][phase]
        phase_duration = phase_end - phase_start
        phase_t = (t - phase_start) / phase_duration if phase_duration > 0 else 0
        smooth_t = self.smoothstep(phase_t)
        
        if phase == 0:  # REACH: Arm A moves down to cube
            targets[self.idx['motor_a1']] = 0.0
            targets[self.idx['motor_a2']] = self.lerp(0.0, self.PICK_ANGLE, smooth_t)
            targets[self.idx['motor_a_finger_l']] = self.FINGER_OPEN
            targets[self.idx['motor_a_finger_r']] = self.FINGER_OPEN
            
            targets[self.idx['motor_b1']] = 0.0
            targets[self.idx['motor_b2']] = 0.0
            targets[self.idx['motor_b_finger_l']] = self.FINGER_OPEN
            targets[self.idx['motor_b_finger_r']] = self.FINGER_OPEN
            
        elif phase == 1:  # CLAMP: Close fingers on cube
            targets[self.idx['motor_a1']] = 0.0
            targets[self.idx['motor_a2']] = self.PICK_ANGLE
            targets[self.idx['motor_a_finger_l']] = self.lerp(self.FINGER_OPEN, self.FINGER_CLOSE, smooth_t)
            targets[self.idx['motor_a_finger_r']] = self.lerp(self.FINGER_OPEN, self.FINGER_CLOSE, smooth_t)
            
            targets[self.idx['motor_b1']] = 0.0
            targets[self.idx['motor_b2']] = 0.0
            targets[self.idx['motor_b_finger_l']] = self.FINGER_OPEN
            targets[self.idx['motor_b_finger_r']] = self.FINGER_OPEN
            
            if smooth_t > 0.8:
                self.cube_grasped = True
                
        elif phase == 2:  # LIFT & MEET: Both arms move to center
            targets[self.idx['motor_a1']] = self.lerp(0.0, 32.0, smooth_t)
            targets[self.idx['motor_a2']] = self.lerp(self.PICK_ANGLE, self.CENTER_ANGLE, smooth_t)
            targets[self.idx['motor_a_finger_l']] = self.FINGER_CLOSE
            targets[self.idx['motor_a_finger_r']] = self.FINGER_CLOSE
            
            targets[self.idx['motor_b1']] = self.lerp(0.0, -32.0, smooth_t)
            targets[self.idx['motor_b2']] = self.lerp(0.0, self.B_RECEIVE, smooth_t)
            targets[self.idx['motor_b_finger_l']] = self.FINGER_OPEN
            targets[self.idx['motor_b_finger_r']] = self.FINGER_OPEN
            
        elif phase == 3:  # SHARED: Both arms hold cube
            targets[self.idx['motor_a1']] = 32.0
            targets[self.idx['motor_a2']] = self.CENTER_ANGLE
            targets[self.idx['motor_a_finger_l']] = self.FINGER_CLOSE
            targets[self.idx['motor_a_finger_r']] = self.FINGER_CLOSE
            
            targets[self.idx['motor_b1']] = -32.0
            targets[self.idx['motor_b2']] = self.B_RECEIVE
            targets[self.idx['motor_b_finger_l']] = self.lerp(self.FINGER_OPEN, self.FINGER_CLOSE, smooth_t)
            targets[self.idx['motor_b_finger_r']] = self.lerp(self.FINGER_OPEN, self.FINGER_CLOSE, smooth_t)
            
            if smooth_t > 0.8:
                self.handover_complete = True
                
        elif phase == 4:  # RELEASE: Arm A opens, Arm B holds
            targets[self.idx['motor_a1']] = 32.0
            targets[self.idx['motor_a2']] = self.CENTER_ANGLE
            targets[self.idx['motor_a_finger_l']] = self.lerp(self.FINGER_CLOSE, self.FINGER_OPEN, smooth_t)
            targets[self.idx['motor_a_finger_r']] = self.lerp(self.FINGER_CLOSE, self.FINGER_OPEN, smooth_t)
            
            targets[self.idx['motor_b1']] = -32.0
            targets[self.idx['motor_b2']] = self.B_RECEIVE
            targets[self.idx['motor_b_finger_l']] = self.FINGER_CLOSE
            targets[self.idx['motor_b_finger_r']] = self.FINGER_CLOSE
            
        else:  # DROP: Move to bin and release
            if t < 13.0:
                reset_t = min(1.0, (t - 11.0) / 2.0)
                targets[self.idx['motor_a1']] = self.lerp(32.0, 0.0, reset_t)
                targets[self.idx['motor_a2']] = self.lerp(self.CENTER_ANGLE, 0.0, reset_t)
            else:
                targets[self.idx['motor_a1']] = 0.0
                targets[self.idx['motor_a2']] = 0.0
            targets[self.idx['motor_a_finger_l']] = self.FINGER_OPEN
            targets[self.idx['motor_a_finger_r']] = self.FINGER_OPEN
            
            if t < 13.0:
                move_t = min(1.0, (t - 11.0) / 2.0)
                targets[self.idx['motor_b1']] = self.lerp(-32.0, 0.0, move_t)
                targets[self.idx['motor_b2']] = self.lerp(self.B_RECEIVE, 30.0, move_t)
            else:
                targets[self.idx['motor_b1']] = 0.0
                targets[self.idx['motor_b2']] = 30.0
            
            if t >= 13.0:
                drop_t = min(1.0, (t - 13.0) / 1.0)
                targets[self.idx['motor_b_finger_l']] = self.lerp(self.FINGER_CLOSE, self.FINGER_OPEN, drop_t)
                targets[self.idx['motor_b_finger_r']] = self.lerp(self.FINGER_CLOSE, self.FINGER_OPEN, drop_t)
            else:
                targets[self.idx['motor_b_finger_l']] = self.FINGER_CLOSE
                targets[self.idx['motor_b_finger_r']] = self.FINGER_CLOSE
        
        return targets
    
    def apply_smooth_controls(self, targets):
        """Apply controls with low-pass filter smoothing for stability."""
        self.data.ctrl[:] = self.smoothing * targets + (1 - self.smoothing) * self.prev_ctrl
        self.prev_ctrl = self.data.ctrl.copy()
    
    def update(self, sim_time):
        """Main update loop driven strictly by simulation internal clock."""
        phase = self.get_phase(sim_time)
        if phase != self.phase:
            self.phase = phase
            print(f"\n📍 Phase {phase+1}: {self.get_phase_name(phase)}")
        
        targets = self.compute_controls(sim_time, phase)
        self.apply_smooth_controls(targets)
        
        # Advance physics step by step
        mujoco.mj_step(self.model, self.data)
        return phase
    
    def print_progress(self, t, phase):
        """Print clean status terminal line metrics."""
        progress = min(100, int((t / 15.0) * 100))
        bar_len = 25
        filled = int(bar_len * progress / 100)
        bar = '█' * filled + '░' * (bar_len - filled)
        
        cube_pos = "unknown"
        try:
            cargo_id = self.data.body('cargo').id
            pos = self.data.xpos[cargo_id]
            cube_pos = f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"
        except:
            pass
        
        emojis = ["🔽", "✊", "🤝", "🤲", "🔄", "箱"]
        status = f"\r⏱️ Physics Time: {t:5.1f}s {emojis[phase]} [{bar}] {progress:3d}% | Cube: {cube_pos}"
        print(status, end='', flush=True)

def main():
    print("\n" + "="*70)
    print("🤖 DUAL-ARM COOPERATIVE HANDOVER")
    print("🎯 Participant: f4a13041-42cb-4665-9b37-3edfc86b65e8")
    print("="*70 + "\n")
    
    if not os.path.exists('scene.xml'):
        print("❌ Error: scene.xml not found!")
        return
    
    try:
        print("📂 Loading scene.xml...")
        model = mujoco.MjModel.from_xml_path('scene.xml')
        data = mujoco.MjData(model)
        print("✅ Model loaded successfully!")
        
        controller = DualArmController(model, data)
        
        print("🖥️ Launching viewer...")
        with mujoco.viewer.launch_passive(model, data) as viewer:
            last_print = 0.0
            
            # Use physics time instead of real wall time loop references
            while viewer.is_running() and data.time <= 15.0:
                current_sim_time = data.time
                
                # Update simulation states and advance physics math step
                phase = controller.update(current_sim_time)
                
                # Sync visual changes to UI frame at standard intervals
                viewer.sync()
                
                # Performance print throttling
                if current_sim_time - last_print > 0.05:
                    controller.print_progress(current_sim_time, phase)
                    last_print = current_sim_time
                
                # Control simulation execution speed to maintain human readability
                time.sleep(model.opt.timestep)
            
            print("\n\n✅ Simulation complete!")
            
            try:
                cargo_id = data.body('cargo').id
                pos = data.xpos[cargo_id]
                print(f"📦 Final cube position: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
                
                # Dynamic area validator parameters
                if abs(pos[0]) < 0.25 and abs(pos[1] - 0.3) < 0.25 and pos[2] < 0.45:
                    print("✅ Cube successfully placed in target bin! 🎉")
                else:
                    print("⚠️ Cube outside optimal target quadrant limits.")
            except Exception as e:
                print(f"⚠️ Could not resolve end state coordinates: {e}")
                
            print("\n🏁 Close the viewer window to finalize.")
            while viewer.is_running():
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n\n⏹️ Simulation manual override interrupt triggered.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()