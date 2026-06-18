import sys
import tty
import termios
import numpy as np

class KeyboardTeleop:
    def __init__(self, controller):
        self.controller = controller
        self.speed = 0.1
        self.joint_idx = 0
        self.n_joints = 10
        
    def get_key(self):
        """Read a single key from keyboard"""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        return ch
    
    def print_help(self):
        """Print keyboard controls"""
        print("=" * 60)
        print("          Keyboard Teleoperation          ")
        print("=" * 60)
        print("  Arrow Up/Down: Move selected joint      ")
        print("  Arrow Left/Right: Select joint          ")
        print("  Space: Reset all joints                 ")
        print("  g/G: Grasp/Release                      ")
        print("  q/Q: Quit                               ")
        print("=" * 60)
        print(f"  Current joint: {self.joint_idx+1}/{self.n_joints}")
        print("=" * 60)
    
    def run(self):
        """Run keyboard teleoperation loop"""
        self.print_help()
        
        while True:
            key = self.get_key()
            
            if key == 'q' or key == 'Q':
                print("Exiting teleoperation...")
                break
            
            elif key == '\x1b[A':  # Up arrow
                self.controller.target_positions[self.joint_idx] += self.speed
                print(f"Joint {self.joint_idx+1}: {self.controller.target_positions[self.joint_idx]:.2f}")
            
            elif key == '\x1b[B':  # Down arrow
                self.controller.target_positions[self.joint_idx] -= self.speed
                print(f"Joint {self.joint_idx+1}: {self.controller.target_positions[self.joint_idx]:.2f}")
            
            elif key == '\x1b[C':  # Right arrow
                self.joint_idx = min(self.joint_idx + 1, self.n_joints - 1)
                print(f"Selected joint: {self.joint_idx+1}/{self.n_joints}")
            
            elif key == '\x1b[D':  # Left arrow
                self.joint_idx = max(self.joint_idx - 1, 0)
                print(f"Selected joint: {self.joint_idx+1}/{self.n_joints}")
            
            elif key == ' ':  # Space
                self.controller.target_positions = np.zeros(self.n_joints)
                print("All joints reset to 0")
            
            elif key == 'g':  # Grasp
                self.controller.target_positions = np.ones(self.n_joints) * 0.8
                print("Grasping...")
            
            elif key == 'G':  # Release
                self.controller.target_positions = np.zeros(self.n_joints)
                print("Releasing...")

if __name__ == "__main__":
    # Standalone test mode
    class MockController:
        def __init__(self):
            self.target_positions = np.zeros(10)
    
    controller = MockController()
    teleop = KeyboardTeleop(controller)
    teleop.run()
