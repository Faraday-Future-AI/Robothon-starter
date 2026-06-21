import json
import csv
import os

class MetricsLogger:
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.traj_file = open(os.path.join(self.log_dir, "trajectory.csv"), "w", newline="")
        self.traj_writer = csv.writer(self.traj_file)
        self.traj_writer.writerow(["time", "x", "y", "z"])

        self.sensor_file = open(os.path.join(self.log_dir, "sensor_log.csv"), "w", newline="")
        self.sensor_writer = csv.writer(self.sensor_file)
        self.sensor_writer.writerow(["time", "touch_force"])
        
        self.max_force = 0.0
        self.start_time = 0.0
        self.end_time = 0.0

    def log_step(self, time, pos, touch_force):
        if self.start_time == 0.0:
            self.start_time = time
        self.end_time = time
        self.traj_writer.writerow([time, pos[0], pos[1], pos[2]])
        self.sensor_writer.writerow([time, touch_force])
        if touch_force > self.max_force:
            self.max_force = float(touch_force)

    def finalize(self, success, success_gates):
        self.traj_file.close()
        self.sensor_file.close()
        
        report = {
            "task_success": bool(success),
            "max_force_n": float(self.max_force),
            "duration_s": float(self.end_time - self.start_time),
            "success_gates": success_gates
        }
        report_path = os.path.join(self.log_dir, "..", "evaluation_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=4)
        print(f"Metrics saved to {report_path}")
