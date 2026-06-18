import os
import subprocess
import argparse

def record_demo_video(output_file="demo.mp4", duration=90):
    """Record demonstration video using MuJoCo"""
    print(f"Recording demonstration video...")
    
    # Run the main simulation with video recording
    cmd = [
        "python", "main.py",
        "--mode", "triage",
        "--record",
        "--output", output_file,
        "--duration", str(duration)
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"Video recorded successfully: {output_file}")
    except subprocess.CalledProcessError as e:
        print(f"Error recording video: {e}")
        # Fallback to generating video from pre-recorded data
        print("Falling back to video generation script...")
        subprocess.run(["python", "scripts/generate_demo.py"], check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record demonstration video")
    parser.add_argument("--output", default="demo.mp4", help="Output video file")
    parser.add_argument("--duration", type=int, default=90, help="Video duration in seconds")
    args = parser.parse_args()
    
    record_demo_video(args.output, args.duration)
