import os
import sys
import argparse
import time
import yaml
import numpy as np
import mujoco

# Import local project modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.robot_controller import RobotController
from src.scene_builder import SceneBuilder
from src.data_logger import DataLogger
from src.video_recorder import VideoRecorder
from src.overlay import HUDOverlay
from src.domain_randomizer import DomainRandomizer

def run_episode(model, data, level_num, config, record=False, recorder=None, collect_data=False, max_duration=60.0):
    """
    Runs a single simulation episode for the specified level.
    """
    level_cfg = config['levels'][level_num]
    print(f"\n--- Starting Level {level_num}: {level_cfg['name']} ---")
    
    # 1. Initialize Scene Builder and Robot Controller
    builder = SceneBuilder(model, data, config)
    controller = RobotController(model, data, config)
    
    # Position cubes and platform for the level
    builder.setup_level(level_num)
    controller.start_stacking(level_cfg['cube_count'])
    
    # 2. Setup Data Logger if in collection mode
    logger = None
    if collect_data:
        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        logger = DataLogger(model, data, level_num, save_dir)
        
    # 3. Setup HUD Overlay
    hud = HUDOverlay()
    
    # 4. Simulation loop variables
    dt = model.opt.timestep # 0.002s
    sim_time = 0.0
    next_render_time = 0.0
    render_interval = 1.0 / 30.0 # 30 FPS
    
    # Grip force sensor ID
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "grip_force")
    sensor_adr = model.sensor_adr[sensor_id] if sensor_id >= 0 else -1
    sensor_dim = model.sensor_dim[sensor_id] if sensor_id >= 0 else 0
    
    status_str = "Initializing"
    last_status_print_time = -1.0
    prev_status = ""
    
    # Run simulation
    while sim_time < max_duration and controller.state != controller.STATE_DONE:
        # Check and apply perturbations in Level 3
        pert_alert = builder.apply_perturbation(level_num, sim_time)
        if pert_alert:
            print(f"[{sim_time:.2f}s] {pert_alert}")
            
        # Step controller
        status_str = controller.step(dt)
        if status_str != prev_status or sim_time - last_status_print_time >= 1.0:
            print(f"[{sim_time:.2f}s] Robot: {status_str}")
            prev_status = status_str
            last_status_print_time = sim_time
        
        # Step physics
        mujoco.mj_step(model, data)
        sim_time = data.time
        
        # Record step data for trajectory logging
        if logger:
            logger.record_step(sim_time)
            
        # Handle video frame recording
        if record and recorder and sim_time >= next_render_time:
            # Measure actual physical tower height
            stacked_count = 0
            max_z = 0.51 # platform surface top height
            platform_pos = config['robot']['platform_pos']
            for body_id in controller.cube_body_ids:
                pos = data.xpos[body_id]
                # Distance to platform center
                dist_xy = np.hypot(pos[0] - platform_pos[0], pos[1] - platform_pos[1])
                # If cube is horizontally close to platform and vertically above table
                if dist_xy < 0.065 and pos[2] > 0.52:
                    stacked_count += 1
                    if pos[2] > max_z:
                        max_z = pos[2]
            
            tower_height_cm = (max_z - 0.51) * 100.0
            
            # Read force sensor
            force_val = 0.0
            if sensor_adr >= 0:
                force_val = np.linalg.norm(data.sensordata[sensor_adr : sensor_adr + sensor_dim])
                
            # Render visual frame
            frame = recorder.record_frame(data, controller.state)
            
            # Retrieve tactile forces and EE position for HUD visualization
            tactile_forces, _, _ = controller.adaptive_grip.get_tactile_readings()
            ee_pos = data.site_xpos[controller.osc_controller.pinch_site_id].copy()

            # Draw HUD overlay onto the frame
            hud_info = {
                "level_name": level_cfg['name'],
                "level_num": level_num,
                "stacked": stacked_count,
                "total": level_cfg['cube_count'],
                "height_cm": tower_height_cm,
                "status": status_str,
                "force_n": force_val,
                "sim_time": sim_time,
                "perturbation_alert": pert_alert,
                "tactile_readings": list(tactile_forces),
                "ee_pos": list(ee_pos)
            }
            # Save annotated frame
            annotated_frame = hud.draw(frame, hud_info)
            recorder.save_frame(annotated_frame)
            
            next_render_time += render_interval

    # Episode ended
    # Check success: all cubes placed and tower height corresponds to stacked cubes
    stacked_count = 0
    max_z = 0.51
    platform_pos = config['robot']['platform_pos']
    for body_id in controller.cube_body_ids:
        pos = data.xpos[body_id]
        dist_xy = np.hypot(pos[0] - platform_pos[0], pos[1] - platform_pos[1])
        if dist_xy < 0.065 and pos[2] > 0.52:
            stacked_count += 1
            if pos[2] > max_z:
                max_z = pos[2]
                
    success = (stacked_count >= level_cfg['cube_count'])
    tower_height_cm = (max_z - 0.51) * 100.0
    
    print(f"Level {level_num} finished. Time: {sim_time:.2f}s. Stacked: {stacked_count}/{level_cfg['cube_count']}. Success: {success}")
    
    if logger:
        log_path = logger.save_episode(success, stacked_count, tower_height_cm / 100.0)
        print(f"Trajectory saved to: {log_path}")
        
    return success, stacked_count, tower_height_cm

def main():
    parser = argparse.ArgumentParser(description="Tower Stacker Pro Simulation Runner")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=1, help="Run a specific level (1, 2, or 3)")
    parser.add_argument("--record", action="store_true", help="Record video of the run")
    parser.add_argument("--demo", action="store_true", help="Run showcase demo of all 3 levels back-to-back")
    parser.add_argument("--collect-data", action="store_true", help="Run in data collection mode")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run (for data collection or benchmark)")
    parser.add_argument("--benchmark", action="store_true", help="Run in auto-benchmarking mode with domain randomization")
    args = parser.parse_args()

    # Load configuration
    project_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_dir, "config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load MuJoCo Model
    scene_xml_path = os.path.join(project_dir, "scenes", "tower_scene.xml")
    if not os.path.exists(scene_xml_path):
        print(f"Error: Scene file not found at {scene_xml_path}")
        sys.exit(1)
        
    print(f"Loading scene: {scene_xml_path}")
    model = mujoco.MjModel.from_xml_path(scene_xml_path)
    data = mujoco.MjData(model)
    
    # Adjust options
    model.opt.timestep = 0.002 # 2ms

    if args.demo:
        # Demo mode: run all 3 levels back-to-back and save one video
        print("\n=== RUNNING TOWER STACKER PRO SHOWCASE DEMO ===")
        
        # We need a renderer to record video
        renderer = mujoco.Renderer(model, width=1280, height=720)
        output_video_path = os.path.join(project_dir, "demo.mp4")
        recorder = VideoRecorder(model, renderer, fps=30, output_path=output_video_path)
        
        # Level 1 (Easy) - max 35 seconds
        recorder.add_chapter_card("Level 1: Easy Stacking", duration_seconds=1.5)
        run_episode(model, data, 1, config, record=True, recorder=recorder, collect_data=False, max_duration=35.0)
        
        # Reset simulation state fully before next level
        mujoco.mj_resetData(model, data)
        
        # Level 2 (Medium) - max 60 seconds
        recorder.add_chapter_card("Level 2: Medium Randomized", duration_seconds=1.5)
        run_episode(model, data, 2, config, record=True, recorder=recorder, collect_data=False, max_duration=60.0)
        
        # Reset simulation state
        mujoco.mj_resetData(model, data)
        
        # Level 3 (Hard) - max 100 seconds
        recorder.add_chapter_card("Level 3: Hard Stacking under Perturbations", duration_seconds=1.5)
        run_episode(model, data, 3, config, record=True, recorder=recorder, collect_data=False, max_duration=100.0)
        
        # Save completed video
        recorder.save_video()
        
    elif args.collect_data:
        # Data collection mode: run N episodes of the selected level
        print(f"\n=== DATA COLLECTION MODE: {args.episodes} episodes of Level {args.level} ===")
        successes = 0
        
        for ep in range(args.episodes):
            print(f"\n--- Episode {ep+1}/{args.episodes} ---")
            mujoco.mj_resetData(model, data)
            success, _, _ = run_episode(model, data, args.level, config, record=False, collect_data=True, max_duration=45.0)
            if success:
                successes += 1
                
        print(f"\nData collection completed. Success rate: {successes}/{args.episodes} ({successes/args.episodes * 100:.1f}%)")
        
    elif args.benchmark:
        # Benchmark mode: run N episodes with domain randomization
        print(f"\n=== BENCHMARKING MODE: {args.episodes} episodes of Level {args.level} ===")
        
        # Enable sensor noise in the config for benchmark
        if 'randomization' not in config:
            config['randomization'] = {}
        config['randomization']['sensor_noise'] = True
        
        randomizer = DomainRandomizer(model, data, config)
        results = []
        
        for ep in range(args.episodes):
            print(f"\n--- Episode {ep+1}/{args.episodes} ---")
            mujoco.mj_resetData(model, data)
            randomizer.reset_physics()
            randomizer.randomize_physics(args.level)
            
            # Run episode
            max_durs = {1: 35.0, 2: 60.0, 3: 100.0}
            max_dur = max_durs.get(args.level, 45.0)
            success, stacked, height = run_episode(
                model, data, args.level, config,
                record=False, collect_data=False, max_duration=max_dur
            )
            
            # Determine failure reason
            failure_reason = "N/A"
            if not success:
                if data.time >= max_dur - 0.1:
                    failure_reason = "Timeout (Max duration exceeded)"
                elif np.any(np.isnan(data.qpos)):
                    failure_reason = "Simulation Instability (NaNs)"
                else:
                    failure_reason = f"Dropped/Incomplete (Only stacked {stacked}/{config['levels'][args.level]['cube_count']})"
                    
            results.append({
                "episode": ep + 1,
                "success": success,
                "stacked": stacked,
                "height_cm": height,
                "failure_reason": failure_reason,
                "tilt_deg": config['levels'][args.level].get('tilt_angle_deg', 0.0)
            })
            
        # Restore nominal physics
        randomizer.reset_physics()
        
        # Calculate statistics
        total_episodes = len(results)
        successes = sum(1 for r in results if r['success'])
        success_rate = (successes / total_episodes) * 100.0
        
        heights = [r['height_cm'] for r in results]
        mean_height = np.mean(heights)
        std_height = np.std(heights)
        max_height = np.max(heights)
        min_height = np.min(heights)
        
        failures = {}
        for r in results:
            if not r['success']:
                reason = r['failure_reason']
                failures[reason] = failures.get(reason, 0) + 1
                
        # Generate benchmark_report.md
        report_path = os.path.join(project_dir, "benchmark_report.md")
        with open(report_path, "w") as f:
            f.write(f"# Tower Stacker Pro - Benchmark Report\n\n")
            f.write(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Level: {args.level} ({config['levels'][args.level]['name']})\n")
            f.write(f"Total Episodes: {total_episodes}\n\n")
            
            f.write(f"## Key Metrics\n")
            f.write(f"- **Success Rate:** {success_rate:.1f}% ({successes}/{total_episodes})\n")
            f.write(f"- **Average Tower Height:** {mean_height:.2f} cm\n")
            f.write(f"- **Max Tower Height:** {max_height:.2f} cm\n")
            f.write(f"- **Min Tower Height:** {min_height:.2f} cm\n")
            f.write(f"- **Height Std Dev:** {std_height:.2f} cm\n\n")
            
            f.write(f"## Failure Category Breakdown\n")
            if failures:
                f.write(f"| Failure Reason | Count | Percentage |\n")
                f.write(f"|---|---|---|\n")
                for reason, count in failures.items():
                    pct = (count / (total_episodes - successes)) * 100.0
                    f.write(f"| {reason} | {count} | {pct:.1f}% |\n")
            else:
                f.write(f"No failures recorded! 100% success rate.\n")
            f.write(f"\n")
            
            f.write(f"## Episode Logs\n")
            f.write(f"| Ep | Success | Cubes Stacked | Tower Height (cm) | Platform Tilt (deg) | Failure Reason |\n")
            f.write(f"|---|---|---|---|---|---|\n")
            for r in results:
                f.write(f"| {r['episode']} | {r['success']} | {r['stacked']} | {r['height_cm']:.2f} | {r['tilt_deg']:.2f} | {r['failure_reason']} |\n")
                
        print(f"\nBenchmark completed! Success rate: {successes}/{total_episodes} ({success_rate:.1f}%)")
        print(f"Report generated: {report_path}")
        
    else:
        # Single episode execution
        renderer = None
        recorder = None
        if args.record:
            renderer = mujoco.Renderer(model, width=1280, height=720)
            output_video_path = os.path.join(project_dir, f"level_{args.level}_run.mp4")
            recorder = VideoRecorder(model, renderer, fps=30, output_path=output_video_path)
            
        run_episode(model, data, args.level, config, record=args.record, recorder=recorder, collect_data=False, max_duration=50.0)
        
        if args.record:
            recorder.save_video()

if __name__ == "__main__":
    main()
