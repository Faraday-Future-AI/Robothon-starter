import argparse
import mujoco
import json
import time
import os

from controller import Controller
from state_machine import StateMachine
from sensors import Sensors
from metrics import MetricsLogger
from randomize import DomainRandomizer
from render_video import VideoRenderer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--num-rollouts', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    model_path = "models/scene.xml"
    
    for rollout in range(args.num_rollouts):
        print(f"Starting rollout {rollout+1}/{args.num_rollouts}")
        model = mujoco.MjModel.from_xml_path(model_path)
        
        randomizer = DomainRandomizer(model)
        hot_cell_idx = 0
        if args.stress:
            hot_cell_idx = randomizer.randomize()
            print(f"Stress mode: Randomizer selected hot cell {hot_cell_idx}")
        
        # Color the hot cell red
        hot_cell_geom_name = f"cell_{hot_cell_idx}_geom"
        hot_cell_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, hot_cell_geom_name)
        if hot_cell_geom_id != -1:
            hot_cell_mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "hot_cell_mat")
            model.geom_matid[hot_cell_geom_id] = hot_cell_mat_id

        data = mujoco.MjData(model)
        
        with open("configs/task_config.json", "r") as f:
            task_config = json.load(f)

        controller = Controller(model, data)
        sensors = Sensors(model, data)
        state_machine = StateMachine(model, data, controller, sensors, task_config)
        state_machine.hot_cell_idx = hot_cell_idx
        
        metrics = MetricsLogger(log_dir=f"logs/rollout_{rollout}" if args.stress and args.num_rollouts > 1 else "logs")
        
        renderer = None
        if args.record and rollout == 0:
            renderer = VideoRenderer(model, data)

        mujoco.mj_step(model, data)

        max_steps = 45000
        step = 0
        success = False

        while step < max_steps:
            current_time = data.time
            
            success = state_machine.update(current_time)
            controller.step(current_time)
            
            mujoco.mj_step(model, data)
            
            metrics.log_step(current_time, controller.get_pos(), sensors.get_touch_force())
            
            if renderer:
                renderer.render_step(current_time, state_machine=state_machine, success=success)
                
            if success:
                print("Task succeeded!")
                break
                
            step += 1

        if not success:
            print("Task timed out or failed.")
            
        metrics.finalize(success, state_machine.success_gates)
        if renderer:
            renderer.save()

if __name__ == "__main__":
    main()
