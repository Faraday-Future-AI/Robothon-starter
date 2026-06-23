"""Aegis Franka Panda Smart Manipulation - 任务执行模块

包含: 拾取、放置、堆叠、分拣、任务编排
"""

import numpy as np
from typing import Dict, List, Optional


class TaskExecutor:
    """任务执行器"""
    
    def __init__(self, controller):
        """初始化任务执行器
        
        参数:
            controller: FrankaController实例
        """
        self.controller = controller
    
    def pick_object(self, object_pos: np.ndarray, 
                   approach_height: float = 0.1) -> Dict:
        """执行完整拾取操作
        
        参数:
            object_pos: 物体位置 (3,)
            approach_height: 接近高度
            
        返回:
            操作结果
        """
        # 1. 计算抓取规划
        approach_vec = np.array([0, 0, -1])  # 从上方接近
        grasp_plan = self.controller.grasp_planner.compute_grasp_pose(
            object_pos, approach_vec
        )
        
        # 2. 移动到预抓取位置
        pre_grasp = self.controller.grasp_planner.pre_grasp_position(
            object_pos, approach_height
        )
        self.controller._move_to_cartesian_pos(pre_grasp)
        
        # 3. 打开夹爪
        self.controller.gripper_control(0.08)
        
        # 4. 下降到抓取位置
        self.controller._move_to_cartesian_pos(grasp_plan.grasp_pos)
        
        # 5. 闭合夹爪抓取
        self.controller.gripper_control(grasp_plan.grasp_width)
        
        # 6. 力反馈验证
        force_data = self.controller.force_estimator.estimate_force(self.controller.data)
        
        # 7. 提升
        self.controller._move_to_cartesian_pos(grasp_plan.lift_pos)
        
        return {
            "success": force_data["is_contact"],
            "force": force_data["total_force"],
            "grasp_width": grasp_plan.grasp_width
        }
    
    def place_object(self, place_pos: np.ndarray,
                    release_height: float = 0.05) -> Dict:
        """执行完整放置操作
        
        参数:
            place_pos: 放置位置 (3,)
            release_height: 释放高度
            
        返回:
            操作结果
        """
        # 1. 移动到放置位置上方
        above_place = place_pos + np.array([0, 0, release_height])
        self.controller._move_to_cartesian_pos(above_place)
        
        # 2. 下降到放置位置
        self.controller._move_to_cartesian_pos(place_pos)
        
        # 3. 打开夹爪释放
        self.controller.gripper_control(0.08)
        
        # 4. 提升离开
        self.controller._move_to_cartesian_pos(above_place)
        
        return {"success": True}
    
    def stack_objects(self, object_positions: List[np.ndarray],
                     stack_height: float = 0.04) -> Dict:
        """堆叠物体
        
        参数:
            object_positions: 物体位置列表
            stack_height: 每层堆叠高度
            
        返回:
            操作结果
        """
        results = []
        
        for i, pos in enumerate(object_positions):
            # 计算堆叠目标位置
            target = pos.copy()
            target[2] += i * stack_height
            
            # 执行拾取和放置
            pick_result = self.pick_object(pos)
            place_result = self.place_object(target)
            
            results.append({
                "object_index": i,
                "pick_success": pick_result["success"],
                "place_success": place_result["success"]
            })
        
        return {
            "total": len(object_positions),
            "success": sum(1 for r in results if r["pick_success"] and r["place_success"]),
            "details": results
        }
    
    def sort_objects(self, objects: List[Dict], 
                    target_zones: List[Dict]) -> Dict:
        """分拣物体
        
        参数:
            objects: 物体列表 [{pos, category}]
            target_zones: 目标区域列表 [{pos, category}]
            
        返回:
            操作结果
        """
        results = []
        
        for obj in objects:
            # 找到匹配的目标区域
            target = None
            for zone in target_zones:
                if zone.get("category") == obj.get("category"):
                    target = zone
                    break
            
            if target is None:
                target = target_zones[0]  # 默认放到第一个区域
            
            # 执行拾取和放置
            pick_result = self.pick_object(np.array(obj["pos"]))
            place_result = self.place_object(np.array(target["pos"]))
            
            results.append({
                "category": obj.get("category", "unknown"),
                "pick_success": pick_result["success"],
                "place_success": place_result["success"]
            })
        
        return {
            "total": len(objects),
            "success": sum(1 for r in results if r["pick_success"] and r["place_success"]),
            "details": results
        }
    
    def task_orchestration(self, task_sequence: List[str]) -> Dict:
        """任务编排
        
        参数:
            task_sequence: 任务序列 ["pick", "place", "stack", ...]
            
        返回:
            编排结果
        """
        results = []
        
        for task_name in task_sequence:
            if task_name == "pick":
                # 默认拾取位置
                result = self.pick_object(np.array([0.3, 0, 0.1]))
            elif task_name == "place":
                result = self.place_object(np.array([0, 0.3, 0.1]))
            elif task_name == "home":
                self.controller.move_to_home()
                result = {"success": True}
            else:
                result = {"success": False, "error": f"Unknown task: {task_name}"}
            
            results.append({"task": task_name, "result": result})
        
        return {
            "total": len(task_sequence),
            "completed": sum(1 for r in results if r["result"].get("success", False)),
            "details": results
        }


__all__ = ["TaskExecutor"]
