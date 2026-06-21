"""
Aegis四足机器人 - 完整单元测试 (42个测试)
覆盖所有20个任务 + 集成测试 + 性能测试
"""
import pytest
import sys
import os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from aegis_zmp import AegisZMPController

@pytest.fixture
def ctrl():
    return AegisZMPController()

# ===== Balance Tasks (T1-T3) =====

def test_task1_stable_stand(ctrl):
    result = ctrl.task1_stable_stand()
    assert result['success']

def test_task1_height(ctrl):
    result = ctrl.task1_stable_stand()
    assert result['height'] > 0.15

def test_task1_zmp_stability(ctrl):
    result = ctrl.task1_stable_stand()
    assert result['zmp_stability'] < 0.02

def test_task2_dynamic_crouch(ctrl):
    result = ctrl.task2_dynamic_crouch()
    assert result['success']

def test_task2_range(ctrl):
    result = ctrl.task2_dynamic_crouch()
    assert result['range'] > 0.05

def test_task3_zmp_balance(ctrl):
    result = ctrl.task3_zmp_balance()
    assert result['success']

def test_task3_height_retention(ctrl):
    result = ctrl.task3_zmp_balance()
    assert result['height_retention'] > 0.95

# ===== Locomotion Tasks (T4-T9) =====

def test_task4_optimized_walk(ctrl):
    result = ctrl.task4_optimized_walk()
    assert result['success']

def test_task4_distance(ctrl):
    result = ctrl.task4_optimized_walk()
    assert result['distance'] > 0.8

def test_task4_height(ctrl):
    result = ctrl.task4_optimized_walk()
    assert result['height'] > 0.1

def test_task5_obstacle_navigation(ctrl):
    result = ctrl.task5_obstacle_navigation()
    assert result['success']

def test_task5_distance(ctrl):
    result = ctrl.task5_obstacle_navigation()
    assert result['distance'] > 0.5

def test_task6_turn_in_place(ctrl):
    result = ctrl.task6_turn_in_place()
    assert result['success']

def test_task6_turn_angle(ctrl):
    result = ctrl.task6_turn_in_place()
    assert result['turn_angle'] > 90

def test_task7_weight_transfer(ctrl):
    result = ctrl.task7_weight_transfer()
    assert result['success']

def test_task8_backward_walk(ctrl):
    result = ctrl.task8_backward_walk()
    assert result['success']

def test_task8_distance(ctrl):
    result = ctrl.task8_backward_walk()
    assert result['distance'] > 0.5

def test_task9_side_step(ctrl):
    result = ctrl.task9_side_step()
    assert result['success']

def test_task9_lateral(ctrl):
    result = ctrl.task9_side_step()
    assert result['lateral_distance'] > 0.1

# ===== Dexterity Tasks (T10-T20) =====

def test_task10_knee_pushup(ctrl):
    result = ctrl.task10_knee_pushup()
    assert result['success']

def test_task11_gait_transition(ctrl):
    result = ctrl.task11_gait_transition()
    assert result['success']

def test_task11_distance(ctrl):
    result = ctrl.task11_gait_transition()
    assert result['distance'] > 0.3

def test_task12_pivot_turn(ctrl):
    result = ctrl.task12_pivot_turn()
    assert result['success']

def test_task13_obstacle_crossing(ctrl):
    result = ctrl.task13_obstacle_crossing()
    assert result['success']

def test_task13_distance(ctrl):
    result = ctrl.task13_obstacle_crossing()
    assert result['distance'] > 0.4

def test_task14_lateral_precision(ctrl):
    result = ctrl.task14_lateral_precision()
    assert result['success']

def test_task15_complex_sequence(ctrl):
    result = ctrl.task15_complex_sequence()
    assert result['success']

def test_task16_foot_tapping(ctrl):
    result = ctrl.task16_precise_foot_tapping()
    assert result['success']

def test_task17_alternating(ctrl):
    result = ctrl.task17_alternating_leg_lifting()
    assert result['success']

def test_task18_undulation(ctrl):
    result = ctrl.task18_body_undulation()
    assert result['success']

def test_task19_diagonal(ctrl):
    result = ctrl.task19_diagonal_balance()
    assert result['success']

def test_task20_continuous(ctrl):
    result = ctrl.task20_continuous_locomotion()
    assert result['success']

def test_task20_distance(ctrl):
    result = ctrl.task20_continuous_locomotion()
    assert result['distance'] > 1.0

def test_task20_steps(ctrl):
    result = ctrl.task20_continuous_locomotion()
    assert result['steps'] >= 30

# ===== Integration Tests =====

def test_all_20_tasks(ctrl):
    """测试全部20个任务"""
    results = ctrl.run_all()
    passed = sum(1 for r in results.values() if r['success'])
    assert passed == 20, f"Only {passed}/20 tasks passed"

def test_zmp_computation(ctrl):
    """测试ZMP计算"""
    zmp = ctrl.compute_zmp_position()
    assert len(zmp) == 2
    assert np.all(np.isfinite(zmp))

def test_pd_control(ctrl):
    """测试PD控制"""
    ctrl.reset()
    target = ctrl.STAND_TARGET.copy()
    ctrl.pd_control(target)
    assert np.all(np.isfinite(ctrl.data.ctrl[:]))

def test_gait_generator(ctrl):
    """测试步态生成器"""
    ctrl.gait.reset()
    for _ in range(100):
        ctrl.gait.update(0.002)
    assert 0 <= ctrl.gait.phase < 1.0

def test_attitude_stabilizer(ctrl):
    """测试姿态稳定器"""
    ctrl.stabilizer.prev_roll = 0
    ctrl.stabilizer.prev_pitch = 0
    roll_corr, pitch_corr = ctrl.stabilizer.compute_correction(0.1, 0.05, 0.002)
    assert np.isfinite(roll_corr)
    assert np.isfinite(pitch_corr)

# ===== Performance Tests =====

def test_control_frequency(ctrl):
    """测试控制频率500Hz"""
    import time
    ctrl.reset()
    start = time.time()
    for _ in range(500):
        ctrl.pd_control(ctrl.STAND_TARGET)
        ctrl.step()
    elapsed = time.time() - start
    assert elapsed < 1.0, f"Control loop too slow: {elapsed:.2f}s for 500 steps"

def test_height_stability(ctrl):
    """测试高度稳定性"""
    ctrl.reset()
    heights = []
    for _ in range(500):
        ctrl.pd_control(ctrl.STAND_TARGET)
        ctrl.step()
        heights.append(ctrl.get_pos()[2])
    std = np.std(heights[-100:])
    assert std < 0.01, f"Height unstable: std={std:.4f}"
