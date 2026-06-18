"""Aegis四足机器人 - 15任务单元测试"""
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from aegis_zmp import AegisZMPController

@pytest.fixture
def ctrl():
    return AegisZMPController()

# ===== 原始10个任务 =====

def test_task1_stable_stand(ctrl):
    result = ctrl.task1_stable_stand()
    assert result['success']

def test_task2_dynamic_crouch(ctrl):
    result = ctrl.task2_dynamic_crouch()
    assert result['success']

def test_task3_zmp_balance(ctrl):
    result = ctrl.task3_zmp_balance()
    assert result['success']

def test_task4_optimized_walk(ctrl):
    result = ctrl.task4_optimized_walk()
    assert result['success']
    assert result['distance'] > 0.5

def test_task5_obstacle_navigation(ctrl):
    result = ctrl.task5_obstacle_navigation()
    assert result['success']

def test_task6_turn_in_place(ctrl):
    result = ctrl.task6_turn_in_place()
    assert result['success']
    assert result['turn_angle'] > 20

def test_task7_weight_transfer(ctrl):
    result = ctrl.task7_weight_transfer()
    assert result['success']

def test_task8_backward_walk(ctrl):
    result = ctrl.task8_backward_walk()
    assert result['success']

def test_task9_side_step(ctrl):
    result = ctrl.task9_side_step()
    assert result['success']

def test_task10_knee_pushup(ctrl):
    result = ctrl.task10_knee_pushup()
    assert result['success']

# ===== 新增5个Dexterity任务 =====

def test_task11_gait_transition(ctrl):
    result = ctrl.task11_gait_transition()
    assert result['success']
    assert result['distance'] > 0.3

def test_task12_pivot_turn(ctrl):
    result = ctrl.task12_pivot_turn()
    assert result['success']
    assert result['precision'] > 40

def test_task13_obstacle_crossing(ctrl):
    result = ctrl.task13_obstacle_crossing()
    assert result['success']
    assert result['distance'] > 0.4

def test_task14_lateral_precision(ctrl):
    result = ctrl.task14_lateral_precision()
    assert result['success']

def test_task15_complex_sequence(ctrl):
    result = ctrl.task15_complex_sequence()
    assert result['success']
    assert result['total_distance'] > 0.3

def test_all_15_tasks(ctrl):
    """测试全部15个任务"""
    results = ctrl.run_all()
    passed = sum(1 for r in results.values() if r['success'])
    assert passed == 15, f"Only {passed}/15 tasks passed"
