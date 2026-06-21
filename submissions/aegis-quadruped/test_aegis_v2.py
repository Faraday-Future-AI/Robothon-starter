"""
Aegis四足机器人 - 单元测试
测试所有20个任务
"""
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from aegis_zmp import AegisZMPController

@pytest.fixture
def ctrl():
    return AegisZMPController()

# ===== Balance Tasks (T1-T3) =====

def test_task1_zmp_stand(ctrl):
    result = ctrl.task1_zmp_stand()
    assert result['success']

def test_task2_crouch(ctrl):
    result = ctrl.task2_crouch()
    assert result['success']

def test_task3_zmp_balance(ctrl):
    result = ctrl.task3_zmp_balance()
    assert result['success']

# ===== Locomotion Tasks (T4-T9) =====

def test_task4_optimized_walk(ctrl):
    result = ctrl.task4_optimized_walk()
    assert result['success']
    assert result['distance'] > 0.5

def test_task5_obstacle_navigation(ctrl):
    result = ctrl.task5_obstacle_navigation()
    assert result['success']

def test_task6_turn(ctrl):
    result = ctrl.task6_turn()
    assert result['success']
    assert result['turn_angle'] > 20

def test_task7_weight_transfer(ctrl):
    result = ctrl.task7_weight_transfer()
    assert result['success']

def test_task8_backward(ctrl):
    result = ctrl.task8_backward()
    assert result['success']

def test_task9_sidestep(ctrl):
    result = ctrl.task9_sidestep()
    assert result['success']

# ===== Dexterity Tasks (T10-T20) =====

def test_task10_pushup(ctrl):
    result = ctrl.task10_pushup()
    assert result['success']

def test_task11_gait_transition(ctrl):
    result = ctrl.task11_gait_transition()
    assert result['success']

def test_task12_pivot_turn(ctrl):
    result = ctrl.task12_pivot_turn()
    assert result['success']

def test_task13_obstacle_crossing(ctrl):
    result = ctrl.task13_obstacle_crossing()
    assert result['success']

def test_task14_lateral_precision(ctrl):
    result = ctrl.task14_lateral_precision()
    assert result['success']

def test_task15_complex_sequence(ctrl):
    result = ctrl.task15_complex_sequence()
    assert result['success']

def test_task16_foot_tap(ctrl):
    result = ctrl.task16_foot_tap()
    assert result['success']

def test_task17_alternating(ctrl):
    result = ctrl.task17_alternating()
    assert result['success']

def test_task18_undulation(ctrl):
    result = ctrl.task18_undulation()
    assert result['success']

def test_task19_diagonal(ctrl):
    result = ctrl.task19_diagonal()
    assert result['success']

def test_task20_continuous(ctrl):
    result = ctrl.task20_continuous()
    assert result['success']

def test_all_20_tasks(ctrl):
    """测试全部20个任务"""
    results = ctrl.run_all()
    passed = sum(1 for r in results.values() if r['success'])
    assert passed == 20, f"Only {passed}/20 tasks passed"
