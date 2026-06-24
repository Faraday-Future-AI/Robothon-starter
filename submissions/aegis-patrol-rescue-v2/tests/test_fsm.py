"""Unit tests for the 6-state FSM transition table."""
from src.fsm import FSM, SensorReading, State


def test_patrol_to_scan_when_ball_within_scan_radius():
    fsm = FSM()
    fsm.step(SensorReading(ball_distance=1.0))
    assert fsm.state == State.SCAN


def test_scan_to_detect_when_ball_within_detect_radius():
    fsm = FSM()
    fsm.state = State.SCAN
    fsm.step(SensorReading(ball_distance=0.6))
    assert fsm.state == State.DETECT


def test_detect_to_assess_only_when_close_and_aligned():
    fsm = FSM()
    fsm.state = State.DETECT
    # not close, not aligned
    fsm.step(SensorReading(ball_distance=0.6, ball_bearing=0.5))
    assert fsm.state == State.DETECT
    # close AND aligned
    fsm.step(SensorReading(ball_distance=0.3, ball_close=True, ball_bearing=0.1))
    assert fsm.state == State.ASSESS


def test_assess_to_respond_at_response_boundary():
    fsm = FSM()
    fsm.state = State.ASSESS
    fsm.step(SensorReading(ball_distance=0.25))
    assert fsm.state == State.RESPOND


def test_respond_to_report_at_report_radius():
    fsm = FSM()
    fsm.state = State.RESPOND
    fsm.step(SensorReading(ball_distance=0.10, t=15.5))
    assert fsm.state == State.REPORT
    assert fsm.report_time == 15.5


def test_report_is_terminal():
    fsm = FSM()
    fsm.state = State.REPORT
    fsm.step(SensorReading(ball_distance=0.5, ball_in_sight=True))
    assert fsm.state == State.REPORT


def test_no_transition_when_ball_far():
    fsm = FSM()
    fsm.step(SensorReading(ball_distance=5.0, ball_in_sight=False))
    assert fsm.state == State.PATROL
    assert fsm.transitions == []


def test_full_flow_patrol_to_report():
    fsm = FSM()
    readings = [
        SensorReading(ball_distance=5.0, t=0.0),   # PATROL
        SensorReading(ball_distance=1.2, t=1.0),   # SCAN
        SensorReading(ball_distance=0.6, t=2.0),   # DETECT
        SensorReading(ball_distance=0.35, ball_close=True, ball_bearing=0.0, t=3.0),  # ASSESS
        SensorReading(ball_distance=0.25, t=4.0),  # RESPOND
        SensorReading(ball_distance=0.10, t=5.0),  # REPORT
    ]
    for r in readings:
        fsm.step(r)
    assert fsm.state == State.REPORT
    assert len(fsm.transitions) == 5
    assert fsm.is_terminal
