"""A parking charge (CHARGING data_str stay_docked, sent when no work follows it): once charged the robot stays on the
dock (JOB_DONE, no undock); the next task undocks it first through the startup undock path."""
import json
from unittest.mock import MagicMock

from status_interfaces.msg import SubTask, Task

from husky_operations_manager.enum import RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager


def node(data_str):
    n = object.__new__(HuskyOperationsManager)  # no ROS node: only the charging / task steps are under test
    n.get_logger = MagicMock()
    n.current_status = RobotStatusEnum.DONE_CHARGING
    n.current_sub_task = SubTask(type=SubTask.CHARGING, data_str=data_str)
    n.current_task = Task(task_id=7, task_type=Task.CHARGING_TASK)
    n.battery_status = MagicMock(percentage=0.9)
    n.battery_full_threshold = 92.0
    n._normalize_battery = lambda p: p * 100.0
    n._resolve_task_dock_name = lambda task_type: 'wiferion_charger'
    n._subtask_undocking = MagicMock()
    n.parked_dock = None
    n.active_dock_name = None
    n.is_at_docking_station = False
    n.startup_undock_complete = True
    n._startup_undock_attempts = 3
    n._startup_undock_failed = True
    n.statuses = []

    def transition(status):
        n.statuses.append(status)
        n.current_status = status
    n._transition_status = transition
    return n


def test_parking_charge_stays_on_the_dock():
    n = node(json.dumps({'charge_to': 80.0, 'stay_docked': True}))
    n._subtask_charging()
    assert n.statuses == [RobotStatusEnum.JOB_DONE]
    assert n.parked_dock == 'wiferion_charger'
    assert not n._subtask_undocking.called


def test_ordinary_charge_undocks():
    n = node(json.dumps({'charge_to': 80.0}))
    n._subtask_charging()
    assert n.statuses == [RobotStatusEnum.START_UNDOCKING]
    assert n._subtask_undocking.called
    assert n.parked_dock is None


def test_next_task_undocks_first():
    n = node('')
    n.parked_dock = 'wiferion_charger'
    n.current_status = RobotStatusEnum.JOB_DONE
    n._park_undock_before_task(8)
    assert not n.startup_undock_complete  # the startup undock runs before the task (timer_callback)
    assert n.active_dock_name == 'wiferion_charger' and n.is_at_docking_station
    assert n.parked_dock is None
    assert n._startup_undock_attempts == 0 and not n._startup_undock_failed
    assert n.statuses == [RobotStatusEnum.IDLE]


# --- on a dock without having docked there itself (a manual dock_robot goal): found by the pose -----------------

def posed(x, y, deg):
    from types import SimpleNamespace
    import math as m
    n = object.__new__(HuskyOperationsManager)
    n.get_logger = MagicMock()
    dock = SimpleNamespace(pose=SimpleNamespace(x=0.9036, y=1.4406, theta=1.5769), frame='map', type='wiferion_charging_dock')
    n.motion_config = SimpleNamespace(staging_x_offset=-1.5, staging_yaw_offset=0.0, dock_configs={'wiferion_charger': dock})
    n.startup_dock_x_tol, n.startup_dock_lat_tol, n.startup_dock_yaw_tol = 0.3, 0.3, 0.5
    q = SimpleNamespace(x=0.0, y=0.0, z=m.sin(m.radians(deg) / 2), w=m.cos(m.radians(deg) / 2))
    n.pose_status = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y), orientation=q))
    return n


def test_on_the_pad_is_on_the_dock():
    assert posed(0.895, 1.434, 90.4)._on_a_dock() == 'wiferion_charger'  # after the manual docking, 2026-12-03


def test_at_the_staging_point_is_not():
    assert posed(0.913, -0.059, 90.3)._on_a_dock() is None


def test_at_a_plant_stop_is_not():
    assert posed(0.135, -0.673, -0.6)._on_a_dock() is None


def test_turned_round_on_the_pad_is_not():
    assert posed(0.895, 1.434, -90.0)._on_a_dock() is None
