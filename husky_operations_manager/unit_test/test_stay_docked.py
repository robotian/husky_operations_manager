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
