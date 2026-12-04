"""RobotStatus.task once a task is over: empty (or the dock the robot is parked on), not the last subtask's text."""
from unittest.mock import MagicMock

from status_interfaces.msg import SubTask, Task

from husky_operations_manager.enum import RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager


def node(status, last_handled, parked=None):
    n = object.__new__(HuskyOperationsManager)  # no ROS node
    n.current_task = Task(task_id=7, task_type=Task.CHARGING_TASK, description='Charging Job -> node 8')
    n.current_sub_task = SubTask(type=SubTask.CHARGING, description='Charge at charging station')
    n.current_status, n.last_handled_task_id, n.parked_dock = status, last_handled, parked
    n._on_a_dock = MagicMock(return_value=None)
    return n


def label(n):
    # the lines of timer_callback that fill RobotStatus.task
    task = n.current_sub_task.description if n.current_sub_task else n.current_task.description
    if n.current_status in (RobotStatusEnum.IDLE, RobotStatusEnum.JOB_DONE) and n._task_is_over():
        task = n._idle_task_label()
    return task


def test_finished_task_is_not_shown():
    assert label(node(RobotStatusEnum.IDLE, 7)) == ''


def test_parked_robot_says_where():
    assert label(node(RobotStatusEnum.JOB_DONE, 7, 'wiferion_charger')) == 'Parked on wiferion_charger'


def test_running_and_waiting_tasks_keep_their_text():
    assert label(node(RobotStatusEnum.CHARGING, 7)) == 'Charge at charging station'
    assert label(node(RobotStatusEnum.IDLE, 6)) == 'Charge at charging station'  # task 7 has not started yet


def test_docked_by_hand_is_parked_too():
    n = node(RobotStatusEnum.IDLE, 7)
    n._on_a_dock = MagicMock(return_value='jackal_charger')  # by its pose
    assert label(n) == 'Parked on jackal_charger'


def test_no_pose_yet_is_not_parked():
    n = node(RobotStatusEnum.IDLE, 7)
    n._on_a_dock = MagicMock(side_effect=AttributeError('pose_status'))
    assert label(n) == ''
