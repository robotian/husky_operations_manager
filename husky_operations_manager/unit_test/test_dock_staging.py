"""precise_approach.dock_staging: a charging / unloading task lines the robot up on its dock's staging pose with the
precise approach (a dock beside the robot needs a straight last metre), also when its move is a no-move."""
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from status_interfaces.msg import DockGoal, SubTask, Task, WayPoint

from husky_operations_manager.enum import RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager

DOCK = SimpleNamespace(pose=SimpleNamespace(x=0.9036, y=1.4406, theta=1.5769), frame='map', type='wiferion_charging_dock')


def task(start_node=3, nodes=(3, 8)):
    move = SubTask(type=SubTask.MOVING, data=[WayPoint(node_id=n, x=0.0, y=0.0, theta=0.0) for n in nodes])
    dock = SubTask(type=SubTask.DOCKING, dock_goal=DockGoal(use_dock_id=True, dock_id='wiferion_charger'))
    return Task(task_id=30, task_type=Task.CHARGING_TASK, target_node_id=8, sub_tasks=[move, dock, SubTask(type=SubTask.CHARGING)])


def node(enabled=True):
    n = object.__new__(HuskyOperationsManager)  # no ROS node
    n.get_logger = MagicMock()
    n.precise_enabled = True
    n.precise_dock_staging = enabled
    n.motion_config = SimpleNamespace(staging_x_offset=-1.5, staging_yaw_offset=0.0,
                                      dock_configs={'wiferion_charger': DOCK})
    n.current_task = task()
    n.current_sub_task = n.current_task.sub_tasks[0]
    n._last_docked_id = None
    n._dock_for_charging = 'wiferion_charger'
    return n


def test_staging_pose_from_the_dock():
    x, y, th, node_id = node()._dock_staging_target()
    assert (x, y) == pytest.approx((0.9036 + 1.5 * math.sin(1.5769 - math.pi / 2), 1.4406 - 1.5 * math.sin(1.5769)),
                                   abs=1e-3)  # (0.913, -0.059): 1.5 m straight back
    assert th == pytest.approx(1.5769) and node_id == 8


def test_precise_target_of_a_dock_task_is_its_staging_pose():
    n = node()
    assert n._precise_target()[:2] == pytest.approx(n._dock_staging_target()[:2])


def test_off_by_default():
    n = node(enabled=False)
    assert n._dock_staging_target() is None and n._precise_target() is None


def test_no_move_lines_up_with_the_precise_approach():
    n = node()
    n.current_task = task(nodes=(3, 3))  # a no-move: the start node twice
    n.current_sub_task = n.current_task.sub_tasks[0]
    n.current_status = RobotStatusEnum.START_MOVING
    n.current_node_id = 3
    n._dwell_deadlines = {}
    n._arm_stow_gate = lambda: True
    n._start_precise_approach = MagicMock(return_value=True)
    n._transition_status = MagicMock()
    n._subtask_moving()
    assert n._start_precise_approach.called
    assert n._start_precise_approach.call_args[0][0][:2] == pytest.approx((0.913, -0.0594), abs=1e-3)
    assert not n._transition_status.called  # not DESTINATION_REACHED: the approach runs first


def test_dock_found_while_the_docking_subtask_is_not_sent_yet():
    n = node()
    n.current_task = Task(task_id=30, task_type=Task.CHARGING_TASK, target_node_id=8,
                          sub_tasks=[task().sub_tasks[0]])  # the server sends the subtasks one at a time
    assert n._dock_staging_target()[:2] == pytest.approx((0.913, -0.0594), abs=1e-3)
