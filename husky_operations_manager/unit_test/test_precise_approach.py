"""Precise final approach to harvest stops: Nav2 ends short of the stop, the docking server's precise-stop dock
drives the rest (action_clients/precise_approach.py)."""
import importlib.util
import math
import os
import tempfile
from unittest.mock import MagicMock

import yaml
from geometry_msgs.msg import PoseStamped
from status_interfaces.msg import SubTask, Task, WayPoint

from husky_operations_manager.action_clients.navigation import pull_back_final_pose
from husky_operations_manager.enum import NavigationStatus, RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager


def pose(x, y, deg):
    p = PoseStamped()
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(math.radians(deg) / 2), math.cos(math.radians(deg) / 2)
    return p


# --- pull_back_final_pose ------------------------------------------------------------------------------------

def test_pull_back_along_the_final_heading():
    poses = [pose(0, 0, 0), pose(2.0, 1.0, 90)]
    assert pull_back_final_pose(poses, 0.4) == 0.4
    assert math.isclose(poses[-1].pose.position.x, 2.0, abs_tol=1e-9)
    assert math.isclose(poses[-1].pose.position.y, 0.6, abs_tol=1e-9)


def test_pull_back_stops_short_of_the_previous_pose():
    poses = [pose(0, 0, 0), pose(0.3, 0, 0)]  # 0.3 m leg: 0.2 m pull-back leaves 0.1 m clearance
    assert math.isclose(pull_back_final_pose(poses, 0.4), 0.2)
    assert math.isclose(poses[-1].pose.position.x, 0.1)


def test_full_pull_back_from_the_side():
    # off the charger (north) onto a row heading east: along the heading the leg is -0.09 m, but the robot isn't on
    # the approach line, so the staging point goes the full distance back
    poses = [pose(0.022, 1.509, 90), pose(-0.069, -1.051, 0)]
    assert math.isclose(pull_back_final_pose(poses, 0.4), 0.4)
    assert math.isclose(poses[-1].pose.position.x, -0.469, abs_tol=1e-9)
    assert math.isclose(poses[-1].pose.position.y, -1.051, abs_tol=1e-9)


def test_on_the_line_from_ahead_no_staging_point():
    poses = [pose(1.0, 0.05, 180), pose(0.5, 0.0, 0)]  # past the stop on its line: no room behind it
    assert pull_back_final_pose(poses, 0.4) == 0.0


def test_no_staging_point_on_a_too_short_leg():
    poses = [pose(0, 0, 0), pose(0.15, 0, 0)]
    assert pull_back_final_pose(poses, 0.4) == 0.0
    assert poses[-1].pose.position.x == 0.15
    assert pull_back_final_pose([pose(1, 1, 0)], 0.4) == 0.0  # a single pose: nothing to measure against


# --- executor decisions ---------------------------------------------------------------------------------------

def node(enabled=True, task_type=Task.HARVESTING_TASK, robot=(0.0, 0.0, 0.0), stop=(2.0, 0.0, 0.0)):
    n = object.__new__(HuskyOperationsManager)  # no ROS node: only the precise-approach logic is under test
    n.get_logger = MagicMock()
    n.precise_enabled, n.precise_staging_distance = enabled, 0.4
    n.precise_dock_staging = False
    n.precise_direct_max_distance, n.precise_direct_max_lateral, n.precise_direct_max_heading = 1.0, 0.25, 0.5
    n.precise_accept_distance, n.precise_accept_heading = 0.10, math.radians(6.0)
    n.current_task = Task(task_type=task_type, target_node_id=7)
    n.current_sub_task = SubTask(type=SubTask.MOVING, data=[WayPoint(node_id=3, x=0.0, y=0.0, theta=0.0),
                                                           WayPoint(node_id=7, x=stop[0], y=stop[1], theta=stop[2])])
    n.pose_status = pose(robot[0], robot[1], math.degrees(robot[2]))
    n.current_node_id, n._precise_node_id = 3, None
    n.precise = MagicMock()
    n.precise.send.return_value = True
    n.statuses = []
    n._transition_status = n.statuses.append
    n._fail_current_task = MagicMock()
    return n


def test_harvest_moves_only():
    assert node()._precise_target() == (2.0, 0.0, 0.0, 7)
    assert node()._precise_pullback() == 0.4
    assert node(enabled=False)._precise_target() is None
    assert node(task_type=Task.CHARGING_TASK)._precise_pullback() == 0.0


def test_direct_approach_only_when_just_ahead_and_aligned():
    n = node(robot=(1.2, 0.05, 0.1))
    assert n._precise_direct_ok(n._precise_target())
    for robot in ((0.5, 0.0, 0.0),        # 1.5 m away: Nav2 first
                  (2.3, 0.0, 0.0),        # past the stop
                  (1.5, 0.4, 0.0),        # off its line
                  (1.5, 0.0, 1.2)):       # facing elsewhere
        n = node(robot=robot)
        assert not n._precise_direct_ok(n._precise_target()), robot


def test_navigation_success_starts_the_approach():
    n = node(robot=(1.6, 0.0, 0.0))
    n._arrived()
    n.precise.send.assert_called_once_with(2.0, 0.0, 0.0)
    assert n.statuses == [RobotStatusEnum.MOVING] and n._precise_node_id == 7


def test_without_the_docking_server_harvest_where_nav2_stopped():
    n = node()
    n.precise.send.return_value = False
    n._arrived()
    assert n.statuses == [RobotStatusEnum.DESTINATION_REACHED]
    n = node(task_type=Task.UNLOADING_TASK)
    n._arrived()
    assert n.statuses == [RobotStatusEnum.DESTINATION_REACHED] and not n.precise.send.called


def finish(status, robot):
    n = node(robot=robot)
    n._precise_node_id = 7
    n.precise.status, n.precise.target, n.precise.error_code = status, (2.0, 0.0, 0.0), 905
    n._handle_precise_approach(MagicMock())
    return n


def test_result_handling():
    # the stop's tolerance: 10 cm and 6 deg, whatever the approach reported (2026-12-03)
    n = finish(NavigationStatus.SUCCEEDED, (1.991, 0.0, 0.0))
    assert n.statuses == [RobotStatusEnum.DESTINATION_REACHED] and n.current_node_id == 7
    n = finish(NavigationStatus.SUCCEEDED, (1.88, 0.0, 0.0))  # "done" 12 cm short: the task fails
    assert n.statuses == [] and n._fail_current_task.call_args[0][0] == 'nav'
    n = finish(NavigationStatus.SUCCEEDED, (1.995, 0.0, math.radians(11)))  # on the spot, 11 deg turned: fails
    assert n.statuses == [] and n._fail_current_task.called
    n = finish(NavigationStatus.ABORTED, (1.95, 0.0, 0.0))  # failed, but 5 cm off: harvest here
    assert n.statuses == [RobotStatusEnum.DESTINATION_REACHED] and not n._fail_current_task.called
    n = finish(NavigationStatus.ABORTED, (1.85, 0.05, 0.0))  # 16 cm away (accepted at the old 25 cm): fails
    assert n.statuses == [] and n._fail_current_task.call_args[0][0] == 'nav'
    n = finish(NavigationStatus.ACTIVE, (1.8, 0.0, 0.0))
    assert n.statuses == [RobotStatusEnum.MOVING] and not n.precise.reset.called


def start_moving(robot):
    n = node(robot=robot)
    n.current_status = RobotStatusEnum.START_MOVING
    n._dwell_deadlines = {}
    n._arm_stow_gate = lambda: True
    n.navigation = MagicMock()
    n.navigation.is_navigation_active.return_value = False
    n._fail_current_task = MagicMock()
    n._subtask_moving()
    return n


def test_already_on_the_stop_no_move():
    n = start_moving((2.02, 0.004, math.radians(3)))  # 2 cm past, restarted there: no move
    assert n.statuses == [RobotStatusEnum.DESTINATION_REACHED] and n.current_node_id == 7
    assert not n.navigation.send_goal.called and not n.precise.send.called


def test_beside_the_stop_gives_up_instead_of_turning_round():
    # 15 cm past the stop: the approach can't go back and Nav2's point 0.4 m before it is behind the robot (the
    # a300 turned round in the plants to reach it, 2026-12-03): the task fails, nothing moves
    n = start_moving((2.15, 0.0, 0.0))
    assert n._fail_current_task.call_args[0][0] == 'nav'
    assert not n.navigation.send_goal.called and not n.precise.send.called and n.statuses == []


# --- launch: on when the docking server has the dock type -------------------------------------------------------

def translate(ds, harvest=None):
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'launch', 'husky_operations_manager_launch.py')
    spec = importlib.util.spec_from_file_location('hom_launch', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = {'docking_server': {'ros__parameters': ds}}
    if harvest is not None:
        data['harvest_approach_server'] = {'ros__parameters': harvest}
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        yaml.safe_dump(data, f)
    try:
        return mod._translate_docking_params(f.name)
    finally:
        os.unlink(f.name)


def test_launch_switches_it_on_with_the_harvest_approach_server():
    base = {'docks': ['c'], 'c': {'type': 'charging', 'frame': 'map', 'pose': [0, 0, 0]},
            'dock_plugins': ['charging'], 'charging': {'staging_x_offset': -0.8}}
    on = translate(base, {'dock_plugins': ['precise_stop'], 'precise_stop': {'staging_x_offset': -0.4}})
    assert on['precise_approach.enabled'] and on['precise_approach.staging_distance'] == 0.4
    assert on['motion.staging_x_offset'] == -0.8  # the charger's, from docking_server
    assert translate(base)['precise_approach.enabled'] is False
    assert translate(base, {'dock_plugins': ['other']})['precise_approach.enabled'] is False
