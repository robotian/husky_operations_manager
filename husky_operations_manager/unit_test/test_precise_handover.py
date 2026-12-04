"""Harvest move hand-over: while Nav2 drives, the precise approach takes over as soon as the stop is just ahead
(_precise_direct_ok); Nav2 is cancelled and its CANCELED result starts the approach (_arrived)."""
from unittest.mock import MagicMock

from husky_operations_manager.enum import NavigationStatus, RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager

STOP = (0.135, -0.673, -0.01, 1)  # lab plant 1's a300 stop


def node(nav_status, pose):
    n = object.__new__(HuskyOperationsManager)  # no ROS node: only the navigation monitor is under test
    n.get_logger = MagicMock()
    n.navigation = MagicMock()
    n.navigation.get_navigation_status.return_value = nav_status
    n.navigation.get_current_status.return_value = None
    n.current_task = MagicMock(description='Harvest Job b1_1', target_node_id=1)
    n.current_node_id = 8
    n.navigation_retry_count = 0
    n.navigation_max_retries = 2
    n.precise_direct_max_distance, n.precise_direct_max_lateral, n.precise_direct_max_heading = 1.0, 0.25, 0.5
    n._precise_handover = False
    n._precise_target = lambda: STOP
    n._robot_pose_2d = lambda: pose
    n._arrived = MagicMock()
    n._handle_navigation_retry = MagicMock()
    n.current_status = RobotStatusEnum.MOVING
    n._transition_status = lambda s: setattr(n, 'current_status', s)
    return n


def test_stuck_short_of_the_staging_point_hands_over():
    n = node(NavigationStatus.ACTIVE, (-0.234, -0.549, -0.012))  # where the a300 crept for minutes (2026-12-03)
    n._handle_navigation(MagicMock())
    assert n.navigation.cancel_goal.called and n._precise_handover
    n.navigation.get_navigation_status.return_value = NavigationStatus.CANCELED
    n._handle_navigation(MagicMock())
    assert n._arrived.called and not n._precise_handover
    assert not n._handle_navigation_retry.called


def test_far_away_nav2_keeps_driving():
    n = node(NavigationStatus.ACTIVE, (-1.2, -0.67, 0.0))  # the lane entry, 1.3 m before the stop
    n._handle_navigation(MagicMock())
    assert not n.navigation.cancel_goal.called and not n._precise_handover


def test_facing_away_keeps_driving():
    n = node(NavigationStatus.ACTIVE, (-0.2, -0.67, 3.1))  # right place, wrong way round
    n._handle_navigation(MagicMock())
    assert not n.navigation.cancel_goal.called


def test_abort_during_hand_over_still_starts_the_approach():
    n = node(NavigationStatus.ABORTED, (-0.234, -0.549, 0.0))
    n._precise_handover = True
    n._handle_navigation(MagicMock())
    assert n._arrived.called and not n._handle_navigation_retry.called
