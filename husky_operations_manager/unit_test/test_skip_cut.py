"""harvest.skip_cut: at a harvest stop the arm goes to READY and back, but no cut goal is sent."""
from unittest.mock import MagicMock

from husky_operations_manager.enum import RobotStatusEnum
from husky_operations_manager.husky_operations_manager import HuskyOperationsManager


def node(skip):
    n = object.__new__(HuskyOperationsManager)  # no ROS node: only the harvest subtask's step is under test
    n.get_logger = MagicMock()
    n.harvest_skip_cut = skip
    n.current_status = RobotStatusEnum.START_HARVESTING
    n.current_sub_task = MagicMock()
    n.arm_harvest_timeout = 900.0
    n.arm_ready_pending = n.arm_stow_pending = False
    n.last_confirmed_arm_command = 'GO READY'
    n.manipulator_client = MagicMock()
    n.manipulator_client.get_status.return_value = RobotStatusEnum.IDLE
    n.manipulator_client.send_harvesting_goal.return_value = True
    n._arm_send_ready = lambda: True
    n._arm_goal_watch = MagicMock()
    n.statuses = []

    def transition(status):
        n.statuses.append(status)
        n.current_status = status
    n._transition_status = transition
    return n


def test_skip_cut_goes_straight_to_done():
    n = node(True)
    n._subtask_harvesting()
    assert n.statuses == [RobotStatusEnum.DONE_HARVESTING]
    assert not n.manipulator_client.send_harvesting_goal.called


def test_cut_sent_by_default():
    n = node(False)
    n._subtask_harvesting()
    assert n.statuses == [RobotStatusEnum.HARVESTING]
    assert n.manipulator_client.send_harvesting_goal.called
