"""
Precise final approach to a harvest stop: Nav2's docking server drives the last few decimetres to the stop pose.

NavigateThroughPoses stops 10-20 cm from a goal on a skid-steer robot (goal tolerance used up, ~5 cm of coasting,
~7 cm of drift in the final turn in place: j100_0921 in the mocap lab, 2026-12-02). The docking server's graceful
controller instead drives straight at the pose from a short way back and stops within its dock plugin's
docking_threshold. The dock is a "fake" one: the `precise_stop` dock type (opennav_docking::SimpleNonChargingDock
without external detection) at the stop pose given in the goal, approached from where the robot is
(navigate_to_staging_pose false). Measured the same way: 0.7-3.6 cm, heading 1-7 deg.

The server is harvest_approach_server (mtu32_bringup config/<platform>/nav2.yaml), a docking server of its own whose
action is renamed precise_dock_robot: its cmd_vel goes through the collision monitor and its controller checks for
collisions up to the stop, unlike the charger's docking server (which must reach the charger).
"""
import math

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import DockRobot
from rclpy.action import ActionClient
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.node import Node

from husky_operations_manager.enum import NavigationStatus


class PreciseApproachClient:
    """dock_robot goals of the precise-stop dock type at an explicit pose; status as NavigationStatus."""

    def __init__(self, node: Node, dock_type: str = 'precise_stop', action: str = 'precise_dock_robot'):
        self.node = node
        self.logger = RcutilsLogger(self.__class__.__name__)
        self.namespace = self.node.get_namespace().rstrip('/')
        self.dock_type = dock_type
        self.status = NavigationStatus.IDLE
        self.error_code = 0
        self.target: tuple[float, float, float] | None = None  # (x, y, theta) in map
        self._goal_handle = None
        self._send_future = None
        self.action = action
        self.client = ActionClient(self.node, DockRobot, f'{self.namespace}/{action}')

    def is_active(self) -> bool:
        return self.status in (NavigationStatus.SENDING, NavigationStatus.ACCEPTED, NavigationStatus.ACTIVE)

    def send(self, x: float, y: float, theta: float, timeout_s: float = 5.0) -> bool:
        """Start the approach to (x, y, theta) in map. False if the docking server isn't there."""
        if self.is_active():
            self.logger.warning('Precise approach already running: not sending another')
            return False
        if not self.client.wait_for_server(timeout_sec=timeout_s):
            self.logger.error(f'{self.action} action server not available for the precise approach')
            self.status = NavigationStatus.ERROR
            return False
        goal = DockRobot.Goal()
        goal.use_dock_id = False
        goal.dock_type = self.dock_type
        goal.navigate_to_staging_pose = False
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.node.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(theta / 2.0), math.cos(theta / 2.0)
        goal.dock_pose = pose
        self.target = (float(x), float(y), float(theta))
        self.error_code = 0
        self.status = NavigationStatus.SENDING
        self._goal_handle = None
        self.logger.info(f'Precise approach to ({x:.3f}, {y:.3f}) theta {theta:.3f} ({self.dock_type})')
        future = self.client.send_goal_async(goal)
        self._send_future = future
        future.add_done_callback(self._goal_response_callback)
        return True

    def cancel(self) -> bool:
        if not self.is_active():
            return False
        if self._goal_handle is not None:
            self._goal_handle.cancel_goal_async()
        else:
            self._send_future = None  # a late acceptance is cancelled in _goal_response_callback
        self.status = NavigationStatus.CANCELED
        return True

    def reset(self) -> None:
        self.status = NavigationStatus.IDLE
        self.error_code = 0
        self.target = None
        self._goal_handle = None
        self._send_future = None

    def _goal_response_callback(self, future) -> None:
        handle = future.result()
        if future is not self._send_future:
            # cancelled (or reset) before the server answered: don't let the goal run on
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            self.logger.error('Precise approach goal rejected')
            self.status = NavigationStatus.ERROR
            return
        self._goal_handle = handle
        self.status = NavigationStatus.ACTIVE
        handle.get_result_async().add_done_callback(self._result_callback)

    def _result_callback(self, future) -> None:
        if self.status == NavigationStatus.IDLE:
            return  # reset meanwhile
        res = future.result()
        self.error_code = int(getattr(res.result, 'error_code', 0)) if res else -1
        if res and res.status == GoalStatus.STATUS_SUCCEEDED:
            self.status = NavigationStatus.SUCCEEDED
        elif res and res.status == GoalStatus.STATUS_CANCELED:
            self.status = NavigationStatus.CANCELED
        else:
            self.logger.warning(f'Precise approach failed (error code {self.error_code})')
            self.status = NavigationStatus.ABORTED
