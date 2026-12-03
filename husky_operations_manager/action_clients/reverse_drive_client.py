import math
import warnings

import tf2_geometry_msgs
import tf2_ros
from geometry_msgs.msg import PoseStamped, Quaternion, Twist, TwistStamped
from rclpy.duration import Duration
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.node import Node
from rclpy.time import Time

from husky_operations_manager.dataclass import DockInstanceConfig, ReverseDriveConfig
from husky_operations_manager.enum import ReverseDriveStatus

warnings.filterwarnings("ignore", category=SyntaxWarning,module="angles.*")

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    from angles import shortest_angular_distance

def _yaw_from_quaternion(q: Quaternion) -> float:
    # plain math, not tf_transformations: it imports transforms3d, which fails under NumPy 2 (navigation.py)
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return yaw


class ReverseDriveClient:
    """Drives robot in reverse to a staging pose using TF closed-loop feedback.

    Holds no dock identity between runs. The caller selects a dock per run via
    drive_to_staging(dock_name); the staging pose is computed at that point.
    """

    def __init__(self, node: Node, config: ReverseDriveConfig) -> None:
        self.node      = node
        self.config    = config
        self.logger    = RcutilsLogger(self.__class__.__name__)
        self.namespace = self.node.get_namespace().rstrip('/')

        self._status:       ReverseDriveStatus         = ReverseDriveStatus.IDLE
        self._done:         bool                       = False
        self._start_time:   float | None               = None
        self._active_dock:  DockInstanceConfig | None  = None
        self._staging_pose: PoseStamped | None         = None

        # Speed and tolerances directly from config
        self._lin_speed = config.v_linear_min
        self._ang_speed = config.v_angular_max
        self._lin_tol   = config.linear_tolerance
        self._ang_tol   = config.angular_tolerance
        # Decelerate within this distance of the staging pose so a slow control
        # tick cannot overshoot. Speed never drops below _min_speed_frac of
        # _lin_speed so the robot keeps creeping to the line.
        self._slowdown_radius = 0.5
        self._min_speed_frac  = 0.25

        # Timeout (node-clock seconds: the sim runs slower than wall time): the distance at full speed, doubled
        # for the slowdown near the line (speed falls to _min_speed_frac within _slowdown_radius), plus 5 s.
        # max() guards against a zero v_linear_min in config.
        self._timeout = (abs(config.staging_x_offset) / max(config.v_linear_min, 0.01)) * 2.0 + 5.0

        # TF
        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self.node)

        # Publishers
        self._cmd_vel_pub = self.node.create_publisher(
            TwistStamped, f'{self.namespace}/cmd_vel', 10
        )
        self._staging_pose_pub = self.node.create_publisher(
            PoseStamped, f'{self.namespace}/reverse_nav/staging_pose', 10
        )

        # Control timer — idles until drive_to_staging() is called
        self._control_timer = self.node.create_timer(
            1.0 / config.controller_frequency,
            self._control_loop
        )

        self.logger.info(
            f"ReverseDriveClient Started | "
            f"docks={list(config.dock_configs.keys())} | "
            f"speed={self._lin_speed} m/s | timeout={self._timeout:.1f}s"
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def drive_to_staging(self, dock_name: str) -> bool:
        if self._status == ReverseDriveStatus.REVERSING:
            self.logger.warning("drive_to_staging() ignored — already active")
            return False

        if self.config.dock_backwards:
            self.logger.error(
                "dock_backwards=True — reverse drive unsafe. "
                "Manual intervention required."
            )
            self._status = ReverseDriveStatus.ERROR
            return False

        dock = self.config.dock_configs.get(dock_name)
        if dock is None:
            self.logger.error(
                f"drive_to_staging() — unknown dock '{dock_name}' | "
                f"known={list(self.config.dock_configs.keys())}"
            )
            self._status = ReverseDriveStatus.ERROR
            return False

        self._active_dock  = dock
        self._staging_pose = self._compute_staging_pose(dock)
        self._done         = False
        self._start_time   = None
        self._status       = ReverseDriveStatus.REVERSING
        self.logger.info(f"Reverse drive started | dock='{dock_name}'")
        return True

    def cancel(self) -> None:
        if self._status != ReverseDriveStatus.REVERSING:
            return
        self._shutdown(success=False, msg="Reverse drive canceled")
        self._status = ReverseDriveStatus.CANCELED

    def get_status(self) -> ReverseDriveStatus:
        return self._status

    def is_active(self) -> bool:
        return self._status == ReverseDriveStatus.REVERSING

    def reset(self) -> None:
        self._status       = ReverseDriveStatus.IDLE
        self._done         = False
        self._start_time   = None
        self._active_dock  = None
        self._staging_pose = None
        self.logger.info("ReverseDriveClient reset to IDLE")

    # ------------------------------------------------------------------
    # Staging pose
    # ------------------------------------------------------------------

    def _compute_staging_pose(self, dock: DockInstanceConfig) -> PoseStamped:
        staging_x     = dock.pose.x + math.cos(dock.pose.theta) * self.config.staging_x_offset
        staging_y     = dock.pose.y + math.sin(dock.pose.theta) * self.config.staging_x_offset
        staging_theta = dock.pose.theta + self.config.staging_yaw_offset

        # Converting euler angle to Quaternion
        x, y, z, w = 0.0, 0.0, math.sin(staging_theta / 2.0), math.cos(staging_theta / 2.0)
        q = Quaternion()
        q.w, q.x, q.y, q.z = float(w), float(x), float(y), float(z)

        pose = PoseStamped()
        pose.header.frame_id  = dock.frame
        pose.header.stamp     = self.node.get_clock().now().to_msg()
        pose.pose.position.x  = staging_x
        pose.pose.position.y  = staging_y
        pose.pose.orientation = q

        self._staging_pose_pub.publish(pose)
        self.logger.info(
            f"Staging pose: ({staging_x:.3f}, {staging_y:.3f}, "
            f"{math.degrees(staging_theta):.1f}deg)"
        )
        return pose

    # ------------------------------------------------------------------
    # Control loop
    # ------------------------------------------------------------------

    def _now(self) -> float:
        """Node clock in seconds (sim time under use_sim_time), never the wall clock."""
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _control_loop(self) -> None:
        if self._status != ReverseDriveStatus.REVERSING or self._staging_pose is None:
            return

        self._staging_pose.header.stamp = self.node.get_clock().now().to_msg()
        self._staging_pose_pub.publish(self._staging_pose)

        robot_pose = self._get_robot_pose(self._staging_pose.header.frame_id)
        if robot_pose is None:
            return

        if self._start_time is None:
            self._start_time = self._now()
            self.logger.info(
                f"TF ready | start: ({robot_pose.pose.position.x:.3f}, "
                f"{robot_pose.pose.position.y:.3f})"
            )

        if self._now() - self._start_time >= self._timeout:
            self._shutdown(success=False, msg=f"Timeout after {self._timeout:.1f}s")
            return

        cmd = Twist()
        if self._compute_command(cmd, self._staging_pose, robot_pose):
            elapsed = self._now() - self._start_time
            self._shutdown(success=True, msg=f"Staging pose reached in {elapsed:.2f}s")
            return

        self._publish_cmd_vel(cmd)

    # ------------------------------------------------------------------
    # Navigation helpers
    # ------------------------------------------------------------------

    def _get_robot_pose(self, frame: str) -> PoseStamped | None:
        try:
            tf = self._tf_buffer.lookup_transform(
                frame,
                self.config.base_frame,
                Time(),
                timeout=Duration(seconds=0.2)
            )
            pose = PoseStamped()
            pose.header.frame_id  = frame
            pose.pose.position.x  = tf.transform.translation.x
            pose.pose.position.y  = tf.transform.translation.y
            pose.pose.orientation = tf.transform.rotation
            return pose
        except Exception as e:
            self.logger.warning(f"TF lookup failed: {e}", throttle_duration_sec=2.0)
            return None

    def _compute_command(
        self, cmd: Twist, target: PoseStamped, robot_pose: PoseStamped
    ) -> bool:
        """
        Compute reverse cmd_vel toward the staging pose. Returns True once the
        robot has reached OR passed the staging line along its own reverse axis.

        Progress is measured in the robot base frame: local_x is the staging pose
        ahead of the robot, so it starts negative (staging behind) and rises
        toward 0 as the robot reverses. Success at local_x >= -linear_tolerance —
        an overshoot (local_x > 0) still counts, so the robot can never fail by
        driving past the point and running away from it.
        """
        try:
            tf = self._tf_buffer.lookup_transform(
                self.config.base_frame,
                target.header.frame_id,
                Time(),
                timeout=Duration(seconds=0.1)
            )
        except Exception as e:
            self.logger.error(f"TF base_frame lookup failed: {e}")
            return False

        local_target = tf2_geometry_msgs.do_transform_pose(target.pose, tf)
        lx = local_target.position.x
        ly = local_target.position.y

        # Reached or passed the staging line — stop.
        if lx >= -self._lin_tol:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            return True

        remaining = -lx  # positive reverse distance still to travel
        speed = self._lin_speed * max(
            self._min_speed_frac, min(1.0, remaining / self._slowdown_radius)
        )

        heading_error = shortest_angular_distance(math.pi, math.atan2(ly, lx))

        cmd.linear.x  = -speed
        cmd.angular.z = max(-self._ang_speed,
                            min(self._ang_speed,
                                self._ang_speed * (heading_error / math.pi)))
        return False

    def _publish_cmd_vel(self, twist: Twist) -> None:
        msg = TwistStamped()
        msg.header.stamp    = self.node.get_clock().now().to_msg()
        msg.header.frame_id = self.config.base_frame
        msg.twist           = twist
        self.logger.debug(f"Sending msg: {msg}", throttle_duration_sec=1.0)
        self._cmd_vel_pub.publish(msg)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self, success: bool, msg: str) -> None:
        self._done   = True
        self._status = ReverseDriveStatus.DONE if success else ReverseDriveStatus.ERROR
        self._publish_cmd_vel(Twist())
        self.logger.info(msg) if success else self.logger.warning(msg)
