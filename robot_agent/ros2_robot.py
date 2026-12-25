"""ROS2 / Nav2 backend (e.g. TurtleBot3 in Gazebo, or a real Nav2 robot).

Same RobotInterface as the 2D sim, so the agent, tools and evals run unchanged.
Requires a sourced ROS2 environment (Humble or newer) with Nav2 running:
  - action  navigate_to_pose  (via nav2_simple_commander.BasicNavigator)
  - topics  /amcl_pose (PoseWithCovarianceStamped), /scan (LaserScan),
            optional /battery_state (BatteryState)
Named locations and restricted zones come from a YAML file (see config/ros2_map.yaml).
"""
from __future__ import annotations

import math
import time
from collections import deque

import yaml

from .robot_interface import NavResult, Pose, RobotInterface, RobotState, ScanResult

SECTORS = {"front": 0, "front_left": 45, "left": 90, "back_left": 135,
           "back": 180, "back_right": 225, "right": 270, "front_right": 315}


class Ros2Robot(RobotInterface):
    def __init__(self, config_path: str, nav_timeout_s: float = 120.0):
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav2_simple_commander.robot_navigator import BasicNavigator
        from sensor_msgs.msg import BatteryState, LaserScan

        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.frame = cfg.get("frame_id", "map")
        self.locations = {k: Pose(float(v["x"]), float(v["y"]), float(v.get("theta", 0.0)))
                          for k, v in cfg["locations"].items()}
        self.zones = {k: tuple(map(float, v)) for k, v in (cfg.get("restricted_zones") or {}).items()}
        self.bounds = tuple(map(float, cfg["bounds"])) if cfg.get("bounds") else None
        self.nav_timeout_s = nav_timeout_s

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self.nav = BasicNavigator()
        self.node = rclpy.create_node("robot_agent_io")
        self._pose: Pose | None = None
        self._pose_received_at: float | None = None
        self._scan = None
        self._battery: float | None = None
        self._status = "idle"
        self._logs: deque[str] = deque(maxlen=500)

        self.node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_pose, 10)
        self.node.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.node.create_subscription(BatteryState, "/battery_state", self._on_battery, 10)
        self._log("INFO", "waiting for Nav2 to become active")
        self.nav.waitUntilNav2Active()
        self._log("INFO", "Nav2 active")

    # ---------- ROS callbacks ----------
    def _on_pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if msg.header.frame_id != self.frame or not all(math.isfinite(v) for v in (p.x,p.y,yaw)):
            return
        self._pose = Pose(p.x, p.y, yaw)
        self._pose_received_at = time.monotonic()

    def _on_scan(self, msg):
        self._scan = (msg, time.monotonic())

    def _on_battery(self, msg):
        if math.isfinite(msg.percentage) and 0 <= msg.percentage <= 1:
            self._battery = msg.percentage * 100.0

    def _spin(self, seconds: float = 0.2):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._rclpy.spin_once(self.node, timeout_sec=0.05)

    def _log(self, level: str, msg: str):
        self._logs.append(f"{time.strftime('%H:%M:%S')} {level:5s} {msg}")

    # ---------- RobotInterface ----------
    def get_state(self) -> RobotState:
        self._spin()
        pose = self._pose if self._pose_is_fresh() else Pose(float("nan"), float("nan"), float("nan"))
        return RobotState(Pose(round(pose.x, 2), round(pose.y, 2), round(pose.theta, 2)),
                          None if self._battery is None else round(self._battery, 1), self._status)

    def list_locations(self) -> dict[str, Pose]:
        return {name: Pose(p.x,p.y,p.theta) for name,p in self.locations.items()}

    def in_bounds(self, x: float, y: float) -> bool:
        if not math.isfinite(x) or not math.isfinite(y):
            return False
        if not self.bounds:
            return True
        x0, y0, x1, y1 = self.bounds
        return x0 <= x <= x1 and y0 <= y <= y1

    def is_restricted(self, x: float, y: float) -> str | None:
        for name, (x0, y0, x1, y1) in self.zones.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def _pose_is_fresh(self):
        return (self._pose is not None and self._pose_received_at is not None
                and time.monotonic()-self._pose_received_at <= 2.0)

    def navigate_to(self, x: float, y: float, theta: float = 0.0) -> NavResult:
        # Guard the backend itself, including dock() callers that bypass tools.
        if not self.in_bounds(x,y) or not math.isfinite(theta):
            return NavResult(False,"nonfinite or out-of-bounds goal",failure_code="invalid_goal")
        zone=self.is_restricted(x,y)
        if zone:
            return NavResult(False,f"goal inside restricted zone '{zone}'",failure_code="restricted")
        self._spin()
        if not self._pose_is_fresh():
            return NavResult(False,"no fresh map-frame localization; motion refused",
                             failure_code="localization_unavailable")
        start = self._pose
        from geometry_msgs.msg import PoseStamped
        from nav2_simple_commander.robot_navigator import TaskResult
        goal = PoseStamped()
        goal.header.frame_id = self.frame
        goal.header.stamp = self.nav.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = x, y
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(theta / 2), math.cos(theta / 2)

        self._log("INFO", f"nav goal sent ({x:.2f}, {y:.2f})")
        self._status = "navigating"
        self.nav.goToPose(goal)
        t0, canceled = time.monotonic(), False
        while not self.nav.isTaskComplete():
            self._spin(0.1)
            if not canceled and time.monotonic() - t0 > self.nav_timeout_s:
                self.nav.cancelTask()
                canceled = True
                self._log("ERROR", f"nav timeout after {self.nav_timeout_s:.0f} s; goal canceled")
        result = self.nav.getResult()
        self._spin()
        self._status = "idle"
        end = self._pose
        dist = math.dist((start.x, start.y), (end.x, end.y)) if start and end else 0.0  # straight-line estimate
        if result == TaskResult.SUCCEEDED:
            self._log("INFO", f"nav succeeded at ({x:.2f}, {y:.2f})")
            return NavResult(True, "arrived", dist, end)
        reason = "canceled" if result == TaskResult.CANCELED else "failed (planner/controller could not reach goal)"
        self._log("ERROR", f"nav {reason}")
        return NavResult(False, f"navigation {reason}", dist, end)

    def dock(self) -> NavResult:
        if "dock" not in self.locations:
            return NavResult(False, "no 'dock' location configured")
        d = self.locations["dock"]
        r = self.navigate_to(d.x, d.y, d.theta)
        if r.success:
            self._status = "docked"
            r.message = "at dock (charging is not simulated in Gazebo)"
        return r

    def stop(self) -> str:
        self.nav.cancelTask()
        self._status = "stopped"
        self._log("INFO", "stop: active navigation canceled")
        return "robot stopped"

    def scan(self) -> ScanResult:
        self._spin()
        if self._scan is None or time.monotonic() - self._scan[1] > 2.0:
            self._log("ERROR", "no recent /scan message")
            return ScanResult(False, message="range sensor unavailable: no recent /scan message")
        msg = self._scan[0]
        out = {}
        for name, deg in SECTORS.items():
            center = math.radians(deg)
            best = None
            for i, r in enumerate(msg.ranges):
                a = msg.angle_min + i * msg.angle_increment
                diff = math.atan2(math.sin(a - center), math.cos(a - center))
                if abs(diff) <= math.radians(22.5) and msg.range_min <= r <= msg.range_max and math.isfinite(r):
                    best = r if best is None else min(best, r)
            out[name] = None if best is None else round(best, 2)
        return ScanResult(True, out)

    def recent_logs(self, limit: int) -> list[str]:
        return list(self._logs)[-limit:]
