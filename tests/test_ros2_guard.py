"""Pure Python tests of fail-closed ROS2 guards; no ROS packages or motion."""
from types import SimpleNamespace
import math
import time
from robot_agent.ros2_robot import Ros2Robot
from robot_agent.robot_interface import Pose


def backend():
    r=Ros2Robot.__new__(Ros2Robot)
    r.bounds=(-2,-2,2,2)
    r.zones={"restricted":(-.5,-.5,.5,.5)}
    r.frame="map"
    r._pose=None
    r._pose_received_at=None
    r._spin=lambda *args:None
    return r


def test_invalid_targets_refused_before_ros_imports():
    r=backend()
    assert r.navigate_to(math.nan,0).failure_code=="invalid_goal"
    assert r.navigate_to(3,0).failure_code=="invalid_goal"
    assert r.navigate_to(0,0).failure_code=="restricted"


def test_stale_or_absent_localization_refuses_goal():
    r=backend()
    assert r.navigate_to(1,1).failure_code=="localization_unavailable"
    r._pose=Pose(1,-1)
    r._pose_received_at=time.monotonic()-10
    assert r.navigate_to(1,1).failure_code=="localization_unavailable"


def test_pose_callback_rejects_wrong_frame_and_nonfinite():
    r=backend()
    msg=SimpleNamespace(header=SimpleNamespace(frame_id="odom"),
                        pose=SimpleNamespace(pose=SimpleNamespace(
                            position=SimpleNamespace(x=1,y=1),
                            orientation=SimpleNamespace(x=0,y=0,z=0,w=1))))
    r._on_pose(msg)
    assert not r._pose_is_fresh()
    msg.header.frame_id="map"
    msg.pose.pose.position.x=float("nan")
    r._on_pose(msg)
    assert not r._pose_is_fresh()
    msg.pose.pose.position.x=1
    r._on_pose(msg)
    assert r._pose_is_fresh()
