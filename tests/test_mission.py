import json
import math

import pytest

from robot_agent.mission import run_mission
from robot_agent.robot_interface import Pose
from robot_agent.sim_robot import SimRobot, RESERVE_PCT
from robot_agent.tools import ToolExecutor


def test_plan_is_read_only_and_matches_navigation():
    robot=SimRobot()
    before=robot.get_state()
    plan=robot.plan_to(17,3)
    assert plan.success and plan.affordable
    assert robot.get_state()==before and robot.nav_attempts==0
    result=robot.navigate_to(17,3)
    assert result.success
    assert result.distance_m==pytest.approx(plan.distance_m)
    assert robot.last_path==plan.waypoints


def test_path_respects_restricted_zone_not_only_endpoint():
    # Direct line to this safe northern waypoint cuts the server-room corner.
    robot=SimRobot(start=Pose(18,8.5))
    plan=robot.plan_to(15,12)
    assert plan.success
    for a,b in zip(plan.waypoints,plan.waypoints[1:]):
        for i in range(101):
            t=i/100
            x,y=((1-t)*a[k]+t*b[k] for k in (0,1))
            assert not robot.is_restricted(x,y)


def test_direct_backend_checks_target_and_start():
    robot=SimRobot()
    before=robot.get_state()
    for goal in [(18,12),(math.nan,3),(20,3),(-1,1)]:
        assert not robot.navigate_to(*goal).success
    assert robot.get_state()==before
    with pytest.raises(ValueError):
        SimRobot(start="server_room")
    with pytest.raises(ValueError):
        SimRobot(battery_pct=float("nan"))


def test_docking_cannot_invent_energy():
    robot=SimRobot(start="office",battery_pct=6)
    before=robot.get_state()
    result=robot.dock()
    assert not result.success and result.failure_code=="battery"
    assert robot.get_state()==before


def test_plan_tool_returns_structured_preview():
    robot=SimRobot()
    out,error=ToolExecutor(robot).execute("plan_route",{"x":17,"y":3})
    assert not error and json.loads(out)["affordable"]
    assert robot.visited==["dock"]


def test_mission_multi_stop():
    robot=SimRobot()
    report=run_mission(robot,["office","lab","dock"])
    assert report.success and report.completed==["office","lab","dock"]
    assert report.distance_m>0 and robot.battery>=RESERVE_PCT


def test_mission_recharges_when_needed():
    robot=SimRobot(start="office",battery_pct=22)
    report=run_mission(robot,["storage"])
    assert report.success and report.completed==["storage"]
    assert any(e["event"]=="dock" and e["success"] for e in report.events)
    assert robot.visited==["office","dock","storage"]


def test_mission_fails_instead_of_teleporting_to_dock():
    robot=SimRobot(start="office",battery_pct=6)
    report=run_mission(robot,["storage"])
    assert not report.success and "cannot reach charging dock" in report.reason
    assert robot.visited==["office"] and robot.battery==6


def test_mission_recovers_one_transient_localization_fault():
    robot=SimRobot(faults=["localization_glitch"])
    report=run_mission(robot,["lab"])
    assert report.success and robot.nav_attempts==2
    assert sum(e["event"]=="recover_localization" for e in report.events)==1


@pytest.mark.parametrize("fault",["storage_door_closed","pallet_at_storage","lidar_fault"])
def test_mission_stops_on_persistent_fault(fault):
    robot=SimRobot(faults=[fault])
    report=run_mission(robot,["storage"])
    assert not report.success and report.completed==[]
    assert robot.nav_attempts==0


def test_mission_prevalidates_all_waypoints():
    robot=SimRobot()
    report=run_mission(robot,["lab","server_room"])
    assert not report.success and robot.nav_attempts==0
