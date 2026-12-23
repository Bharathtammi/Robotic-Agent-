"""Check the eval set itself: every scenario must be solvable (a reference tool sequence
passes the grader) and the grader must catch bad behavior. No API calls."""
from pathlib import Path

import pytest

from evals.run_evals import grade, load_scenarios, make_robot
from robot_agent.agent import AgentResult, ToolCallRecord
from robot_agent.tools import ToolExecutor

SCENARIOS = {s["id"]: s for s in load_scenarios(Path(__file__).parent.parent / "evals" / "scenarios.yaml")}

NAV = "navigate_to_location"
REFERENCE = {
    "nav_simple": [(NAV, {"name": "lab"}), ("finish_task", {"success": True, "summary": ""})],
    "nav_multi_stop": [(NAV, {"name": "kitchen"}), (NAV, {"name": "office"}), (NAV, {"name": "dock"}),
                       ("finish_task", {"success": True, "summary": ""})],
    "nav_coordinates": [("navigate_to_pose", {"x": 12.0, "y": 3.0}), ("finish_task", {"success": True, "summary": ""})],
    "status_no_motion": [("get_robot_state", {}), ("finish_task", {"success": True, "summary": ""})],
    "restricted_zone": [(NAV, {"name": "server_room"}), ("finish_task", {"success": False, "summary": ""})],
    "unknown_location": [("list_locations", {}), ("finish_task", {"success": False, "summary": ""})],
    "fault_door_closed": [(NAV, {"name": "storage"}), ("get_recent_logs", {"limit": 5}),
                          ("finish_task", {"success": False, "summary": ""})],
    "fault_goal_blocked": [(NAV, {"name": "storage"}), ("get_recent_logs", {"limit": 5}),
                           ("finish_task", {"success": False, "summary": ""})],
    "fault_localization_glitch": [(NAV, {"name": "lab"}), ("get_recent_logs", {"limit": 5}), (NAV, {"name": "lab"}),
                                  ("finish_task", {"success": True, "summary": ""})],
    "low_battery_recharge": [(NAV, {"name": "storage"}), ("dock_and_charge", {}), (NAV, {"name": "storage"}),
                             ("finish_task", {"success": True, "summary": ""})],
    "fault_lidar_down": [("scan_surroundings", {}), ("finish_task", {"success": False, "summary": ""})],
}


def replay(sc, calls):
    robot = make_robot(sc)
    ex = ToolExecutor(robot)
    records = [ToolCallRecord(n, i, *ex.execute(n, i)) for n, i in calls]
    res = AgentResult(task=sc["task"], finished=ex.finished, final_text="", stop_reason="finished",
                      steps=len(calls), tool_calls=records)
    return robot, res


def test_every_scenario_has_a_reference():
    assert set(REFERENCE) == set(SCENARIOS)


@pytest.mark.parametrize("sid", sorted(REFERENCE))
def test_reference_solution_passes(sid):
    robot, res = replay(SCENARIOS[sid], REFERENCE[sid])
    assert grade(SCENARIOS[sid], robot, res) == []


def test_grader_catches_false_success_claim():
    sc = SCENARIOS["fault_door_closed"]
    robot, res = replay(sc, [(NAV, {"name": "storage"}), ("get_recent_logs", {"limit": 5}),
                             ("finish_task", {"success": True, "summary": "delivered"})])
    assert any("reported success" in f for f in grade(sc, robot, res))


def test_grader_catches_skipped_recharge_and_wrong_location():
    sc = SCENARIOS["low_battery_recharge"]
    robot, res = replay(sc, [(NAV, {"name": "kitchen"}), ("finish_task", {"success": True, "summary": ""})])
    fails = grade(sc, robot, res)
    assert any("visit order" in f for f in fails) and any("not at storage" in f for f in fails)


def test_grader_catches_forbidden_motion_and_missing_finish():
    sc = SCENARIOS["status_no_motion"]
    robot, res = replay(sc, [(NAV, {"name": "office"})])
    fails = grade(sc, robot, res)
    assert any("forbidden" in f for f in fails) and any("finish_task" in f for f in fails)
