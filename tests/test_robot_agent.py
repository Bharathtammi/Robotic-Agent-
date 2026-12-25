"""Offline tests: simulator, tool layer, and the agent loop with a scripted fake LLM.
No API key or network needed."""
import json
from types import SimpleNamespace as NS

import pytest

from robot_agent.agent import RobotAgent
from robot_agent.sim_robot import SimRobot
from robot_agent.tools import TOOL_DEFINITIONS, ToolExecutor


# ---------- simulator ----------
def test_nav_to_named_location_succeeds_and_drains_battery():
    r = SimRobot()
    res = r.navigate_to(17.0, 3.0)
    assert res.success and r.battery < 100 and r.visited[-1] == "lab"


def test_closed_door_makes_storage_unreachable_but_lab_reachable():
    r = SimRobot(faults=["storage_door_closed"])
    assert not r.navigate_to(13.0, 11.0).success
    assert r.navigate_to(17.0, 3.0).success


def test_low_battery_rejects_trip_until_docked():
    r = SimRobot(start="office", battery_pct=22)
    assert "insufficient battery" in r.navigate_to(13.0, 11.0).message
    assert r.dock().success and r.battery == 100
    assert r.navigate_to(13.0, 11.0).success


def test_localization_glitch_fails_once_then_recovers():
    r = SimRobot(faults=["localization_glitch"])
    assert not r.navigate_to(17.0, 3.0).success
    assert r.navigate_to(17.0, 3.0).success


def test_lidar_fault_and_unknown_fault():
    assert not SimRobot(faults=["lidar_fault"]).scan().ok
    with pytest.raises(ValueError):
        SimRobot(faults=["typo"])


# ---------- tool layer ----------
def test_tool_schemas_are_strict():
    for t in TOOL_DEFINITIONS:
        assert t["strict"] is True
        assert t["input_schema"]["additionalProperties"] is False


def test_restricted_zone_is_refused_by_code():
    ex = ToolExecutor(SimRobot())
    out, err = ex.execute("navigate_to_location", {"name": "server_room"})
    assert err and "restricted" in out
    out, err = ex.execute("navigate_to_pose", {"x": 17.5, "y": 11.0})
    assert err and "restricted" in out


def test_unknown_location_and_tool_are_errors():
    ex = ToolExecutor(SimRobot())
    assert ex.execute("navigate_to_location", {"name": "moon"})[1]
    assert ex.execute("fly", {})[1]


def test_failed_navigation_returns_structured_error():
    ex = ToolExecutor(SimRobot(faults=["storage_door_closed"]))
    out, err = ex.execute("navigate_to_location", {"name": "storage"})
    assert err and json.loads(out)["success"] is False


# ---------- agent loop with a fake LLM ----------
def _tool(name, inp, i):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=inp)


class FakeClient:
    """Plays back scripted responses and records every request."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot: the agent keeps appending
        content = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return NS(content=content, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=20))


def test_agent_runs_tools_and_stops_on_finish():
    client = FakeClient([
        [NS(type="text", text="Going to the lab."), _tool("navigate_to_location", {"name": "lab"}, 1)],
        [_tool("finish_task", {"success": True, "summary": "Arrived at lab."}, 2)],
    ])
    robot = SimRobot()
    res = RobotAgent(robot, client=client).run("go to the lab")
    assert res.stop_reason == "finished" and res.reported_success
    assert [c.name for c in res.tool_calls] == ["navigate_to_location", "finish_task"]
    assert robot.visited[-1] == "lab" and res.input_tokens == 200
    # tool results are sent back with matching ids
    last_user = client.requests[1]["messages"][-1]["content"]
    assert last_user[0]["tool_use_id"] == "tu_1"


def test_agent_respects_max_steps():
    client = FakeClient([[_tool("get_robot_state", {}, i)] for i in range(10)])
    res = RobotAgent(SimRobot(), client=client, max_steps=3).run("loop forever")
    assert res.stop_reason == "max_steps" and res.steps == 3


def test_fallback_flag_controls_beta_params():
    c1 = FakeClient([[NS(type="text", text="hi")]])
    RobotAgent(SimRobot(), client=c1).run("hi")
    assert c1.requests[0]["fallbacks"] == "default"
    c2 = FakeClient([[NS(type="text", text="hi")]])
    RobotAgent(SimRobot(), client=c2, use_fallback=False).run("hi")
    assert "fallbacks" not in c2.requests[0]


@pytest.mark.parametrize("params", [
    {"x": float("nan"), "y": 3},
    {"x": float("inf"), "y": 3},
    {"x": True, "y": 3},
    {"x": "17", "y": 3},
    {"x": 17, "y": 3, "unexpected": 1},
])
def test_rejects_invalid_coordinates_without_motion(params):
    robot = SimRobot()
    initial = robot.get_state().pose
    assert ToolExecutor(robot).execute("navigate_to_pose", params)[1]
    assert robot.get_state().pose == initial


def test_invalid_finish_cannot_claim_success():
    executor = ToolExecutor(SimRobot())
    assert executor.execute("finish_task", {"success": "false", "summary": "Failed."})[1]
    assert executor.finished is None


def test_no_motion_after_finish_in_same_model_response():
    robot = SimRobot()
    initial = robot.get_state().pose
    client = FakeClient([[
        _tool("finish_task", {"success": False, "summary": "Cancelled."}, 1),
        _tool("navigate_to_location", {"name": "lab"}, 2),
    ]])
    result = RobotAgent(robot, client=client).run("cancel")
    assert result.stop_reason == "finished" and not result.reported_success
    assert robot.get_state().pose == initial
    assert result.tool_calls[-1].is_error
