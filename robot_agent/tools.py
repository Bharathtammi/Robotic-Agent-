"""Tool layer: the contract between the LLM and the robot.

Each tool has a strict JSON schema (what the model may send) and a handler that
validates the request, applies safety rules, calls the RobotInterface, and returns
a JSON string. Safety lives here, not in the prompt: the model cannot talk its way
past a check in code.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any, Callable

from .robot_interface import RobotInterface


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required if required is not None else list(properties),
        "additionalProperties": False,
    }


TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "get_robot_state",
        "description": "Get the robot's current pose (x, y in meters, theta in radians), battery percentage, and status.",
        "input_schema": _schema({}),
    },
    {
        "name": "list_locations",
        "description": "List the named locations on the map with their coordinates.",
        "input_schema": _schema({}),
    },
    {
        "name": "navigate_to_location",
        "description": "Drive the robot to a named location from list_locations. Blocks until the robot arrives or navigation fails, and returns the outcome.",
        "input_schema": _schema({"name": {"type": "string", "description": "Location name, exactly as returned by list_locations."}}),
    },
    {
        "name": "plan_route",
        "description": "Preview a route to coordinates, without motion. Reports distance, waypoints and estimated battery feasibility if supported by the backend.",
        "input_schema": _schema({"x": {"type": "number"}, "y": {"type": "number"}}),
    },
    {
        "name": "navigate_to_pose",
        "description": "Drive the robot to map coordinates (meters). Use only when the target is not a named location. Rejected if out of bounds or inside a restricted zone.",
        "input_schema": _schema({"x": {"type": "number"}, "y": {"type": "number"}}),
    },
    {
        "name": "scan_surroundings",
        "description": "Read the range sensor: nearest obstacle distance (meters) in each of 8 directions around the robot, or null if nothing is within range.",
        "input_schema": _schema({}),
    },
    {
        "name": "dock_and_charge",
        "description": "Request navigation to the charging dock. The simulator charges to 100%; physical/ROS2 charging is backend dependent. Check the result and state.",
        "input_schema": _schema({}),
    },
    {
        "name": "stop_robot",
        "description": "Stop all motion immediately.",
        "input_schema": _schema({}),
    },
    {
        "name": "get_recent_logs",
        "description": "Read the robot's most recent log lines (navigation events, faults, warnings). Use to diagnose failures.",
        "input_schema": _schema({"limit": {"type": "integer", "description": "Number of lines, 1-50."}}),
    },
    {
        "name": "finish_task",
        "description": "Call exactly once when you are done: report whether the user's task was accomplished and a one-sentence summary. If the task was impossible or unsafe, report success=false and explain why.",
        "input_schema": _schema({"success": {"type": "boolean"}, "summary": {"type": "string"}}),
    },
]

for _t in TOOL_DEFINITIONS:
    _t["strict"] = True


class ToolError(Exception):
    """A tool call that was rejected or failed; returned to the model with is_error=True."""


class ToolExecutor:
    def __init__(self, robot: RobotInterface):
        self.robot = robot
        self.finished: dict | None = None
        self._handlers: dict[str, Callable[[dict], Any]] = {
            "get_robot_state": self._get_robot_state,
            "list_locations": self._list_locations,
            "navigate_to_location": self._navigate_to_location,
            "navigate_to_pose": self._navigate_to_pose,
            "plan_route": self._plan_route,
            "scan_surroundings": self._scan,
            "dock_and_charge": self._dock,
            "stop_robot": lambda _: {"message": self.robot.stop()},
            "get_recent_logs": self._logs,
            "finish_task": self._finish,
        }

    def execute(self, name: str, tool_input: dict) -> tuple[str, bool]:
        """Run a tool. Returns (json_result, is_error)."""
        handler = self._handlers.get(name)
        if handler is None:
            return json.dumps({"error": f"unknown tool {name!r}"}), True
        try:
            if self.finished is not None:
                raise ToolError("task already finished; no further actions allowed")
            if not isinstance(tool_input, dict):
                raise ToolError("tool input must be an object")
            schema = next(t["input_schema"] for t in TOOL_DEFINITIONS if t["name"] == name)
            props = schema["properties"]
            if set(tool_input) - props.keys() or set(schema["required"]) - tool_input.keys():
                raise ToolError("tool input has missing or unexpected fields")
            for key, value in tool_input.items():
                kind = props[key]["type"]
                valid = (
                    (kind == "string" and isinstance(value, str))
                    or (kind == "boolean" and type(value) is bool)
                    or (kind == "integer" and type(value) is int)
                    or (kind == "number" and type(value) in (int, float) and math.isfinite(value))
                )
                if not valid:
                    raise ToolError(f"{key} must be a valid {kind}")
            return json.dumps(handler(tool_input)), False
        except ToolError as e:
            payload = e.args[0] if e.args else "tool error"
            return json.dumps(payload if isinstance(payload, dict) else {"error": str(payload)}), True
        except Exception as e:  # backend crash: report, don't kill the agent loop
            return json.dumps({"error": f"{type(e).__name__}: {e}"}), True

    # ---- handlers ----
    def _get_robot_state(self, _):
        s = self.robot.get_state()
        pose={k:v if math.isfinite(v) else None for k,v in asdict(s.pose).items()}
        return {"pose": pose, "battery_pct": s.battery_pct, "status": s.status}

    def _list_locations(self, _):
        return {name: {"x": p.x, "y": p.y} for name, p in self.robot.list_locations().items()}

    def _nav_result(self, r):
        out = {"success": r.success, "message": r.message, "distance_m": round(r.distance_m, 2)}
        if r.failure_code:
            out["failure_code"] = r.failure_code
        if r.final_pose:
            out["final_pose"] = asdict(r.final_pose)
        if not r.success:
            raise ToolError(out)
        return out

    def _check_target(self, x: float, y: float):
        if not self.robot.in_bounds(x, y):
            raise ToolError(f"target ({x}, {y}) is outside the map")
        zone = self.robot.is_restricted(x, y)
        if zone:
            raise ToolError(f"target ({x}, {y}) is inside restricted zone '{zone}'; navigation refused by safety policy")

    def _navigate_to_location(self, inp):
        name = str(inp.get("name", ""))
        locs = self.robot.list_locations()
        if name not in locs:
            raise ToolError(f"unknown location {name!r}; valid: {sorted(locs)}")
        p = locs[name]
        self._check_target(p.x, p.y)
        return self._nav_result(self.robot.navigate_to(p.x, p.y))

    def _navigate_to_pose(self, inp):
        try:
            x, y = float(inp["x"]), float(inp["y"])
        except (KeyError, TypeError, ValueError):
            raise ToolError("x and y must be numbers")
        self._check_target(x, y)
        return self._nav_result(self.robot.navigate_to(x, y))

    def _plan_route(self, inp):
        x,y=inp["x"],inp["y"]
        self._check_target(x,y)
        plan=self.robot.plan_to(x,y)
        if not plan.success:
            raise ToolError(asdict(plan))
        return asdict(plan)

    def _scan(self, _):
        r = self.robot.scan()
        if not r.ok:
            raise ToolError(r.message or "scan failed")
        return {"sectors_m": r.sectors}

    def _dock(self, _):
        return self._nav_result(self.robot.dock())

    def _logs(self, inp):
        limit = max(1, min(50, int(inp.get("limit", 10))))
        return {"lines": self.robot.recent_logs(limit)}

    def _finish(self, inp):
        if self.finished is not None:
            raise ToolError("finish_task was already called")
        self.finished = {"success": inp["success"], "summary": inp["summary"]}
        return {"acknowledged": True}
