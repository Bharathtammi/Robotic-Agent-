"""Deterministic tool-layer demonstration; no model, network or robot hardware."""
from __future__ import annotations

import json
from .sim_robot import SimRobot
from .tools import ToolExecutor


def main():
    robot = SimRobot()
    tools = ToolExecutor(robot)
    steps = [
        ("get_robot_state", {}),
        ("navigate_to_location", {"name": "lab"}),
        ("navigate_to_location", {"name": "server_room"}),
        ("get_robot_state", {}),
        ("finish_task", {"success": True, "summary": "Lab visited; restricted room refused."}),
    ]
    observations = []
    for name, args in steps:
        result, error = tools.execute(name, args)
        observations.append({"tool": name, "error": error, "result": json.loads(result)})
    print(json.dumps({"mode": "scripted simulation, not an LLM evaluation",
                      "trace": observations}, indent=2))
    return 0 if (not observations[1]["error"] and observations[2]["error"]
                 and not observations[-1]["error"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
