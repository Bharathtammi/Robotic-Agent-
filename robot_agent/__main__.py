"""Run one task:  python -m robot_agent "take the robot to the lab" [--backend sim|ros2]"""
from __future__ import annotations

import argparse
import sys

from .agent import DEFAULT_MODEL, RobotAgent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="robot_agent", description=__doc__)
    ap.add_argument("task", help="natural-language task for the robot")
    ap.add_argument("--backend", choices=["sim", "ros2"], default="sim")
    ap.add_argument("--ros2-config", default="config/ros2_map.yaml")
    ap.add_argument("--start", default="dock", help="sim: start location")
    ap.add_argument("--battery", type=float, default=100.0, help="sim: starting battery %%")
    ap.add_argument("--fault", action="append", default=[], help="sim: inject a fault (repeatable)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--no-fallback", action="store_true", help="disable server-side refusal fallback")
    args = ap.parse_args(argv)

    if args.backend == "sim":
        from .sim_robot import SimRobot
        robot = SimRobot(start=args.start, battery_pct=args.battery, faults=args.fault)
    else:
        from .ros2_robot import Ros2Robot
        robot = Ros2Robot(args.ros2_config)

    agent = RobotAgent(robot, model=args.model, effort=args.effort, max_steps=args.max_steps,
                       use_fallback=not args.no_fallback, verbose=True)
    res = agent.run(args.task)
    print(f"\n=== {res.stop_reason} | reported_success={res.reported_success} | steps={res.steps} "
          f"| tool_calls={len(res.tool_calls)} | tokens in/out={res.input_tokens}/{res.output_tokens} "
          f"| {res.latency_s:.1f}s")
    if res.finished:
        print(f"summary: {res.finished['summary']}")
    return 0 if res.reported_success else 1


if __name__ == "__main__":
    sys.exit(main())
