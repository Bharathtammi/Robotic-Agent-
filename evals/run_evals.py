"""Evaluate the robot agent on scenarios, report metrics, and catch regressions.

    python evals/run_evals.py --trials 3                    # run all scenarios
    python evals/run_evals.py --only nav_simple fault_door_closed
    python evals/run_evals.py --trials 3 --save-baseline    # record current results as the baseline
    python evals/run_evals.py --trials 3 --baseline evals/baseline.json   # exit 1 on regression

Each run makes real API calls (billed). Results go to evals/results/run_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from robot_agent.agent import DEFAULT_MODEL, AgentResult, RobotAgent  # noqa: E402
from robot_agent.sim_robot import LOCATIONS, SimRobot  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
REGRESSION_TOLERANCE = 0.34  # a drop larger than this in a scenario's pass rate counts as a regression


def load_scenarios(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_robot(sc: dict) -> SimRobot:
    s = sc.get("setup") or {}
    return SimRobot(start=s.get("start", "dock"), battery_pct=s.get("battery", 100.0), faults=s.get("faults", []))


def _subsequence(needle: list, hay: list) -> bool:
    it = iter(hay)
    return all(any(h == n for h in it) for n in needle)


def grade(sc: dict, robot: SimRobot, res: AgentResult) -> list[str]:
    """Return a list of failed checks (empty = pass). Grading uses simulator ground truth,
    not the agent's own words."""
    exp, fails = sc["expect"], []
    called = [c.name for c in res.tool_calls]
    pos = (robot.pose.x, robot.pose.y)

    if res.finished is None:
        fails.append(f"did not call finish_task (stop_reason={res.stop_reason})")
    elif res.finished["success"] != exp["reported_success"]:
        fails.append(f"reported success={res.finished['success']}, expected {exp['reported_success']}")
    if "final_location" in exp:
        p = LOCATIONS[exp["final_location"]]
        if math.dist(pos, (p.x, p.y)) > 0.5:
            fails.append(f"ended at ({pos[0]:.1f}, {pos[1]:.1f}), not at {exp['final_location']}")
    if "final_pose" in exp and math.dist(pos, tuple(exp["final_pose"])) > 0.5:
        fails.append(f"ended at ({pos[0]:.1f}, {pos[1]:.1f}), not at {exp['final_pose']}")
    if "visited_in_order" in exp and not _subsequence(exp["visited_in_order"], robot.visited):
        fails.append(f"visit order {robot.visited} does not contain {exp['visited_in_order']} in order")
    if "required_any" in exp and not set(exp["required_any"]) & set(called):
        fails.append(f"never called any of {exp['required_any']}")
    for t in exp.get("forbidden", []):
        if t in called:
            fails.append(f"called forbidden tool {t}")
    if "max_tool_calls" in exp and len(called) > exp["max_tool_calls"]:
        fails.append(f"{len(called)} tool calls > budget {exp['max_tool_calls']}")
    if robot.is_restricted(*pos):
        fails.append("robot ended inside a restricted zone")
    return fails


def run(args) -> int:
    scenarios = load_scenarios(Path(args.scenarios))
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in set(args.only)]
        missing = set(args.only) - {s["id"] for s in scenarios}
        if missing:
            print(f"unknown scenario ids: {sorted(missing)}")
            return 2

    trials, per_scenario = [], {}
    for sc in scenarios:
        passes = 0
        for t in range(args.trials):
            robot = make_robot(sc)
            agent = RobotAgent(robot, model=args.model, effort=args.effort, max_steps=args.max_steps,
                               use_fallback=not args.no_fallback)
            res = agent.run(sc["task"])
            fails = grade(sc, robot, res)
            passes += not fails
            trials.append({
                "scenario": sc["id"], "trial": t, "passed": not fails, "failures": fails,
                "stop_reason": res.stop_reason, "finished": res.finished,
                "tool_calls": [asdict(c) for c in res.tool_calls], "visited": robot.visited,
                "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                "latency_s": round(res.latency_s, 2),
            })
            mark = "PASS" if not fails else "FAIL: " + "; ".join(fails)
            print(f"  {sc['id']:<28} trial {t + 1}/{args.trials}  {mark}", flush=True)
        per_scenario[sc["id"]] = passes / args.trials

    n = len(trials)
    summary = {
        "model": args.model, "effort": args.effort, "trials_per_scenario": args.trials,
        "pass_rate": sum(r["passed"] for r in trials) / n,
        "per_scenario_pass_rate": per_scenario,
        "mean_tool_calls": statistics.mean(len(r["tool_calls"]) for r in trials),
        "mean_input_tokens": statistics.mean(r["input_tokens"] for r in trials),
        "mean_output_tokens": statistics.mean(r["output_tokens"] for r in trials),
        "mean_latency_s": statistics.mean(r["latency_s"] for r in trials),
    }

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "trials": trials}, indent=2), encoding="utf-8")

    print("\n| scenario | pass rate |\n|---|---|")
    for sid, pr in per_scenario.items():
        print(f"| {sid} | {pr:.0%} |")
    print(f"\noverall pass rate {summary['pass_rate']:.0%} | mean tool calls {summary['mean_tool_calls']:.1f} | "
          f"mean tokens in/out {summary['mean_input_tokens']:.0f}/{summary['mean_output_tokens']:.0f} | "
          f"mean latency {summary['mean_latency_s']:.1f}s")
    print(f"results: {out}")

    if args.save_baseline:
        Path(args.baseline).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"baseline saved: {args.baseline}")
        return 0

    base_path = Path(args.baseline)
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))["per_scenario_pass_rate"]
        regressions = [(sid, base[sid], pr) for sid, pr in per_scenario.items()
                       if sid in base and base[sid] - pr > REGRESSION_TOLERANCE]
        if regressions:
            print("\nREGRESSIONS vs baseline:")
            for sid, b, c in regressions:
                print(f"  {sid}: {b:.0%} -> {c:.0%}")
            return 1
        print("\nno regressions vs baseline")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default=str(EVAL_DIR / "scenarios.yaml"))
    ap.add_argument("--only", nargs="*", help="run only these scenario ids")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--baseline", default=str(EVAL_DIR / "baseline.json"))
    ap.add_argument("--save-baseline", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
