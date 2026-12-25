"""Deterministic, simulation-only waypoint mission controller.

Uses route previews, sensor preflight and bounded recovery rather than a paid
LLM. Designed to exercise the same simulator and safety constraints as the agent.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .sim_robot import SimRobot


@dataclass
class MissionReport:
    success: bool=False
    reason: str=""
    completed: list[str]=field(default_factory=list)
    events: list[dict]=field(default_factory=list)
    distance_m: float=0.0
    final_state: dict=field(default_factory=dict)


def run_mission(robot: SimRobot, waypoints: list[str], *, auto_recharge=True):
    """Run sequential named stops. Never dispatch a physical robot.

    One localization retry per goal, after a fresh scan and route preview.
    An unavailable sensor, unsafe route, or unreachable dock stops the mission.
    """
    if not isinstance(robot,SimRobot):
        raise TypeError("this mission runner supports only SimRobot")
    report=MissionReport()
    locs=robot.list_locations()
    def event(kind,**details):
        report.events.append({"event":kind,**details,"battery_pct":robot.get_state().battery_pct})
    def finish(success,reason):
        report.success,report.reason=success,reason
        if not success:
            event("mission_aborted",reason=reason)
            robot.stop()
        report.final_state=asdict(robot.get_state())
        return report
    if not waypoints:
        return finish(False,"no waypoints provided")
    for name in waypoints:
        if name not in locs:
            return finish(False,f"unknown waypoint: {name}")
        p=locs[name]
        if not robot.in_bounds(p.x,p.y) or robot.is_restricted(p.x,p.y):
            return finish(False,f"unsafe waypoint: {name}")
    for name in waypoints:
        dest=locs[name]
        attempts=0
        charged=False
        while True:
            scan=robot.scan()
            event("scan",waypoint=name,ok=scan.ok,sectors=scan.sectors,message=scan.message)
            if not scan.ok:
                return finish(False,f"sensor unavailable before {name}: {scan.message}")
            plan=robot.plan_to(dest.x,dest.y)
            event("plan",waypoint=name,**asdict(plan))
            if not plan.success:
                return finish(False,f"{name}: {plan.message}")
            if not plan.affordable:
                if not auto_recharge or charged:
                    return finish(False,f"insufficient battery for {name}")
                dock=locs.get("dock")
                if dock is None:
                    return finish(False,"no dock configured")
                dock_plan=robot.plan_to(dock.x,dock.y)
                event("dock_plan",**asdict(dock_plan))
                if not (dock_plan.success and dock_plan.affordable):
                    return finish(False,"cannot reach charging dock with battery reserve")
                result=robot.dock()
                report.distance_m+=result.distance_m
                event("dock",**asdict(result))
                if not result.success:
                    return finish(False,f"docking failed: {result.message}")
                charged=True
                continue  # scan and plan again from the dock
            result=robot.navigate_to(dest.x,dest.y)
            report.distance_m+=result.distance_m
            event("navigate",waypoint=name,**asdict(result))
            if result.success:
                report.completed.append(name)
                break
            if result.failure_code=="localization_lost" and attempts==0:
                attempts+=1
                event("recover_localization",waypoint=name,logs=robot.recent_logs(5))
                continue
            return finish(False,f"{name}: {result.message}")
    return finish(True,"all requested waypoints reached")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("waypoints",nargs="+")
    p.add_argument("--start",default="dock")
    p.add_argument("--battery",type=float,default=100)
    p.add_argument("--fault",action="append",default=[])
    p.add_argument("--no-recharge",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    robot=SimRobot(start=args.start,battery_pct=args.battery,faults=args.fault)
    report=run_mission(robot,args.waypoints,auto_recharge=not args.no_recharge)
    payload=json.dumps(asdict(report),indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(payload+"\n",encoding="utf-8")
    print(payload)
    return 0 if report.success else 1


if __name__=="__main__":
    raise SystemExit(main())
