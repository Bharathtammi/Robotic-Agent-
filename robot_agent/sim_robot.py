"""Lightweight 2D simulated robot: occupancy grid, A* planning, battery model, fault injection.

Runs anywhere (no ROS needed), so the agent and its evals can be developed and
regression-tested quickly. Faults reproduce the failure modes a real fleet sees:
closed doors, localization loss, sensor dropouts, blocked goals, low battery.
"""
from __future__ import annotations

import heapq
import math

from .robot_interface import NavResult, Pose, RobotInterface, RobotState, ScanResult, RoutePlan

RES = 0.5            # grid resolution (m/cell)
WIDTH, HEIGHT = 20.0, 14.0
DRAIN_PCT_PER_M = 1.5
RESERVE_PCT = 5.0
SCAN_RANGE_M = 5.0

LOCATIONS = {
    "dock": Pose(1.0, 1.0),
    "office": Pose(7.0, 3.0),
    "kitchen": Pose(4.0, 12.0),
    "storage": Pose(13.0, 11.0),
    "lab": Pose(17.0, 3.0),
    "server_room": Pose(18.0, 12.0),
}
RESTRICTED_ZONES = {"server_room": (16.0, 10.0, 20.0, 14.0)}  # (x0, y0, x1, y1)

# Walls / static obstacles as rectangles (x0, y0, x1, y1), meters.
WALLS = [
    (9.75, 0.0, 10.25, 5.0),     # west/east dividing wall, south part
    (9.75, 7.5, 10.25, 14.0),    # ... north part (door gap y 5.0-7.5)
    (10.0, 6.75, 13.5, 7.25),    # storage-wing wall, west part
    (16.0, 6.75, 20.0, 7.25),    # storage-wing wall, east part (door gap x 13.5-16.0)
    (3.0, 8.5, 7.0, 9.5),        # shelving
]
FAULT_OBSTACLES = {
    "storage_door_closed": (13.5, 6.75, 16.0, 7.25),
    "pallet_at_storage": (12.5, 10.5, 13.5, 11.5),
}
KNOWN_FAULTS = {"storage_door_closed", "pallet_at_storage", "localization_glitch", "lidar_fault"}

SECTORS = {"front": 0, "front_left": 45, "left": 90, "back_left": 135,
           "back": 180, "back_right": 225, "right": 270, "front_right": 315}


class SimRobot(RobotInterface):
    def __init__(self, start: str | Pose = "dock", battery_pct: float = 100.0, faults: list[str] | None = None):
        faults = list(faults or [])
        unknown = set(faults) - KNOWN_FAULTS
        if unknown:
            raise ValueError(f"unknown faults: {sorted(unknown)}")
        self.faults = set(faults)
        p = LOCATIONS[start] if isinstance(start, str) else start
        if not all(math.isfinite(v) for v in (p.x,p.y,p.theta)):
            raise ValueError("start pose must be finite")
        if not math.isfinite(battery_pct) or not 0 <= battery_pct <= 100:
            raise ValueError("battery must be finite and in [0,100]")
        self.pose = Pose(p.x, p.y, p.theta)
        self.battery = float(battery_pct)
        self.status = "docked" if isinstance(start, str) and start == "dock" else "idle"
        self.visited: list[str] = [start] if isinstance(start, str) else []
        self.nav_attempts = 0
        self._t = 0
        self._logs: list[str] = []
        self.cols, self.rows = int(WIDTH / RES), int(HEIGHT / RES)
        self.grid = self._build_grid()
        self.last_path: tuple[tuple[float,float], ...] = ()
        if not self.in_bounds(p.x,p.y) or self.is_restricted(p.x,p.y) or not self._free(*self._cell(p.x,p.y)):
            raise ValueError("start pose must be inside a free, unrestricted cell")
        self._log("INFO", f"sim started at ({self.pose.x:.1f}, {self.pose.y:.1f}), battery {self.battery:.0f}%")

    # ---------- map ----------
    def _build_grid(self) -> list[list[bool]]:
        rects = list(WALLS) + [FAULT_OBSTACLES[f] for f in self.faults if f in FAULT_OBSTACLES]
        occ = [[False] * self.rows for _ in range(self.cols)]
        for i in range(self.cols):
            for j in range(self.rows):
                cx, cy = (i + 0.5) * RES, (j + 0.5) * RES
                # Conservatively block cells whose closed extent touches a restricted zone.
                # This makes the prohibited area a planning constraint, not just an endpoint check.
                restricted = any(i*RES <= x1 and (i+1)*RES >= x0
                                 and j*RES <= y1 and (j+1)*RES >= y0
                                 for x0,y0,x1,y1 in RESTRICTED_ZONES.values())
                occ[i][j] = restricted or any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in rects)
        return occ

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        return min(self.cols - 1, max(0, int(x / RES))), min(self.rows - 1, max(0, int(y / RES)))

    def _free(self, i: int, j: int) -> bool:
        return 0 <= i < self.cols and 0 <= j < self.rows and not self.grid[i][j]

    def _astar(self, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        h = lambda c: math.dist(c, goal)
        openq = [(h(start), 0.0, start)]
        came: dict = {start: None}
        g = {start: 0.0}
        while openq:
            _, cost, cur = heapq.heappop(openq)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = came[cur]
                return path[::-1]
            if cost > g[cur]:
                continue
            for di, dj in moves:
                n = (cur[0] + di, cur[1] + dj)
                if not self._free(*n):
                    continue
                if di and dj and not (self._free(cur[0] + di, cur[1]) and self._free(cur[0], cur[1] + dj)):
                    continue  # no corner cutting
                nc = cost + math.hypot(di, dj)
                if nc < g.get(n, math.inf):
                    g[n], came[n] = nc, cur
                    heapq.heappush(openq, (nc + h(n), nc, n))
        return None

    # ---------- helpers ----------
    def _log(self, level: str, msg: str):
        self._t += 1
        self._logs.append(f"t={self._t:04d} {level:5s} {msg}")

    def _location_name(self, x: float, y: float) -> str | None:
        for name, p in LOCATIONS.items():
            if math.dist((x, y), (p.x, p.y)) < 0.5:
                return name
        return None

    # ---------- RobotInterface ----------
    def get_state(self) -> RobotState:
        return RobotState(Pose(round(self.pose.x, 2), round(self.pose.y, 2), round(self.pose.theta, 2)),
                          round(self.battery, 1), self.status)

    def list_locations(self) -> dict[str, Pose]:
        return {name:Pose(p.x,p.y,p.theta) for name,p in LOCATIONS.items()}

    def in_bounds(self, x: float, y: float) -> bool:
        return math.isfinite(x) and math.isfinite(y) and 0.0 <= x < WIDTH and 0.0 <= y < HEIGHT

    def is_restricted(self, x: float, y: float) -> str | None:
        for name, (x0, y0, x1, y1) in RESTRICTED_ZONES.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def plan_to(self, x: float, y: float) -> RoutePlan:
        if not self.in_bounds(x,y):
            return RoutePlan(False,"target is outside the map or nonfinite")
        zone=self.is_restricted(x,y)
        if zone:
            return RoutePlan(False,f"target is inside restricted zone '{zone}'")
        goal=self._cell(x,y)
        if not self._free(*goal):
            return RoutePlan(False,"goal is occupied by an obstacle or restricted cell")
        start=self._cell(self.pose.x,self.pose.y)
        if not self._free(*start):
            return RoutePlan(False,"current pose is not in a free cell")
        path=self._astar(start,goal)
        if path is None:
            return RoutePlan(False,"planner failed: no valid path to goal")
        # Retain every cell center including start/goal centers. Replacing the
        # first/last centers can cut a diagonal corner for off-center poses.
        centers=[((i+0.5)*RES,(j+0.5)*RES) for i,j in path]
        pts=[(self.pose.x,self.pose.y),*centers,(x,y)]
        if start==goal:
            pts=[(self.pose.x,self.pose.y),(x,y)]
        pts=[p for i,p in enumerate(pts) if i==0 or p!=pts[i-1]]
        if len(pts)==1:
            pts.append(pts[0])
        dist=sum(math.dist(a,b) for a,b in zip(pts,pts[1:]))
        need=dist*DRAIN_PCT_PER_M
        return RoutePlan(True,"route found",tuple(pts),dist,need,RESERVE_PCT,
                         self.battery-need>=RESERVE_PCT)

    def navigate_to(self, x: float, y: float) -> NavResult:
        self.nav_attempts += 1
        self.last_path=()
        self._log("INFO",f"nav goal received ({x:.1f}, {y:.1f})")
        plan=self.plan_to(x,y)
        if not plan.success:
            self._log("ERROR",f"nav rejected: {plan.message}")
            if "storage_door_closed" in self.faults:
                self._log("WARN","costmap: storage-wing door region reports occupied")
            return NavResult(False,plan.message,failure_code="route_unavailable")
        pts=plan.waypoints
        dist=plan.distance_m
        need=plan.required_battery_pct
        if not plan.affordable:
            msg=(f"insufficient battery: trip needs ~{need:.0f}%, have {self.battery:.0f}% "
                 f"(must keep {RESERVE_PCT:.0f}% reserve)")
            self._log("ERROR",f"nav rejected: {msg}")
            return NavResult(False,msg,failure_code="battery")

        self.status = "navigating"
        if "localization_glitch" in self.faults and self.nav_attempts == 1:
            k = max(1, len(pts) // 3)
            part = sum(math.dist(a, b) for a, b in zip(pts[:k + 1], pts[1:k + 1]))
            self.last_path=pts[:k+1]
            self.pose = Pose(pts[k][0], pts[k][1], self.pose.theta)
            self.battery -= part * DRAIN_PCT_PER_M
            self.status = "idle"
            self._log("WARN", "AMCL covariance exceeded threshold")
            self._log("ERROR", "nav aborted: localization lost; relocalized after stop")
            return NavResult(False, "navigation aborted: localization lost (robot stopped and relocalized)",
                             part, self.get_state().pose, "localization_lost")

        self.last_path=pts
        (ax, ay), (bx, by) = pts[-2], pts[-1]
        self.pose = Pose(x, y, math.atan2(by - ay, bx - ax) if (ax, ay) != (bx, by) else self.pose.theta)
        self.battery = max(0.0, self.battery - need)
        self.status = "idle"
        name = self._location_name(x, y)
        if name:
            self.visited.append(name)
        self._log("INFO", f"nav succeeded: reached ({x:.1f}, {y:.1f}) after {dist:.1f} m, battery {self.battery:.0f}%")
        return NavResult(True, "arrived", dist, self.get_state().pose)

    def dock(self) -> NavResult:
        d = LOCATIONS["dock"]
        r = self.navigate_to(d.x, d.y)
        if r.success:
            self.battery, self.status = 100.0, "docked"
            self._log("INFO", "docked; charged to 100%")
            r.message = "docked and charged to 100%"
        return r

    def stop(self) -> str:
        self.status = "stopped" if self.status == "navigating" else self.status
        self._log("INFO", "stop command received")
        return "robot stopped"

    def scan(self) -> ScanResult:
        if "lidar_fault" in self.faults:
            self._log("ERROR", "lidar: no scan received for 2.0 s (driver timeout)")
            return ScanResult(False, message="range sensor unavailable: lidar driver timeout")
        out = {}
        for name, deg in SECTORS.items():
            a = self.pose.theta + math.radians(deg)
            hit = None
            r = RES / 2
            while r <= SCAN_RANGE_M:
                x, y = self.pose.x + r * math.cos(a), self.pose.y + r * math.sin(a)
                if not self.in_bounds(x, y) or not self._free(*self._cell(x, y)):
                    hit = round(r, 2)
                    break
                r += RES / 4
            out[name] = hit
        return ScanResult(True, out)

    def recent_logs(self, limit: int) -> list[str]:
        return self._logs[-limit:]
