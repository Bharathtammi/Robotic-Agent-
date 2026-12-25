"""Backend-agnostic robot interface.

The agent never talks to a robot directly. It talks to tools, and tools talk to a
RobotInterface. Any backend (the built-in 2D sim, ROS2/Nav2 in Gazebo, a real robot)
plugs in by implementing these methods.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Pose:
    x: float
    y: float
    theta: float = 0.0


@dataclass
class RobotState:
    pose: Pose
    battery_pct: float | None
    status: str  # "idle" | "navigating" | "docked" | "stopped" | "error"


@dataclass
class NavResult:
    success: bool
    message: str
    distance_m: float = 0.0
    final_pose: Pose | None = None
    failure_code: str | None = None


@dataclass(frozen=True)
class RoutePlan:
    """Non-moving route preview. Battery estimates use the backend's model."""
    success: bool
    message: str
    waypoints: tuple[tuple[float, float], ...] = ()
    distance_m: float = 0.0
    required_battery_pct: float | None = None
    reserve_pct: float | None = None
    affordable: bool | None = None


@dataclass
class ScanResult:
    ok: bool
    # nearest obstacle distance (m) per sector, sector name -> distance; None = nothing within range
    sectors: dict[str, float | None] = field(default_factory=dict)
    message: str = ""


class RobotInterface(ABC):
    """Everything an agent is allowed to do to a robot."""

    @abstractmethod
    def get_state(self) -> RobotState: ...

    @abstractmethod
    def list_locations(self) -> dict[str, Pose]: ...

    @abstractmethod
    def navigate_to(self, x: float, y: float) -> NavResult: ...

    @abstractmethod
    def scan(self) -> ScanResult: ...

    @abstractmethod
    def dock(self) -> NavResult: ...

    @abstractmethod
    def stop(self) -> str: ...

    @abstractmethod
    def recent_logs(self, limit: int) -> list[str]: ...

    def plan_to(self, x: float, y: float) -> RoutePlan:
        """Optional read-only route preview; unsupported backends fail closed."""
        return RoutePlan(False, "route preview is not supported by this backend")

    def is_restricted(self, x: float, y: float) -> str | None:
        """Return the name of a restricted zone containing (x, y), or None."""
        return None

    def in_bounds(self, x: float, y: float) -> bool:
        return True
