"""Core data structures for EOS constellation scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class OrbitElements:
    """Classical Keplerian orbital elements for LEO ground-track propagation."""

    semi_major_axis_km: float
    eccentricity: float
    inclination_deg: float
    raan_deg: float
    arg_perigee_deg: float
    mean_anomaly_deg: float


@dataclass(frozen=True)
class Satellite:
    """Earth Observation Satellite definition."""

    id: str
    name: str
    maneuverability_type: str = "agile"
    slew_rate_deg_per_s: float = 1.5
    stabilization_time_s: float = 5.0
    max_off_nadir_deg: float = 35.0
    swath_km: float = 40.0
    color: str = "#38bdf8"
    orbit: Optional[OrbitElements] = None


@dataclass(frozen=True)
class Task:
    """Imaging request / ground target."""

    id: str
    name: str
    lat_deg: float
    lon_deg: float
    priority: float
    duration_s: float
    category: str = "general"


@dataclass(frozen=True)
class ObservationWindow:
    """Feasible satellite-to-target visibility time window."""

    window_id: int
    satellite_id: str
    task_id: str
    start_s: float
    end_s: float
    off_nadir_roll_deg: Optional[float] = None
    off_nadir_pitch_deg: Optional[float] = None
    orbit_number: int = 1

    @property
    def window_duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class Scenario:
    """Complete scheduling scenario normalized in seconds from horizon start."""

    scenario_id: str
    split: str
    scale: str
    epoch_iso: str
    horizon_s: float
    satellites: List[Satellite]
    tasks: List[Task]
    windows: List[ObservationWindow]
    default_transition_s: float = 15.0
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sat_map: Dict[str, Satellite] = {s.id: s for s in self.satellites}
        self.task_map: Dict[str, Task] = {t.id: t for t in self.tasks}
        self.window_map: Dict[int, ObservationWindow] = {w.window_id: w for w in self.windows}
        self.sat_index: Dict[str, int] = {s.id: idx for idx, s in enumerate(self.satellites)}
        self.task_index: Dict[str, int] = {t.id: idx for idx, t in enumerate(self.tasks)}
        self.windows_by_task: Dict[str, List[ObservationWindow]] = {t.id: [] for t in self.tasks}
        for w in self.windows:
            if w.task_id in self.windows_by_task:
                self.windows_by_task[w.task_id].append(w)
        for tid in self.windows_by_task:
            self.windows_by_task[tid].sort(key=lambda w: (w.start_s, w.end_s, w.window_id))

    @property
    def n_satellites(self) -> int:
        return len(self.satellites)

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_windows(self) -> int:
        return len(self.windows)


@dataclass(frozen=True)
class Assignment:
    """Single scheduled imaging task on a satellite."""

    task_id: str
    satellite_id: str
    window_id: int
    start_s: float
    end_s: float
    priority: float


@dataclass
class Schedule:
    """Complete constellation schedule produced by a decoder or heuristic."""

    assignments: List[Assignment]
    scenario_id: str = ""

    @property
    def total_profit(self) -> float:
        return float(sum(a.priority for a in self.assignments))

    @property
    def n_scheduled(self) -> int:
        return len(self.assignments)

    def by_satellite(self) -> Dict[str, List[Assignment]]:
        grouped: Dict[str, List[Assignment]] = {}
        for a in self.assignments:
            grouped.setdefault(a.satellite_id, []).append(a)
        for sid in grouped:
            grouped[sid].sort(key=lambda a: (a.start_s, a.end_s, a.window_id))
        return grouped


@dataclass(frozen=True)
class ValidationResult:
    """Result from independent feasibility validation."""

    is_feasible: bool
    constraint_violation: float
    violations: Tuple[str, ...]
    counts: Dict[str, int]


def transition_time_s(
    w_prev: ObservationWindow,
    w_next: ObservationWindow,
    sat: Satellite,
    default_transition_s: float = 15.0,
) -> float:
    """Sequence-dependent attitude transition time between two windows.

    Matches: tau = stabilization_time_s + angular_distance_deg / slew_rate_deg_per_s
    Falls back to default_transition_s if attitude angles are absent.
    """
    if (
        w_prev.off_nadir_roll_deg is None
        or w_prev.off_nadir_pitch_deg is None
        or w_next.off_nadir_roll_deg is None
        or w_next.off_nadir_pitch_deg is None
        or sat.slew_rate_deg_per_s <= 0.0
    ):
        return float(default_transition_s)

    d_roll = w_next.off_nadir_roll_deg - w_prev.off_nadir_roll_deg
    d_pitch = w_next.off_nadir_pitch_deg - w_prev.off_nadir_pitch_deg
    ang_dist_deg = math.hypot(d_roll, d_pitch)
    return float(sat.stabilization_time_s + ang_dist_deg / sat.slew_rate_deg_per_s)
