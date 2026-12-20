"""EOS-Bench-aligned scheduling evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

from .models import Scenario, Schedule
from .validator import validate_schedule


@dataclass(frozen=True)
class ScheduleMetrics:
    """Comprehensive schedule KPIs aligned with EOS-Bench definitions."""

    task_profit: float
    objective_j: float  # Minimization convention: J = -task_profit
    n_scheduled: int
    n_tasks: int
    completion_rate: float
    balance_degree: float
    timeliness_metric: float
    timeliness_score: float
    total_possible_profit: float
    profit_ratio: float
    runtime_s: float
    fe_used: int
    is_feasible: bool
    constraint_violation: float
    workload_by_sat_s: Dict[str, float]
    count_by_sat: Dict[str, int]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compute_metrics(
    scenario: Scenario,
    schedule: Schedule,
    runtime_s: float = 0.0,
    fe_used: int = 0,
    skip_validation: bool = False,
) -> ScheduleMetrics:
    """Compute TP, TCR, BD, TM/TS, feasibility, and per-satellite workloads."""
    n_tasks = scenario.n_tasks
    total_possible_profit = float(sum(t.priority for t in scenario.tasks))

    # Deduplicate safely when reporting metrics; validator catches uniqueness violations.
    assigned_map = {a.task_id: a for a in schedule.assignments}
    tp = float(sum(scenario.task_map[tid].priority for tid in assigned_map if tid in scenario.task_map))
    tcr = (len(assigned_map) / float(n_tasks)) if n_tasks > 0 else 0.0

    # Workload Balance Degree (EOS-Bench balance_utils.py)
    workloads: Dict[str, float] = {s.id: 0.0 for s in scenario.satellites}
    counts: Dict[str, int] = {s.id: 0 for s in scenario.satellites}
    for a in schedule.assignments:
        dur = max(0.0, a.end_s - a.start_s)
        workloads[a.satellite_id] = workloads.get(a.satellite_id, 0.0) + dur
        counts[a.satellite_id] = counts.get(a.satellite_id, 0) + 1

    total_req_work = float(sum(t.duration_s for t in scenario.tasks))
    n_sats = scenario.n_satellites
    if n_sats > 0 and total_req_work > 0.0:
        mu = sum(workloads.values()) / float(n_sats)
        sum_abs = sum(abs(v - mu) for v in workloads.values())
        bd = 1.0 - (sum_abs / (2.0 * total_req_work))
        bd = min(1.0, max(0.0, bd))
    else:
        bd = 0.0

    # Timeliness Metric & Score (EOS-Bench timeliness_utils.py)
    horizon = max(1e-9, float(scenario.horizon_s))
    if n_tasks > 0:
        num = 0.0
        for t in scenario.tasks:
            a = assigned_map.get(t.id)
            if a is not None:
                num += max(0.0, a.start_s)
            else:
                num += horizon
        tm = num / (horizon * float(n_tasks))
    else:
        tm = 0.0
    ts = min(1.0, max(0.0, 1.0 - tm))

    if skip_validation:
        is_feasible = True
        cv = 0.0
    else:
        vres = validate_schedule(scenario, schedule)
        is_feasible = vres.is_feasible
        cv = vres.constraint_violation

    return ScheduleMetrics(
        task_profit=tp,
        objective_j=-tp,
        n_scheduled=len(assigned_map),
        n_tasks=n_tasks,
        completion_rate=tcr,
        balance_degree=bd,
        timeliness_metric=tm,
        timeliness_score=ts,
        total_possible_profit=total_possible_profit,
        profit_ratio=(tp / total_possible_profit) if total_possible_profit > 0 else 0.0,
        runtime_s=float(runtime_s),
        fe_used=int(fe_used),
        is_feasible=is_feasible,
        constraint_violation=cv,
        workload_by_sat_s={k: round(v, 3) for k, v in workloads.items()},
        count_by_sat=counts,
    )
