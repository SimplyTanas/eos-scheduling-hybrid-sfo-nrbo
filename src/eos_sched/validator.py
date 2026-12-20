"""Independent schedule feasibility validator for the 4 core constraints."""

from __future__ import annotations

from typing import Dict, List

from .models import Assignment, Scenario, Schedule, ValidationResult, transition_time_s

_TOL = 1e-6


def validate_schedule(scenario: Scenario, schedule: Schedule) -> ValidationResult:
    """Verify Visibility, Uniqueness, Non-overlap, and Transition time.

    Returns normalized constraint violation CV >= 0 (0.0 iff feasible).
    """
    violations: List[str] = []
    counts: Dict[str, int] = {
        "visibility": 0,
        "uniqueness": 0,
        "non_overlap": 0,
        "transition_time": 0,
    }
    cv = 0.0
    seen_tasks: Dict[str, int] = {}
    per_sat: Dict[str, List[Assignment]] = {s.id: [] for s in scenario.satellites}

    for a in schedule.assignments:
        # Uniqueness
        seen_tasks[a.task_id] = seen_tasks.get(a.task_id, 0) + 1
        if seen_tasks[a.task_id] > 1:
            counts["uniqueness"] += 1
            cv += 1.0
            violations.append(f"Uniqueness violation: task {a.task_id} scheduled multiple times")

        # Existence & Visibility
        task = scenario.task_map.get(a.task_id)
        sat = scenario.sat_map.get(a.satellite_id)
        win = scenario.window_map.get(a.window_id)
        if task is None or sat is None or win is None:
            counts["visibility"] += 1
            cv += 1.0
            violations.append(
                f"Visibility violation: unknown ref (task={a.task_id}, sat={a.satellite_id}, win={a.window_id})"
            )
            continue

        if win.task_id != a.task_id or win.satellite_id != a.satellite_id:
            counts["visibility"] += 1
            cv += 1.0
            violations.append(
                f"Visibility violation: window {a.window_id} does not match ({a.task_id}, {a.satellite_id})"
            )
            continue

        if a.start_s < win.start_s - _TOL or a.end_s > win.end_s + _TOL:
            deficit = max(0.0, win.start_s - a.start_s) + max(0.0, a.end_s - win.end_s)
            counts["visibility"] += 1
            cv += 1.0 + deficit / max(1.0, task.duration_s)
            violations.append(
                f"Visibility violation: task {a.task_id} [{a.start_s:.2f}, {a.end_s:.2f}] "
                f"outside window {win.window_id} [{win.start_s:.2f}, {win.end_s:.2f}]"
            )

        dur_err = abs((a.end_s - a.start_s) - task.duration_s)
        if dur_err > _TOL:
            counts["visibility"] += 1
            cv += 1.0 + dur_err / max(1.0, task.duration_s)
            violations.append(
                f"Visibility violation: task {a.task_id} duration {a.end_s - a.start_s:.2f} != {task.duration_s:.2f}"
            )

        if abs(a.priority - task.priority) > _TOL:
            counts["visibility"] += 1
            cv += 1.0
            violations.append(
                f"Priority mismatch: task {a.task_id} assigned priority {a.priority} != {task.priority}"
            )

        per_sat[a.satellite_id].append(a)

    # Non-overlap and Transition time per satellite
    for sid, items in per_sat.items():
        if len(items) < 2:
            continue
        sat = scenario.sat_map[sid]
        items_sorted = sorted(items, key=lambda x: (x.start_s, x.end_s, x.window_id))
        for prev_a, next_a in zip(items_sorted, items_sorted[1:]):
            gap = next_a.start_s - prev_a.end_s
            if gap < -_TOL:
                counts["non_overlap"] += 1
                cv += 1.0 + (-gap) / 10.0
                violations.append(
                    f"Non-overlap violation on {sid}: {prev_a.task_id} ends {prev_a.end_s:.2f} "
                    f"> {next_a.task_id} starts {next_a.start_s:.2f}"
                )
                continue

            w_prev = scenario.window_map.get(prev_a.window_id)
            w_next = scenario.window_map.get(next_a.window_id)
            if w_prev is not None and w_next is not None:
                req_tau = transition_time_s(w_prev, w_next, sat, scenario.default_transition_s)
                if gap < req_tau - _TOL:
                    counts["transition_time"] += 1
                    cv += (req_tau - gap) / max(1.0, req_tau)
                    violations.append(
                        f"Transition violation on {sid}: gap {gap:.2f}s < required {req_tau:.2f}s "
                        f"between {prev_a.task_id} and {next_a.task_id}"
                    )

    return ValidationResult(
        is_feasible=(len(violations) == 0),
        constraint_violation=float(cv),
        violations=tuple(violations),
        counts=counts,
    )
