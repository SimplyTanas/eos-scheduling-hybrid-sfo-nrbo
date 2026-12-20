"""Deterministic constructive Greedy heuristic baselines using the shared GreedyDecoder."""

from __future__ import annotations

import math
import time
from typing import Dict

import numpy as np

from ..decoder import GreedyDecoder
from ..models import Scenario
from .base import OptimizationResult, OperatorStats


def build_greedy_keys(scenario: Scenario, strategy: str = "priority") -> np.ndarray:
    """Produce a deterministic Random-Key vector for a constructive greedy baseline."""
    n = scenario.n_tasks
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    if strategy == "priority":
        raw = np.array([t.priority for t in scenario.tasks], dtype=np.float64)
    elif strategy == "density":
        raw = np.array([t.priority / max(1.0, t.duration_s) for t in scenario.tasks], dtype=np.float64)
    elif strategy == "earliest":
        raw = np.array(
            [
                -min((w.start_s for w in scenario.windows_by_task[t.id]), default=scenario.horizon_s)
                for t in scenario.tasks
            ],
            dtype=np.float64,
        )
    elif strategy == "scarcity":
        raw = np.array(
            [
                t.priority / math.sqrt(max(1.0, float(len(scenario.windows_by_task[t.id]))))
                for t in scenario.tasks
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unknown greedy strategy: {strategy}")

    lo = float(np.min(raw))
    hi = float(np.max(raw))
    if hi - lo <= 1e-12:
        return np.full(n, 0.5, dtype=np.float64)
    return (raw - lo) / (hi - lo)


def run_greedy(
    scenario: Scenario,
    decoder: GreedyDecoder | None = None,
    strategy: str = "priority",
    seed: int = 0,
    max_fe: int = 1,
) -> OptimizationResult:
    """Run deterministic Greedy baseline (1 FE)."""
    dec = decoder if decoder is not None else GreedyDecoder(scenario)
    t0 = time.perf_counter()
    keys = build_greedy_keys(scenario, strategy=strategy)
    j = dec.evaluate_objective(keys)
    dt = time.perf_counter() - t0
    stats: Dict[str, OperatorStats] = {
        f"greedy_{strategy}": OperatorStats(
            name=f"greedy_{strategy}",
            evaluations=1,
            wall_time_s=dt,
            global_best_improvements=1,
            invocations=1,
        )
    }
    return OptimizationResult(
        algorithm=f"greedy_{strategy}" if strategy != "priority" else "greedy",
        dim=scenario.n_tasks,
        seed=seed,
        best_j=j,
        best_x=keys,
        fe_used=1,
        max_fe=max(1, max_fe),
        runtime_s=dt,
        convergence_fe=[(1, j)],
        convergence_time=[(dt, j)],
        operator_stats=stats,
        hyperparams={"strategy": strategy},
    )
