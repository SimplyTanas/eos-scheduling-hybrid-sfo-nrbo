"""Shared optimization result types, exact FE budget tracker, and operator telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


class BudgetExhausted(Exception):
    """Internal control-flow signal when EvalBudgetTracker reaches max_fe."""


@dataclass
class OperatorStats:
    """Per-operator contribution metrics for STEP 0 H3 mechanistic complementarity."""

    name: str
    evaluations: int = 0
    wall_time_s: float = 0.0
    improvements: int = 0  # Improved parent/slot solution
    global_best_improvements: int = 0  # Set a new global best
    total_gain: float = 0.0  # Sum of positive (old_j - new_j) on accepted moves
    global_best_gain: float = 0.0  # Sum of positive (old_best_j - new_best_j)
    invocations: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gain_per_eval"] = (self.total_gain / self.evaluations) if self.evaluations > 0 else 0.0
        d["global_gain_per_eval"] = (self.global_best_gain / self.evaluations) if self.evaluations > 0 else 0.0
        d["improve_rate"] = (self.improvements / self.evaluations) if self.evaluations > 0 else 0.0
        return d


@dataclass
class OptimizationResult:
    """Standardized output across all optimizers for fair benchmarking and logging."""

    algorithm: str
    dim: int
    seed: int
    best_j: float
    best_x: np.ndarray
    fe_used: int
    max_fe: int
    runtime_s: float
    convergence_fe: List[Tuple[int, float]]
    convergence_time: List[Tuple[float, float]]
    operator_stats: Dict[str, OperatorStats]
    phase_log: List[Dict[str, Any]] = field(default_factory=list)
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str = ""

    @property
    def best_profit(self) -> float:
        return -self.best_j

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "dim": self.dim,
            "seed": self.seed,
            "best_j": self.best_j,
            "best_profit": self.best_profit,
            "fe_used": self.fe_used,
            "max_fe": self.max_fe,
            "runtime_s": self.runtime_s,
            "status": self.status,
            "error": self.error,
            "hyperparams": self.hyperparams,
            "operator_stats": {k: v.to_dict() for k, v in self.operator_stats.items()},
        }


class EvalBudgetTracker:
    """Exact Function Evaluation (FE) counter, convergence recorder, and operator profiler.

    Every single objective evaluation MUST go through ``evaluate()``.
    Guarantees strict fairness (no algorithm can exceed ``max_fe``) and NaN/Inf safety.
    """

    def __init__(
        self,
        objective_fn: Callable[[np.ndarray], float],
        max_fe: int,
        lb: float | np.ndarray,
        ub: float | np.ndarray,
        dim: int,
        record_every: Optional[int] = None,
        time_cap_s: Optional[float] = None,
    ) -> None:
        self._obj = objective_fn
        self.max_fe = max(1, int(max_fe))
        self.dim = int(dim)
        self.lb = np.broadcast_to(np.asarray(lb, dtype=np.float64), (self.dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, dtype=np.float64), (self.dim,)).copy()
        self.time_cap_s = time_cap_s
        self.record_every = record_every if record_every is not None else max(1, self.max_fe // 100)

        self.fe_used = 0
        self.best_j = math.inf
        self.best_x = np.zeros(self.dim, dtype=np.float64)
        self.start_time = time.perf_counter()

        self.convergence_fe: List[Tuple[int, float]] = []
        self.convergence_time: List[Tuple[float, float]] = []
        self.operator_stats: Dict[str, OperatorStats] = {}
        self.phase_log: List[Dict[str, Any]] = []

    @property
    def remaining(self) -> int:
        return max(0, self.max_fe - self.fe_used)

    @property
    def progress(self) -> float:
        return min(1.0, self.fe_used / float(self.max_fe))

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.start_time

    def clip(self, x: np.ndarray) -> np.ndarray:
        out = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(out)):
            out = np.where(np.isfinite(out), out, 0.5 * (self.lb + self.ub))
        return np.clip(out, self.lb, self.ub)

    def _stats(self, op_name: str) -> OperatorStats:
        st = self.operator_stats.get(op_name)
        if st is None:
            st = OperatorStats(name=op_name)
            self.operator_stats[op_name] = st
        return st

    def record_operator_time(self, op_name: str, dt_s: float) -> None:
        self._stats(op_name).wall_time_s += max(0.0, float(dt_s))

    def record_invocation(self, op_name: str) -> None:
        self._stats(op_name).invocations += 1

    def record_improvement(self, op_name: str, old_j: float, new_j: float) -> None:
        if new_j < old_j:
            st = self._stats(op_name)
            st.improvements += 1
            if math.isfinite(old_j):
                st.total_gain += float(old_j - new_j)

    def check_budget(self) -> None:
        if self.fe_used >= self.max_fe:
            raise BudgetExhausted()
        if self.time_cap_s is not None and self.elapsed_s >= self.time_cap_s:
            raise BudgetExhausted()

    def evaluate(self, x: np.ndarray, op_name: str = "eval") -> Tuple[float, np.ndarray]:
        """Clip candidate to bounds, evaluate objective, log telemetry, and enforce exact FE cap."""
        self.check_budget()
        xc = self.clip(x)
        t0 = time.perf_counter()
        val = float(self._obj(xc))
        dt = time.perf_counter() - t0
        if not math.isfinite(val):
            val = math.inf

        self.fe_used += 1
        st = self._stats(op_name)
        st.evaluations += 1
        st.wall_time_s += dt

        prev_best = self.best_j
        improved_global = False
        if val < self.best_j:
            self.best_j = val
            self.best_x = xc.copy()
            improved_global = True
            st.global_best_improvements += 1
            if math.isfinite(prev_best):
                st.global_best_gain += float(prev_best - val)

        now = self.elapsed_s
        if (
            self.fe_used == 1
            or improved_global
            or self.fe_used % self.record_every == 0
            or self.fe_used == self.max_fe
        ):
            self.convergence_fe.append((self.fe_used, self.best_j))
            self.convergence_time.append((now, self.best_j))

        return val, xc

    def population_diversity(self, pop: np.ndarray) -> float:
        """Mean Euclidean distance of agents to the population centroid."""
        if pop.shape[0] <= 1:
            return 0.0
        centroid = np.mean(pop, axis=0)
        return float(np.mean(np.linalg.norm(pop - centroid, axis=1)))

    def finalize(
        self,
        algorithm: str,
        seed: int,
        hyperparams: Dict[str, Any],
        status: str = "ok",
        error: str = "",
    ) -> OptimizationResult:
        elapsed = self.elapsed_s
        if not self.convergence_fe or self.convergence_fe[-1][0] != self.fe_used:
            self.convergence_fe.append((self.fe_used, self.best_j))
            self.convergence_time.append((elapsed, self.best_j))
        return OptimizationResult(
            algorithm=algorithm,
            dim=self.dim,
            seed=seed,
            best_j=self.best_j,
            best_x=self.best_x.copy(),
            fe_used=self.fe_used,
            max_fe=self.max_fe,
            runtime_s=elapsed,
            convergence_fe=self.convergence_fe,
            convergence_time=self.convergence_time,
            operator_stats=self.operator_stats,
            phase_log=self.phase_log,
            hyperparams=hyperparams,
            status=status,
            error=error,
        )
