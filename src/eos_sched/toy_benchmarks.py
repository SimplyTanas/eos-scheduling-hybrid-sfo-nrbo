"""Continuous, discrete, and exact EOS toy benchmarks for STEP 0.1 & 3.3 verification."""

from __future__ import annotations

import itertools
from typing import Callable, Dict, Tuple

import numpy as np

from .decoder import GreedyDecoder
from .models import Scenario, Schedule


def sphere(x: np.ndarray) -> float:
    """Unimodal Sphere: min 0 at x = 0."""
    return float(np.sum(x * x))


def make_shifted_sphere(shift: np.ndarray) -> Callable[[np.ndarray], float]:
    s = np.asarray(shift, dtype=np.float64)

    def _fn(x: np.ndarray) -> float:
        d = x - s
        return float(np.sum(d * d))

    return _fn


def rastrigin(x: np.ndarray) -> float:
    """Multimodal Rastrigin: min 0 at x = 0."""
    d = x.size
    return float(10.0 * d + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def onemax_random_key(bits_target: int | None = None) -> Callable[[np.ndarray], float]:
    """Discrete toy via thresholded Random-Key: minimize -(number of keys >= 0.5)."""

    def _fn(x: np.ndarray) -> float:
        n_ones = int(np.sum(x >= 0.5))
        if bits_target is not None:
            return float(abs(n_ones - bits_target))
        return float(-n_ones)

    return _fn


def brute_force_best_order(scenario: Scenario) -> Tuple[float, Tuple[int, ...], Schedule]:
    """Exact optimal over all task permutations for tiny scenarios (N <= 7)."""
    if scenario.n_tasks > 7:
        raise ValueError(f"Brute force supports N <= 7 tasks, got {scenario.n_tasks}")
    decoder = GreedyDecoder(scenario)
    best_tp = -1.0
    best_perm: Tuple[int, ...] = ()
    best_sched: Schedule | None = None
    for perm in itertools.permutations(range(scenario.n_tasks)):
        sched = decoder.decode_order(perm)
        if sched.total_profit > best_tp:
            best_tp = sched.total_profit
            best_perm = perm
            best_sched = sched
    assert best_sched is not None
    return best_tp, best_perm, best_sched


def knapsack_01_benchmark(values: np.ndarray, weights: np.ndarray, capacity: float) -> Tuple[Callable[[np.ndarray], float], float]:
    """Small 0-1 knapsack encoded via Random-Key greedy fill, plus exact DP optimum."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    cap_int = int(round(capacity))
    w_int = np.rint(w).astype(int)
    n = len(v)
    dp = np.zeros(cap_int + 1, dtype=np.float64)
    for i in range(n):
        wi = w_int[i]
        vi = v[i]
        for c in range(cap_int, wi - 1, -1):
            if dp[c - wi] + vi > dp[c]:
                dp[c] = dp[c - wi] + vi
    opt = float(dp[cap_int])

    def _obj(keys: np.ndarray) -> float:
        order = np.argsort(-keys, kind="mergesort")
        used = 0.0
        val = 0.0
        for idx in order:
            if used + w[idx] <= capacity + 1e-9:
                used += w[idx]
                val += v[idx]
        return -val

    return _obj, opt


TOY_CONTINUOUS_SUITE: Dict[str, Tuple[Callable[[np.ndarray], float], float, float, float]] = {
    "sphere": (sphere, -100.0, 100.0, 0.0),
    "rastrigin": (rastrigin, -5.12, 5.12, 0.0),
}
