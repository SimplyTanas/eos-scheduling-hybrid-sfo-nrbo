"""Unified optimizer registry for EOS scheduling experiments and dashboard."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np

from ..decoder import GreedyDecoder
from ..models import Scenario
from .base import BudgetExhausted, EvalBudgetTracker, OptimizationResult, OperatorStats
from .ga import run_ga
from .greedy import build_greedy_keys, run_greedy
from .hybrid_sfo_nrbo import (
    run_sfo_nrbo,
    run_sfo_nrbo_nonrsr,
    run_sfo_nrbo_notao,
    run_sfo_random_control,
)
from .nrbo import run_nrbo
from .sfo import run_sfo

CONTINUOUS_ALGORITHMS: Dict[str, Callable[..., OptimizationResult]] = {
    "ga": run_ga,
    "sfo": run_sfo,
    "nrbo": run_nrbo,
    "sfo_nrbo": run_sfo_nrbo,
    "sfo_rand_ctrl": run_sfo_random_control,
    "sfo_nrbo_notao": run_sfo_nrbo_notao,
    "sfo_nrbo_nonrsr": run_sfo_nrbo_nonrsr,
}

ALGORITHM_LABELS: Dict[str, str] = {
    "greedy": "Greedy (Priority)",
    "greedy_density": "Greedy (Value Density)",
    "greedy_earliest": "Greedy (Earliest Window)",
    "greedy_scarcity": "Greedy (Scarcity)",
    "ga": "GA (Random-Key)",
    "sfo": "SFO (Shadravan 2019)",
    "nrbo": "NRBO (Sowmya 2024)",
    "sfo_nrbo": "SFO-NRBO (Hybrid AB-F)",
    "sfo_rand_ctrl": "SFO-RandCtrl (AB-R)",
    "sfo_nrbo_notao": "SFO-NRBO (no TAO)",
    "sfo_nrbo_nonrsr": "SFO-NRBO (no NRSR)",
}


def run_algorithm_on_scenario(
    algorithm: str,
    scenario: Scenario,
    max_fe: int = 1200,
    seed: int = 0,
    hyperparams: Optional[Dict[str, Any]] = None,
    decoder: Optional[GreedyDecoder] = None,
) -> OptimizationResult:
    """Run any registered scheduler/metaheuristic on an EOS Scenario under exact max_fe."""
    dec = decoder if decoder is not None else GreedyDecoder(scenario)
    params = dict(hyperparams or {})

    if algorithm == "greedy":
        return run_greedy(scenario, decoder=dec, strategy="priority", seed=seed, max_fe=max_fe)
    if algorithm.startswith("greedy_"):
        return run_greedy(
            scenario,
            decoder=dec,
            strategy=algorithm.removeprefix("greedy_"),
            seed=seed,
            max_fe=max_fe,
        )

    fn = CONTINUOUS_ALGORITHMS.get(algorithm)
    if fn is None:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Valid: {list(ALGORITHM_LABELS.keys())}")

    # Fair shared heuristic seeding option (identical seed vectors for ALL algorithms when enabled)
    use_heuristic_init = bool(params.pop("use_heuristic_init", False))
    init_seeds = None
    if use_heuristic_init:
        init_seeds = [
            build_greedy_keys(scenario, strat)
            for strat in ("priority", "density", "earliest", "scarcity")
        ]

    return fn(
        objective_fn=dec.evaluate_objective,
        dim=scenario.n_tasks,
        max_fe=max_fe,
        seed=seed,
        lb=0.0,
        ub=1.0,
        init_seeds=init_seeds,
        **params,
    )


__all__ = [
    "ALGORITHM_LABELS",
    "BudgetExhausted",
    "CONTINUOUS_ALGORITHMS",
    "EvalBudgetTracker",
    "OperatorStats",
    "OptimizationResult",
    "run_algorithm_on_scenario",
    "run_ga",
    "run_greedy",
    "run_nrbo",
    "run_sfo",
    "run_sfo_nrbo",
    "run_sfo_nrbo_nonrsr",
    "run_sfo_nrbo_notao",
    "run_sfo_random_control",
]
