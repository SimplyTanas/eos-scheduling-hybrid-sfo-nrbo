"""Continuous Random-Key Genetic Algorithm (GA) baseline."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .base import BudgetExhausted, EvalBudgetTracker, OptimizationResult


def run_ga(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    pop_size: int = 30,
    crossover_rate: float = 0.9,
    mutation_rate: Optional[float] = None,
    mutation_sigma: float = 0.15,
    tournament_k: int = 3,
    n_elite: int = 2,
    blx_alpha: float = 0.3,
    init_seeds: Optional[Sequence[np.ndarray]] = None,
) -> OptimizationResult:
    """Real-coded Random-Key GA minimizing ``objective_fn`` within exact ``max_fe``."""
    rng = np.random.default_rng(seed)
    mut_rate = float(mutation_rate) if mutation_rate is not None else min(0.25, max(0.02, 2.0 / max(1, dim)))
    pop_n = max(4, int(pop_size))
    elite_n = max(1, min(int(n_elite), pop_n - 1))
    tk = max(2, min(int(tournament_k), pop_n))
    scale = float(ub - lb)

    tracker = EvalBudgetTracker(objective_fn, max_fe=max_fe, lb=lb, ub=ub, dim=dim)
    hyper = {
        "pop_size": pop_n,
        "crossover_rate": crossover_rate,
        "mutation_rate": round(mut_rate, 4),
        "mutation_sigma": mutation_sigma,
        "tournament_k": tk,
        "n_elite": elite_n,
        "blx_alpha": blx_alpha,
        "n_init_seeds": len(init_seeds) if init_seeds else 0,
    }

    try:
        pop = rng.uniform(lb, ub, size=(pop_n, dim))
        if init_seeds:
            for k, vec in enumerate(init_seeds[:pop_n]):
                pop[k] = np.clip(np.asarray(vec, dtype=np.float64), lb, ub)
        fit = np.full(pop_n, np.inf, dtype=np.float64)
        for i in range(pop_n):
            fit[i], pop[i] = tracker.evaluate(pop[i], op_name="init")

        while tracker.remaining > 0:
            tracker.record_invocation("ga_gen")
            order = np.argsort(fit)
            next_pop = pop[order[:elite_n]].copy()
            next_fit = fit[order[:elite_n]].copy()
            children = []
            parent_refs = []

            while len(children) < pop_n - elite_n:
                p1_cands = rng.choice(pop_n, size=tk, replace=False)
                p2_cands = rng.choice(pop_n, size=tk, replace=False)
                p1_idx = int(p1_cands[np.argmin(fit[p1_cands])])
                p2_idx = int(p2_cands[np.argmin(fit[p2_cands])])
                p1 = pop[p1_idx]
                p2 = pop[p2_idx]

                if rng.random() < crossover_rate:
                    lo = np.minimum(p1, p2)
                    hi = np.maximum(p1, p2)
                    span = hi - lo
                    c1 = rng.uniform(lo - blx_alpha * span, hi + blx_alpha * span)
                    c2 = rng.uniform(lo - blx_alpha * span, hi + blx_alpha * span)
                else:
                    c1 = p1.copy()
                    c2 = p2.copy()

                for child, pref in ((c1, fit[p1_idx]), (c2, fit[p2_idx])):
                    mask = rng.random(dim) < mut_rate
                    if np.any(mask):
                        child[mask] += rng.normal(0.0, mutation_sigma * scale, size=int(np.sum(mask)))
                    children.append(child)
                    parent_refs.append(float(pref))
                    if len(children) >= pop_n - elite_n:
                        break

            eval_pop = [next_pop[i] for i in range(elite_n)]
            eval_fit = [float(next_fit[i]) for i in range(elite_n)]
            for child, pref in zip(children, parent_refs):
                cf, xc = tracker.evaluate(child, op_name="ga_gen")
                tracker.record_improvement("ga_gen", pref, cf)
                eval_pop.append(xc)
                eval_fit.append(cf)

            pop = np.vstack(eval_pop)
            fit = np.asarray(eval_fit, dtype=np.float64)

    except BudgetExhausted:
        pass

    return tracker.finalize(algorithm="ga", seed=seed, hyperparams=hyper)
