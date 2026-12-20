"""Faithful Newton-Raphson-Based Optimizer (NRBO) — Sowmya, Premkumar, & Jangir (2024).

Verified line-by-line against reference MATLAB code:
https://github.com/mpremme/Newton-Raphson-Based-Optimizer-NRBO- (NRBO.m, SearchRule.m)
with safe-division guards to guarantee zero NaN/Inf.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .base import BudgetExhausted, EvalBudgetTracker, OptimizationResult

_SAFE_EPS = 1e-12


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    safe_den = np.where(np.abs(den) < _SAFE_EPS, np.where(den >= 0.0, _SAFE_EPS, -_SAFE_EPS), den)
    return num / safe_den


def newton_raphson_search_rule(
    best_pos: np.ndarray,
    worst_pos: np.ndarray,
    pos: np.ndarray,
    rho: np.ndarray,
    rng: np.random.Generator,
    flag: int = 1,
    step_clip: Optional[float] = None,
) -> np.ndarray:
    """Exact SearchRule.m from Sowmya et al. (2024) with numerical safety guard.

    When ``step_clip`` is provided (Random-Key bounded adaptation), clips each NRSR step
    to ``[-step_clip, +step_clip]`` to prevent saturation to unit-cube boundaries.
    """
    dim = pos.size
    del_x = rng.random(dim) * np.abs(best_pos - pos)

    # Initial Newton-Raphson step
    nrsr0 = float(rng.standard_normal()) * _safe_divide(
        (best_pos - worst_pos) * del_x,
        2.0 * (best_pos + worst_pos - 2.0 * pos),
    )
    if step_clip is not None:
        nrsr0 = np.clip(nrsr0, -step_clip, step_clip)

    if flag == 1:
        xa = pos - nrsr0 + rho
    else:
        xa = best_pos - nrsr0 + rho

    # Refined Newton-Raphson step (MATLAB mean(row_vec) is a scalar mean across dimensions)
    r1 = float(rng.random())
    r2 = float(rng.random())
    m = float(np.mean(xa + pos))
    yp = r1 * (m + r1 * del_x)
    yq = r2 * (m - r2 * del_x)
    step = float(rng.standard_normal()) * _safe_divide(
        (yp - yq) * del_x,
        2.0 * (yp + yq - 2.0 * pos),
    )
    if step_clip is not None:
        step = np.clip(step, -step_clip, step_clip)
    return step


def nrbo_candidate_move(
    pop: np.ndarray,
    idx: int,
    best_pos: np.ndarray,
    worst_pos: np.ndarray,
    delta: float,
    rng: np.random.Generator,
    tao_df: float = 0.6,
    use_nrsr: bool = True,
    use_tao: bool = True,
    pop_mean: np.ndarray | None = None,
    nrsr_step_clip: Optional[float] = None,
    rk_convex_blend: bool = False,
) -> Tuple[np.ndarray, str]:
    """Generate one NRBO trial position for agent ``pop[idx]``.

    Returns:
        (candidate_vector, operator_tag) where tag is ``"nrbo_tao"`` or ``"nrbo_nrsr"``.
    """
    n_pop, dim = pop.shape
    x_i = pop[idx]

    # Pick two distinct peer indices (different from idx when n_pop >= 3)
    if n_pop >= 3:
        pool = [k for k in range(n_pop) if k != idx]
        pair = rng.choice(pool, size=2, replace=False)
        a1_idx, a2_idx = int(pair[0]), int(pair[1])
    elif n_pop == 2:
        a1_idx, a2_idx = 0, 1
    else:
        a1_idx, a2_idx = 0, 0

    rho = float(rng.random()) * (best_pos - x_i) + float(rng.random()) * (pop[a1_idx] - pop[a2_idx])

    if use_nrsr:
        nrsr = newton_raphson_search_rule(
            best_pos, worst_pos, x_i, rho, rng=rng, flag=1, step_clip=nrsr_step_clip
        )
        x1 = x_i - nrsr + rho
        x2 = best_pos - nrsr + rho
        x3 = x_i - delta * (x2 - x1)
        if rk_convex_blend:
            # Convex combination preserves [0, 1] Random-Key relative ordering without upper-bound drift
            w = rng.random((3, dim))
            w /= np.sum(w, axis=0, keepdims=True)
            x_update = w[0] * x1 + w[1] * x2 + w[2] * x3
        else:
            a1 = rng.random(dim)
            a2 = rng.random(dim)
            x_update = a1 * (a1 * x1 + (1.0 - a2) * x2) + (1.0 - a2) * x3
    else:
        # TAO-only ablation mode (skips NRSR)
        x_update = x_i + rho

    if use_tao and float(rng.random()) < tao_df:
        theta1 = -1.0 + 2.0 * float(rng.random())
        theta2 = -0.5 + float(rng.random())
        beta = 1.0 if float(rng.random()) < 0.5 else 0.0
        u1 = beta * 3.0 * float(rng.random()) + (1.0 - beta)
        u2 = beta * float(rng.random()) + (1.0 - beta)
        mean_vec = pop_mean if pop_mean is not None else np.mean(pop, axis=0)
        base = x_update if u1 < 0.5 else best_pos
        x_tao = (
            base
            + theta1 * (u1 * best_pos - u2 * x_i)
            + theta2 * delta * (u1 * mean_vec - u2 * x_i)
        )
        return x_tao, "nrbo_tao"

    return x_update, "nrbo_nrsr"


def run_nrbo(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    pop_size: int = 30,
    tao_df: float = 0.6,
    use_nrsr: bool = True,
    use_tao: bool = True,
    nrsr_step_clip: Optional[float] = None,
    rk_convex_blend: bool = False,
    init_seeds: Optional[Sequence[np.ndarray]] = None,
) -> OptimizationResult:
    """Standalone NRBO minimizing ``objective_fn`` within exact ``max_fe``."""
    rng = np.random.default_rng(seed)
    pop_n = max(4, int(pop_size))
    tracker = EvalBudgetTracker(objective_fn, max_fe=max_fe, lb=lb, ub=ub, dim=dim)
    hyper = {
        "pop_size": pop_n,
        "tao_df": tao_df,
        "use_nrsr": use_nrsr,
        "use_tao": use_tao,
        "nrsr_step_clip": nrsr_step_clip,
        "rk_convex_blend": rk_convex_blend,
        "n_init_seeds": len(init_seeds) if init_seeds else 0,
    }

    try:
        pop = rng.uniform(tracker.lb, tracker.ub, size=(pop_n, dim))
        if init_seeds:
            for k, vec in enumerate(init_seeds[:pop_n]):
                pop[k] = tracker.clip(np.asarray(vec, dtype=np.float64))
        fit = np.full(pop_n, math.inf, dtype=np.float64)
        for i in range(pop_n):
            fit[i], pop[i] = tracker.evaluate(pop[i], op_name="init")

        best_idx = int(np.argmin(fit))
        worst_idx = int(np.argmax(fit))
        best_pos = pop[best_idx].copy()
        best_score = float(fit[best_idx])
        worst_pos = pop[worst_idx].copy()
        worst_score = float(fit[worst_idx])

        while tracker.remaining > 0:
            # Matches delta = (1 - (2 * it / MaxIt))^5 smoothly over FE budget
            delta = (1.0 - 2.0 * tracker.progress) ** 5
            pop_mean = np.mean(pop, axis=0)
            for i in range(pop_n):
                cand, tag = nrbo_candidate_move(
                    pop=pop,
                    idx=i,
                    best_pos=best_pos,
                    worst_pos=worst_pos,
                    delta=delta,
                    rng=rng,
                    tao_df=tao_df,
                    use_nrsr=use_nrsr,
                    use_tao=use_tao,
                    pop_mean=pop_mean,
                    nrsr_step_clip=nrsr_step_clip,
                    rk_convex_blend=rk_convex_blend,
                )
                tracker.record_invocation(tag)
                new_fit, xc = tracker.evaluate(cand, op_name=tag)
                if new_fit < fit[i]:
                    tracker.record_improvement(tag, float(fit[i]), new_fit)
                    pop[i] = xc
                    fit[i] = new_fit
                    if new_fit < best_score:
                        best_score = new_fit
                        best_pos = xc.copy()
                # Maintain accurate global worst
                worst_idx = int(np.argmax(fit))
                worst_score = float(fit[worst_idx])
                worst_pos = pop[worst_idx].copy()
                if new_fit > worst_score:
                    worst_score = new_fit
                    worst_pos = xc.copy()
    except BudgetExhausted:
        pass

    return tracker.finalize(algorithm="nrbo", seed=seed, hyperparams=hyper)
