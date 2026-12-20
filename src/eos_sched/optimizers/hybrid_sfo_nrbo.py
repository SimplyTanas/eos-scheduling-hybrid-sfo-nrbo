"""Hybrid SFO-NRBO (AB-F), Random Control (AB-R), and Budget-Matched Ablations (AB-Abl).

Implements the STEP 0 Section 5.2 comparison suite under an identical ``max_fe`` budget:
- ``sfo_nrbo`` (AB-F): SFO dual-population search + periodic/stagnation-triggered NRBO elite refinement.
- ``sfo_rand_ctrl`` (AB-R): Identical SFO + trigger + elite selection, replacing NRBO with matched random perturbation.
- ``sfo_nrbo_notao`` (AB-Abl-noTAO): AB-F with TAO disabled (DF=0, NRSR only).
- ``sfo_nrbo_nonrsr`` (AB-Abl-noNRSR): AB-F with NRSR disabled (TAO only).
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .base import BudgetExhausted, EvalBudgetTracker, OptimizationResult
from .nrbo import nrbo_candidate_move
from .sfo import SFOState, init_sfo_state, step_sfo_iteration, sync_sfo_elites


def _build_pooled_view(state: SFOState) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, int]]]:
    """Pool sailfish + sardines with back-references for greedy write-back."""
    n_sf = state.sf_pos.shape[0]
    n_s = state.s_pos.shape[0]
    refs: List[Tuple[str, int]] = [("sf", i) for i in range(n_sf)] + [("s", j) for j in range(n_s)]
    pop = np.vstack([state.sf_pos, state.s_pos]) if n_s > 0 else state.sf_pos.copy()
    fit = np.concatenate([state.sf_fit, state.s_fit]) if n_s > 0 else state.sf_fit.copy()
    return pop, fit, refs


def _select_elite_indices(pop: np.ndarray, fit: np.ndarray, k: int) -> List[int]:
    """Select up to k best near-unique individuals from pooled population."""
    order = np.argsort(fit)
    selected: List[int] = []
    for idx in order:
        idx_int = int(idx)
        if not selected:
            selected.append(idx_int)
        else:
            dists = np.linalg.norm(pop[selected] - pop[idx_int], axis=1)
            if float(np.min(dists)) > 1e-6:
                selected.append(idx_int)
        if len(selected) >= k:
            break
    # Fill remaining slots if duplicates were skipped
    if len(selected) < min(k, len(order)):
        chosen_set = set(selected)
        for idx in order:
            idx_int = int(idx)
            if idx_int not in chosen_set:
                selected.append(idx_int)
                chosen_set.add(idx_int)
                if len(selected) >= k:
                    break
    return selected


def _write_back(state: SFOState, ref: Tuple[str, int], x: np.ndarray, f: float) -> None:
    grp, idx = ref
    if grp == "sf" and idx < state.sf_pos.shape[0]:
        if f < state.sf_fit[idx]:
            state.sf_pos[idx] = x
            state.sf_fit[idx] = f
    elif grp == "s" and idx < state.s_pos.shape[0]:
        if f < state.s_fit[idx]:
            state.s_pos[idx] = x
            state.s_fit[idx] = f


def _run_hybrid_core(
    algorithm_name: str,
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    n_sailfish: int = 8,
    n_sardines: int = 22,
    attack_a: float = 4.0,
    eps: float = 0.001,
    ap_decay_mode: str = "scaled",
    ap_scale_to_bounds: bool = True,
    min_sardines: int = 4,
    elite_size: int = 6,
    nrbo_interval: int = 3,
    nrbo_steps: int = 2,
    stagnation_limit: int = 2,
    tao_df: float = 0.6,
    refine_mode: str = "nrbo",  # "nrbo" | "random"
    use_nrsr: bool = True,
    use_tao: bool = True,
    rand_ctrl_sigma: float = 0.12,
    nrsr_step_clip: Optional[float] = None,
    rk_convex_blend: bool = False,
    init_seeds: Optional[Sequence[np.ndarray]] = None,
) -> OptimizationResult:
    rng = np.random.default_rng(seed)
    tracker = EvalBudgetTracker(objective_fn, max_fe=max_fe, lb=lb, ub=ub, dim=dim)
    span = float(ub - lb)
    hyper = {
        "n_sailfish": int(n_sailfish),
        "n_sardines": int(n_sardines),
        "attack_a": attack_a,
        "eps": eps,
        "ap_decay_mode": ap_decay_mode,
        "ap_scale_to_bounds": ap_scale_to_bounds,
        "elite_size": int(elite_size),
        "nrbo_interval": int(nrbo_interval),
        "nrbo_steps": int(nrbo_steps),
        "stagnation_limit": int(stagnation_limit),
        "tao_df": tao_df,
        "refine_mode": refine_mode,
        "use_nrsr": use_nrsr,
        "use_tao": use_tao,
        "rand_ctrl_sigma": rand_ctrl_sigma,
        "nrsr_step_clip": nrsr_step_clip,
        "rk_convex_blend": rk_convex_blend,
        "n_init_seeds": len(init_seeds) if init_seeds else 0,
    }

    try:
        state = init_sfo_state(rng, tracker, n_sailfish=n_sailfish, n_sardines=n_sardines, init_seeds=init_seeds)
        stagnation = 0
        last_best = tracker.best_j
        iters_since_refine = 0

        while tracker.remaining > 0:
            sfo_fe_start = tracker.fe_used
            sfo_best_before = tracker.best_j
            step_sfo_iteration(
                state=state,
                rng=rng,
                tracker=tracker,
                attack_a=attack_a,
                eps=eps,
                ap_decay_mode=ap_decay_mode,
                ap_scale_to_bounds=ap_scale_to_bounds,
                min_sardines=min_sardines,
                initial_sardines=n_sardines,
            )
            iters_since_refine += 1

            if tracker.best_j < last_best - 1e-12:
                stagnation = 0
                last_best = tracker.best_j
            else:
                stagnation += 1

            tracker.phase_log.append(
                {
                    "iter": state.iteration,
                    "phase": "sfo",
                    "fe_start": sfo_fe_start,
                    "fe_end": tracker.fe_used,
                    "best_before": sfo_best_before,
                    "best_after": tracker.best_j,
                    "improved": tracker.best_j < sfo_best_before - 1e-12,
                }
            )

            should_refine = (iters_since_refine >= nrbo_interval) or (stagnation >= stagnation_limit)
            if should_refine and tracker.remaining > 0:
                iters_since_refine = 0
                stagnation = 0
                ref_fe_start = tracker.fe_used
                ref_best_before = tracker.best_j

                pop, fit, refs = _build_pooled_view(state)
                div_before = tracker.population_diversity(pop)
                elite_idxs = _select_elite_indices(pop, fit, k=max(1, int(elite_size)))
                best_idx = int(np.argmin(fit))
                worst_idx = int(np.argmax(fit))
                best_pos = pop[best_idx].copy()
                best_score = float(fit[best_idx])
                worst_pos = pop[worst_idx].copy()
                worst_score = float(fit[worst_idx])

                delta = (1.0 - 2.0 * tracker.progress) ** 5
                # Scale perturbation smoothly with progress for AB-R fair comparison
                ctrl_sigma = rand_ctrl_sigma * span * max(0.15, 1.0 - 0.8 * tracker.progress)

                for _step in range(max(1, int(nrbo_steps))):
                    pop_mean = np.mean(pop, axis=0)
                    for idx in elite_idxs:
                        if refine_mode == "nrbo":
                            cand, tag = nrbo_candidate_move(
                                pop=pop,
                                idx=idx,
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
                        else:
                            # AB-R matched random elite perturbation control
                            tag = "rand_ctrl"
                            cand = pop[idx] + rng.normal(0.0, ctrl_sigma, size=dim)

                        tracker.record_invocation(tag)
                        new_fit, xc = tracker.evaluate(cand, op_name=tag)
                        if new_fit < fit[idx]:
                            tracker.record_improvement(tag, float(fit[idx]), new_fit)
                            pop[idx] = xc
                            fit[idx] = new_fit
                            _write_back(state, refs[idx], xc, new_fit)
                            if new_fit < best_score:
                                best_score = new_fit
                                best_pos = xc.copy()
                        if new_fit > worst_score:
                            worst_score = new_fit
                            worst_pos = xc.copy()

                sync_sfo_elites(state)
                last_best = min(last_best, tracker.best_j)
                div_after = tracker.population_diversity(pop)
                tracker.phase_log.append(
                    {
                        "iter": state.iteration,
                        "phase": refine_mode,
                        "fe_start": ref_fe_start,
                        "fe_end": tracker.fe_used,
                        "best_before": ref_best_before,
                        "best_after": tracker.best_j,
                        "improved": tracker.best_j < ref_best_before - 1e-12,
                        "diversity_before": round(div_before, 5),
                        "diversity_after": round(div_after, 5),
                    }
                )
    except BudgetExhausted:
        pass

    return tracker.finalize(algorithm=algorithm_name, seed=seed, hyperparams=hyper)


def run_sfo_nrbo(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    **kwargs,
) -> OptimizationResult:
    """Proposed hybrid SFO-NRBO (AB-F)."""
    return _run_hybrid_core("sfo_nrbo", objective_fn, dim, max_fe, seed=seed, lb=lb, ub=ub, refine_mode="nrbo", **kwargs)


def run_sfo_random_control(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    **kwargs,
) -> OptimizationResult:
    """Hybrid control (AB-R): SFO + matched random elite perturbation."""
    return _run_hybrid_core(
        "sfo_rand_ctrl", objective_fn, dim, max_fe, seed=seed, lb=lb, ub=ub, refine_mode="random", **kwargs
    )


def run_sfo_nrbo_notao(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    **kwargs,
) -> OptimizationResult:
    """Ablation AB-Abl-noTAO: SFO + NRSR only (TAO disabled)."""
    kwargs.pop("use_tao", None)
    kwargs.pop("tao_df", None)
    return _run_hybrid_core(
        "sfo_nrbo_notao",
        objective_fn,
        dim,
        max_fe,
        seed=seed,
        lb=lb,
        ub=ub,
        refine_mode="nrbo",
        use_nrsr=True,
        use_tao=False,
        tao_df=0.0,
        **kwargs,
    )


def run_sfo_nrbo_nonrsr(
    objective_fn: Callable[[np.ndarray], float],
    dim: int,
    max_fe: int,
    seed: int = 0,
    lb: float = 0.0,
    ub: float = 1.0,
    **kwargs,
) -> OptimizationResult:
    """Ablation AB-Abl-noNRSR: SFO + TAO only (NRSR disabled)."""
    kwargs.pop("use_nrsr", None)
    kwargs.pop("tao_df", None)
    return _run_hybrid_core(
        "sfo_nrbo_nonrsr",
        objective_fn,
        dim,
        max_fe,
        seed=seed,
        lb=lb,
        ub=ub,
        refine_mode="nrbo",
        use_nrsr=False,
        use_tao=True,
        tao_df=1.0,
        **kwargs,
    )
