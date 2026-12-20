"""Faithful Sailfish Optimizer (SFO) — Shadravan, Naji, & Bardsiri (2019), Eqs. (6)-(13)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from .base import BudgetExhausted, EvalBudgetTracker, OptimizationResult


@dataclass
class SFOState:
    """Mutable dual-population state shared by standalone SFO and hybrid SFO-NRBO."""

    sf_pos: np.ndarray
    sf_fit: np.ndarray
    s_pos: np.ndarray
    s_fit: np.ndarray
    elite_sf_pos: np.ndarray
    elite_sf_fit: float
    injured_s_pos: np.ndarray
    injured_s_fit: float
    iteration: int = 0
    captures_total: int = 0


def init_sfo_state(
    rng: np.random.Generator,
    tracker: EvalBudgetTracker,
    n_sailfish: int,
    n_sardines: int,
    init_seeds: Optional[Sequence[np.ndarray]] = None,
) -> SFOState:
    """Initialize sailfish & sardine populations uniformly in [lb, ub]^D (plus optional shared seeds)."""
    dim = tracker.dim
    n_sf = max(2, int(n_sailfish))
    n_s = max(2, int(n_sardines))

    sf_pos = rng.uniform(tracker.lb, tracker.ub, size=(n_sf, dim))
    s_pos = rng.uniform(tracker.lb, tracker.ub, size=(n_s, dim))
    if init_seeds:
        for k, vec in enumerate(init_seeds[: n_sf + n_s]):
            v = tracker.clip(np.asarray(vec, dtype=np.float64))
            if k < n_sf:
                sf_pos[k] = v
            else:
                s_pos[k - n_sf] = v

    sf_fit = np.full(n_sf, math.inf, dtype=np.float64)
    for i in range(n_sf):
        sf_fit[i], sf_pos[i] = tracker.evaluate(sf_pos[i], op_name="init")

    s_fit = np.full(n_s, math.inf, dtype=np.float64)
    for j in range(n_s):
        s_fit[j], s_pos[j] = tracker.evaluate(s_pos[j], op_name="init")

    esf_idx = int(np.argmin(sf_fit))
    inj_idx = int(np.argmin(s_fit))
    return SFOState(
        sf_pos=sf_pos,
        sf_fit=sf_fit,
        s_pos=s_pos,
        s_fit=s_fit,
        elite_sf_pos=sf_pos[esf_idx].copy(),
        elite_sf_fit=float(sf_fit[esf_idx]),
        injured_s_pos=s_pos[inj_idx].copy(),
        injured_s_fit=float(s_fit[inj_idx]),
    )


def sync_sfo_elites(state: SFOState) -> None:
    """Keep elite sailfish and injured sardine consistent after external updates."""
    if state.sf_pos.shape[0] > 0:
        esf_idx = int(np.argmin(state.sf_fit))
        if float(state.sf_fit[esf_idx]) < state.elite_sf_fit:
            state.elite_sf_fit = float(state.sf_fit[esf_idx])
            state.elite_sf_pos = state.sf_pos[esf_idx].copy()
    if state.s_pos.shape[0] > 0:
        inj_idx = int(np.argmin(state.s_fit))
        state.injured_s_fit = float(state.s_fit[inj_idx])
        state.injured_s_pos = state.s_pos[inj_idx].copy()


def step_sfo_iteration(
    state: SFOState,
    rng: np.random.Generator,
    tracker: EvalBudgetTracker,
    attack_a: float = 4.0,
    eps: float = 0.001,
    ap_decay_mode: str = "scaled",
    ap_scale_to_bounds: bool = True,
    min_sardines: int = 4,
    initial_sardines: int = 24,
) -> Tuple[int, float]:
    """Execute one full SFO iteration (Eqs. 6-13).

    Returns:
        (n_captures_this_iter, ap_raw)
    """
    state.iteration += 1
    dim = tracker.dim
    n_sf = state.sf_pos.shape[0]
    n_s = state.s_pos.shape[0]
    span = float(np.mean(tracker.ub - tracker.lb))

    # Eq. (8): Prey density PD
    pd = 1.0 - (n_sf / float(n_sf + max(1, n_s)))

    # Eq. (6)-(7): Attack-alternation update for sailfish
    tracker.record_invocation("sfo_sailfish")
    for i in range(n_sf):
        lam = 2.0 * float(rng.random()) * pd - pd
        r = float(rng.random())
        new_sf = state.elite_sf_pos - lam * (
            r * 0.5 * (state.elite_sf_pos + state.injured_s_pos) - state.sf_pos[i]
        )
        new_fit, xc = tracker.evaluate(new_sf, op_name="sfo_sailfish")
        old_fit = float(state.sf_fit[i])
        if new_fit < old_fit:
            tracker.record_improvement("sfo_sailfish", old_fit, new_fit)
        state.sf_pos[i] = xc
        state.sf_fit[i] = new_fit
        if new_fit < state.elite_sf_fit:
            state.elite_sf_fit = new_fit
            state.elite_sf_pos = xc.copy()

    # Eq. (10): Attack Power AP
    if ap_decay_mode == "paper":
        ap_raw = attack_a * (1.0 - (2.0 * state.iteration * eps))
    else:
        # Linearly decay AP from attack_a -> 0 across actual FE budget progress
        ap_raw = attack_a * (1.0 - tracker.progress)
    ap_clamped = max(0.0, ap_raw)

    # Bound-aware AP scaling prevents saturation at UB=1.0 in [0, 1]^D Random-Key search
    if ap_scale_to_bounds:
        ap_eff = (ap_clamped / max(1e-9, attack_a)) * (0.25 * span)
    else:
        ap_eff = ap_clamped

    # Eq. (9), (11)-(12): Sardine escape update
    tracker.record_invocation("sfo_sardine")
    ap_frac = min(1.0, ap_clamped / max(1e-9, attack_a)) if ap_scale_to_bounds else min(1.0, ap_clamped)
    if ap_raw >= 0.5:
        selected_s = np.arange(n_s)
        update_all_dims = True
    else:
        alpha = max(1, min(n_s, int(round(n_s * ap_frac))))
        beta = max(1, min(dim, int(round(dim * ap_frac))))
        selected_s = rng.choice(n_s, size=alpha, replace=False)
        update_all_dims = False

    for j in selected_s:
        j_int = int(j)
        old_s = state.s_pos[j_int]
        cand = old_s.copy()
        if update_all_dims:
            r_vec = rng.random(dim)
            cand = r_vec * (state.elite_sf_pos - old_s + ap_eff)
        else:
            dims = rng.choice(dim, size=beta, replace=False)
            r_vec = rng.random(beta)
            cand[dims] = r_vec * (state.elite_sf_pos[dims] - old_s[dims] + ap_eff)

        new_fit, xc = tracker.evaluate(cand, op_name="sfo_sardine")
        old_fit = float(state.s_fit[j_int])
        if new_fit < old_fit:
            tracker.record_improvement("sfo_sardine", old_fit, new_fit)
        state.s_pos[j_int] = xc
        state.s_fit[j_int] = new_fit

    # Eq. (13): Capture & replacement (sailfish moves to fitter sardine, captured sardine removed)
    captures = 0
    keep_mask = np.ones(n_s, dtype=bool)
    for j in range(n_s):
        sf_idx = j % n_sf
        if state.s_fit[j] < state.sf_fit[sf_idx]:
            tracker.record_improvement("sfo_capture", float(state.sf_fit[sf_idx]), float(state.s_fit[j]))
            state.sf_pos[sf_idx] = state.s_pos[j].copy()
            state.sf_fit[sf_idx] = state.s_fit[j]
            keep_mask[j] = False
            captures += 1
            if state.sf_fit[sf_idx] < state.elite_sf_fit:
                state.elite_sf_fit = float(state.sf_fit[sf_idx])
                state.elite_sf_pos = state.sf_pos[sf_idx].copy()

    if captures > 0:
        state.s_pos = state.s_pos[keep_mask]
        state.s_fit = state.s_fit[keep_mask]
        state.captures_total += captures

    # Guard against sardine population collapse on long runs
    if state.s_pos.shape[0] < max(2, min_sardines):
        need = max(2, initial_sardines // 2) - state.s_pos.shape[0]
        if need > 0:
            new_pos = rng.uniform(tracker.lb, tracker.ub, size=(need, dim))
            new_fit = np.full(need, math.inf, dtype=np.float64)
            for k in range(need):
                new_fit[k], new_pos[k] = tracker.evaluate(new_pos[k], op_name="sfo_respawn")
            if state.s_pos.shape[0] == 0:
                state.s_pos = new_pos
                state.s_fit = new_fit
            else:
                state.s_pos = np.vstack([state.s_pos, new_pos])
                state.s_fit = np.concatenate([state.s_fit, new_fit])

    sync_sfo_elites(state)
    return captures, ap_raw


def run_sfo(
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
    init_seeds: Optional[Sequence[np.ndarray]] = None,
) -> OptimizationResult:
    """Standalone Sailfish Optimizer (SFO) minimizing ``objective_fn`` within exact ``max_fe``."""
    rng = np.random.default_rng(seed)
    tracker = EvalBudgetTracker(objective_fn, max_fe=max_fe, lb=lb, ub=ub, dim=dim)
    hyper = {
        "n_sailfish": int(n_sailfish),
        "n_sardines": int(n_sardines),
        "pp_ratio": round(n_sailfish / float(max(1, n_sardines)), 3),
        "attack_a": attack_a,
        "eps": eps,
        "ap_decay_mode": ap_decay_mode,
        "ap_scale_to_bounds": ap_scale_to_bounds,
        "min_sardines": min_sardines,
        "n_init_seeds": len(init_seeds) if init_seeds else 0,
    }

    try:
        state = init_sfo_state(rng, tracker, n_sailfish=n_sailfish, n_sardines=n_sardines, init_seeds=init_seeds)
        while tracker.remaining > 0:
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
    except BudgetExhausted:
        pass

    return tracker.finalize(algorithm="sfo", seed=seed, hyperparams=hyper)
