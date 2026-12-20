"""Tests for GreedyDecoder, Random-Key encoding, validator, and exact toy verification."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from eos_sched.data_io import load_scenario
from eos_sched.decoder import GreedyDecoder
from eos_sched.metrics import compute_metrics
from eos_sched.models import Assignment, Schedule
from eos_sched.scenario_gen import build_toy_manual_scenario
from eos_sched.toy_benchmarks import brute_force_best_order
from eos_sched.validator import validate_schedule

ROOT = Path(__file__).resolve().parents[1]


def test_random_key_manual_walkthrough() -> None:
    """Matches docs/algorithm_verification.md manual example: T3 -> T5 -> T1 -> T4 -> T2."""
    sc = build_toy_manual_scenario()
    dec = GreedyDecoder(sc)
    keys = np.array([0.42, 0.15, 0.91, 0.37, 0.78])
    order = dec.keys_to_order(keys)
    assert order == [2, 4, 0, 3, 1]


def test_decoder_matches_brute_force_and_profit_only_fast_path() -> None:
    sc = build_toy_manual_scenario()
    dec = GreedyDecoder(sc)
    opt_tp, opt_perm, opt_sched = brute_force_best_order(sc)
    vres = validate_schedule(sc, opt_sched)
    assert vres.is_feasible, vres.violations
    assert opt_tp >= 23.0

    # Verify evaluate_profit_only is bit-identical to decode_keys().total_profit across 50 random vectors
    rng = np.random.default_rng(123)
    for _ in range(50):
        k = rng.random(sc.n_tasks)
        sched = dec.decode_keys(k)
        v = validate_schedule(sc, sched)
        assert v.is_feasible, v.violations
        assert v.constraint_violation == 0.0
        assert abs(dec.evaluate_profit_only(k) - sched.total_profit) < 1e-9

    # Ensure optimal permutation yields exact optimal profit
    keys_opt = np.zeros(sc.n_tasks)
    for rank, tidx in enumerate(opt_perm):
        keys_opt[tidx] = 1.0 - rank * 0.1
    assert abs(dec.decode_keys(keys_opt).total_profit - opt_tp) < 1e-9


def test_validator_catches_all_four_core_constraints() -> None:
    sc = build_toy_manual_scenario()

    # 1. Visibility violation (outside window)
    bad_vis = Schedule([Assignment("T1", "SAT-01", 1, 50.0, 110.0, 5.0)])
    r_vis = validate_schedule(sc, bad_vis)
    assert not r_vis.is_feasible
    assert r_vis.counts["visibility"] >= 1

    # 2. Uniqueness violation (duplicate task)
    bad_uniq = Schedule(
        [
            Assignment("T1", "SAT-01", 1, 0.0, 60.0, 5.0),
            Assignment("T1", "SAT-02", 6, 10.0, 70.0, 5.0),
        ]
    )
    r_uniq = validate_schedule(sc, bad_uniq)
    assert not r_uniq.is_feasible
    assert r_uniq.counts["uniqueness"] == 1

    # 3. Non-overlap violation (same sat overlapping)
    bad_ov = Schedule(
        [
            Assignment("T1", "SAT-01", 1, 0.0, 60.0, 5.0),
            Assignment("T2", "SAT-01", 2, 40.0, 100.0, 9.0),
        ]
    )
    r_ov = validate_schedule(sc, bad_ov)
    assert not r_ov.is_feasible
    assert r_ov.counts["non_overlap"] == 1

    # 4. Transition time violation (non-overlapping but gap < tau = 5 + |5 - (-5)|/2 = 10s)
    bad_tr = Schedule(
        [
            Assignment("T3", "SAT-01", 3, 0.0, 60.0, 6.0),
            Assignment("T4", "SAT-01", 4, 65.0, 125.0, 6.0),  # gap 5s < required 10s
        ]
    )
    r_tr = validate_schedule(sc, bad_tr)
    assert not r_tr.is_feasible
    assert r_tr.counts["transition_time"] == 1

    # Gap 15s >= 10s is feasible
    good_tr = Schedule(
        [
            Assignment("T3", "SAT-01", 3, 0.0, 60.0, 6.0),
            Assignment("T4", "SAT-01", 4, 75.0, 135.0, 6.0),
        ]
    )
    assert validate_schedule(sc, good_tr).is_feasible


def test_all_generated_scenarios_decode_feasibly() -> None:
    scen_dir = ROOT / "data" / "scenarios"
    paths = sorted(p for p in scen_dir.glob("*.json") if p.name != "manifest.json")
    assert len(paths) == 12
    rng = np.random.default_rng(7)
    for p in paths:
        sc = load_scenario(p)
        dec = GreedyDecoder(sc)
        keys = rng.random(sc.n_tasks)
        sched = dec.decode_keys(keys)
        v = validate_schedule(sc, sched)
        assert v.is_feasible, f"{sc.scenario_id}: {v.violations[:3]}"
        m = compute_metrics(sc, sched, fe_used=1)
        assert 0.0 < m.completion_rate <= 1.0
        assert 0.0 <= m.balance_degree <= 1.0
        assert 0.0 <= m.timeliness_score <= 1.0
        assert abs(m.objective_j + m.task_profit) < 1e-9
