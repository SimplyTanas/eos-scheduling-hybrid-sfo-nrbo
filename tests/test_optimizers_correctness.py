"""Correctness tests for SFO, NRBO, GA, Hybrid SFO-NRBO, AB-R, and AB-Abl (STEP 0.1 & 3.3)."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from eos_sched.data_io import load_scenario
from eos_sched.decoder import GreedyDecoder
from eos_sched.optimizers import (
    run_algorithm_on_scenario,
    run_ga,
    run_nrbo,
    run_sfo,
    run_sfo_nrbo,
    run_sfo_nrbo_nonrsr,
    run_sfo_nrbo_notao,
    run_sfo_random_control,
)
from eos_sched.toy_benchmarks import knapsack_01_benchmark, make_shifted_sphere, sphere
from eos_sched.validator import validate_schedule

ROOT = Path(__file__).resolve().parents[1]


def test_continuous_sphere_and_shifted_sphere() -> None:
    """Verify SFO, NRBO, GA, and SFO-NRBO converge properly with zero NaN/Inf on Sphere & Shifted Sphere."""
    dim = 10
    lb, ub = -100.0, 100.0
    max_fe = 2500
    shift = np.linspace(-25.0, 25.0, dim)
    shifted = make_shifted_sphere(shift)

    for fn, name in ((sphere, "sphere"), (shifted, "shifted_sphere")):
        # Verify raw paper SFO (ap_scale_to_bounds=False, paper mode) and NRBO
        res_sfo = run_sfo(fn, dim, max_fe=max_fe, seed=42, lb=lb, ub=ub, ap_scale_to_bounds=False)
        res_nrbo = run_nrbo(fn, dim, max_fe=max_fe, seed=42, lb=lb, ub=ub)
        res_ga = run_ga(fn, dim, max_fe=max_fe, seed=42, lb=lb, ub=ub)
        res_hyb = run_sfo_nrbo(fn, dim, max_fe=max_fe, seed=42, lb=lb, ub=ub, ap_scale_to_bounds=False)

        for r in (res_sfo, res_nrbo, res_ga, res_hyb):
            assert r.status == "ok"
            assert math.isfinite(r.best_j), f"{r.algorithm} produced non-finite on {name}"
            assert np.all(np.isfinite(r.best_x))
            assert np.all(r.best_x >= lb) and np.all(r.best_x <= ub)
            assert r.fe_used == max_fe, f"{r.algorithm} fe_used={r.fe_used} != {max_fe}"
            # Monotonic best-so-far convergence curve
            vals = [v for _, v in r.convergence_fe]
            assert all(vals[i] <= vals[i - 1] + 1e-12 for i in range(1, len(vals)))

        # Must dramatically reduce from initial random Sphere value (~30000+)
        assert res_sfo.best_j < 1000.0, f"SFO poor on {name}: {res_sfo.best_j}"
        assert res_nrbo.best_j < 500.0, f"NRBO poor on {name}: {res_nrbo.best_j}"
        assert res_hyb.best_j < 500.0, f"SFO-NRBO poor on {name}: {res_hyb.best_j}"


def test_discrete_knapsack_random_key() -> None:
    values = np.array([10, 18, 12, 7, 15, 9, 20, 11], dtype=np.float64)
    weights = np.array([4, 7, 5, 3, 6, 4, 8, 5], dtype=np.float64)
    obj, opt_val = knapsack_01_benchmark(values, weights, capacity=18.0)

    res = run_sfo_nrbo(obj, dim=len(values), max_fe=600, seed=7, lb=0.0, ub=1.0)
    assert res.fe_used == 600
    assert -res.best_j >= 0.95 * opt_val, f"got {-res.best_j} vs DP opt {opt_val}"


def test_exact_budget_determinism_and_feasibility_on_eos() -> None:
    sc = load_scenario(ROOT / "data" / "scenarios" / "dev_small_01.json")
    dec = GreedyDecoder(sc)
    max_fe = 240

    algos = [
        "greedy",
        "greedy_density",
        "greedy_earliest",
        "greedy_scarcity",
        "ga",
        "sfo",
        "nrbo",
        "sfo_nrbo",
        "sfo_rand_ctrl",
        "sfo_nrbo_notao",
        "sfo_nrbo_nonrsr",
    ]
    for algo in algos:
        r1 = run_algorithm_on_scenario(algo, sc, max_fe=max_fe, seed=11, decoder=dec)
        r2 = run_algorithm_on_scenario(algo, sc, max_fe=max_fe, seed=11, decoder=dec)
        assert r1.best_j == r2.best_j, f"{algo} is not deterministic for identical seed"
        assert np.allclose(r1.best_x, r2.best_x)
        if algo.startswith("greedy"):
            assert r1.fe_used == 1
        else:
            assert r1.fe_used == max_fe, f"{algo} fe_used={r1.fe_used} != {max_fe}"
        sched = dec.decode_keys(r1.best_x)
        vres = validate_schedule(sc, sched)
        assert vres.is_feasible, f"{algo} produced infeasible schedule: {vres.violations}"
        assert abs(sched.total_profit + r1.best_j) < 1e-9


def test_ablation_and_control_operator_telemetry() -> None:
    obj = sphere
    r_ctrl = run_sfo_random_control(obj, dim=6, max_fe=300, seed=5, lb=-10.0, ub=10.0)
    r_notao = run_sfo_nrbo_notao(obj, dim=6, max_fe=300, seed=5, lb=-10.0, ub=10.0)
    r_nonrsr = run_sfo_nrbo_nonrsr(obj, dim=6, max_fe=300, seed=5, lb=-10.0, ub=10.0)

    assert "rand_ctrl" in r_ctrl.operator_stats
    assert "nrbo_tao" not in r_ctrl.operator_stats
    assert "nrbo_tao" not in r_notao.operator_stats
    assert "nrbo_nrsr" in r_notao.operator_stats
    assert "nrbo_nrsr" not in r_nonrsr.operator_stats
    assert "nrbo_tao" in r_nonrsr.operator_stats
    assert r_ctrl.fe_used == r_notao.fe_used == r_nonrsr.fe_used == 300
