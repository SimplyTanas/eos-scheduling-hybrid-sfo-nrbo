"""Pre-registered multi-seed experiment runner with exact FE accounting and raw logging."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy

from ..data_io import export_schedule_json, load_scenario
from ..decoder import GreedyDecoder
from ..metrics import compute_metrics
from ..optimizers import run_algorithm_on_scenario
from ..validator import validate_schedule


def _git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _environment_info() -> Dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _interp_curve(points: List[Tuple[float, float]], grid: np.ndarray) -> List[float]:
    """Step-function (zero-order hold) interpolation of monotonic best-so-far curve onto grid."""
    if not points:
        return [float("nan")] * len(grid)
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    idxs = np.searchsorted(xs, grid, side="right") - 1
    out = np.empty(len(grid), dtype=np.float64)
    for k, idx in enumerate(idxs):
        if idx < 0:
            out[k] = ys[0]
        else:
            out[k] = ys[idx]
    return [round(float(v), 4) for v in out]


def _execute_single_task(payload: Dict[str, Any]) -> Dict[str, Any]:
    scen_path = Path(payload["scenario_path"])
    algo = payload["algorithm"]
    seed = int(payload["seed"])
    max_fe = int(payload["max_fe"])
    hyperparams = dict(payload.get("hyperparams", {}))
    fe_grid = np.asarray(payload["fe_grid"], dtype=np.float64)

    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        sc = load_scenario(scen_path)
        dec = GreedyDecoder(sc)
        res = run_algorithm_on_scenario(algo, sc, max_fe=max_fe, seed=seed, hyperparams=hyperparams, decoder=dec)
        sched = dec.decode_keys(res.best_x)
        vres = validate_schedule(sc, sched)
        metrics = compute_metrics(sc, sched, runtime_s=res.runtime_s, fe_used=res.fe_used, skip_validation=True)
        op_dict = {k: v.to_dict() for k, v in res.operator_stats.items()}
        curve_fe_profit = [(-j) for j in _interp_curve(res.convergence_fe, fe_grid)]
        # Also keep raw time-based checkpoints (downsampled) for wall-clock convergence plots
        raw_time = [[round(float(t), 5), round(float(-j), 4)] for t, j in res.convergence_time]
        if len(raw_time) > 80:
            keep = np.unique(np.linspace(0, len(raw_time) - 1, 80, dtype=int))
            raw_time = [raw_time[i] for i in keep]

        # Ensure profit agrees with decoded schedule
        best_profit = float(sched.total_profit)
        return {
            "row": {
                "timestamp": ts,
                "instance": sc.scenario_id,
                "split": sc.split,
                "scale": sc.scale,
                "n_satellites": sc.n_satellites,
                "n_tasks": sc.n_tasks,
                "n_windows": sc.n_windows,
                "algorithm": algo,
                "seed": seed,
                "max_fe": max_fe,
                "fe_used": res.fe_used,
                "best_j": round(-best_profit, 4),
                "task_profit": round(best_profit, 4),
                "total_possible_profit": round(metrics.total_possible_profit, 4),
                "profit_ratio": round(metrics.profit_ratio, 6),
                "n_scheduled": metrics.n_scheduled,
                "completion_rate": round(metrics.completion_rate, 6),
                "balance_degree": round(metrics.balance_degree, 6),
                "timeliness_metric": round(metrics.timeliness_metric, 6),
                "timeliness_score": round(metrics.timeliness_score, 6),
                "runtime_s": round(res.runtime_s, 6),
                "is_feasible": int(vres.is_feasible),
                "constraint_violation": round(vres.constraint_violation, 8),
                "status": res.status,
                "error": res.error,
                "hyperparams_json": json.dumps(res.hyperparams, sort_keys=True),
            },
            "op_rows": [
                {
                    "instance": sc.scenario_id,
                    "split": sc.split,
                    "scale": sc.scale,
                    "algorithm": algo,
                    "seed": seed,
                    "operator": op_name,
                    "evaluations": st["evaluations"],
                    "invocations": st["invocations"],
                    "improvements": st["improvements"],
                    "global_best_improvements": st["global_best_improvements"],
                    "total_gain": round(st["total_gain"], 6),
                    "global_best_gain": round(st["global_best_gain"], 6),
                    "gain_per_eval": round(st["gain_per_eval"], 6),
                    "global_gain_per_eval": round(st["global_gain_per_eval"], 6),
                    "improve_rate": round(st["improve_rate"], 6),
                    "wall_time_s": round(st["wall_time_s"], 6),
                }
                for op_name, st in op_dict.items()
            ],
            "curve": {
                "instance": sc.scenario_id,
                "scale": sc.scale,
                "algorithm": algo,
                "seed": seed,
                "fe_grid": fe_grid.tolist(),
                "profit_at_fe": curve_fe_profit,
                "time_curve": raw_time,
                "runtime_s": round(res.runtime_s, 6),
                "best_profit": round(best_profit, 4),
            },
            "best_keys": res.best_x.tolist(),
            "best_profit": best_profit,
            "scenario_path": str(scen_path),
            "algo": algo,
            "instance": sc.scenario_id,
            "seed": seed,
        }
    except Exception as exc:
        return {
            "row": {
                "timestamp": ts,
                "instance": scen_path.stem,
                "split": "",
                "scale": "",
                "n_satellites": 0,
                "n_tasks": 0,
                "n_windows": 0,
                "algorithm": algo,
                "seed": seed,
                "max_fe": max_fe,
                "fe_used": 0,
                "best_j": float("nan"),
                "task_profit": float("nan"),
                "total_possible_profit": float("nan"),
                "profit_ratio": float("nan"),
                "n_scheduled": 0,
                "completion_rate": float("nan"),
                "balance_degree": float("nan"),
                "timeliness_metric": float("nan"),
                "timeliness_score": float("nan"),
                "runtime_s": 0.0,
                "is_feasible": 0,
                "constraint_violation": float("nan"),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "hyperparams_json": json.dumps(hyperparams, sort_keys=True),
            },
            "op_rows": [],
            "curve": None,
            "best_keys": None,
            "best_profit": float("-inf"),
            "scenario_path": str(scen_path),
            "algo": algo,
            "instance": scen_path.stem,
            "seed": seed,
        }


def run_protocol(
    protocol_path: str | Path,
    repo_root: str | Path,
    out_dir: str | Path,
    workers: int = 1,
    save_best_schedules: bool = True,
    progress_every: int = 25,
) -> Dict[str, Any]:
    """Run all (instance, algorithm, seed) pairs specified by a locked protocol JSON."""
    t_start = time.perf_counter()
    root = Path(repo_root)
    proto = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    scen_dir = root / proto.get("scenarios_dir", "data/scenarios")
    instance_ids: List[str] = list(proto["instance_ids"])
    algorithms: List[str] = list(proto["algorithms"])
    seeds: List[int] = [int(s) for s in proto["seeds"]]
    max_fe: int = int(proto["max_fe"])
    algo_hparams: Dict[str, Dict[str, Any]] = proto.get("hyperparams", {})
    n_grid = int(proto.get("convergence_grid_points", 41))
    fe_grid = np.unique(np.rint(np.linspace(1, max_fe, n_grid)).astype(int))

    tasks: List[Dict[str, Any]] = []
    for inst in instance_ids:
        spath = scen_dir / f"{inst}.json"
        if not spath.exists():
            raise FileNotFoundError(f"Scenario file not found: {spath}")
        for algo in algorithms:
            # Deterministic greedy heuristics only need seed 0
            algo_seeds = [seeds[0]] if algo.startswith("greedy") else seeds
            for seed in algo_seeds:
                tasks.append(
                    {
                        "scenario_path": str(spath),
                        "algorithm": algo,
                        "seed": seed,
                        "max_fe": max_fe,
                        "hyperparams": algo_hparams.get(algo, {}),
                        "fe_grid": fe_grid.tolist(),
                    }
                )

    raw_rows: List[Dict[str, Any]] = []
    op_rows: List[Dict[str, Any]] = []
    curves: List[Dict[str, Any]] = []
    best_track: Dict[Tuple[str, str], Tuple[float, List[float], str, int]] = {}

    total = len(tasks)
    done = 0
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_execute_single_task, t) for t in tasks]
            for fut in as_completed(futs):
                out = fut.result()
                raw_rows.append(out["row"])
                op_rows.extend(out["op_rows"])
                if out["curve"] is not None:
                    curves.append(out["curve"])
                if out["best_keys"] is not None:
                    key = (out["instance"], out["algo"])
                    if key not in best_track or out["best_profit"] > best_track[key][0]:
                        best_track[key] = (out["best_profit"], out["best_keys"], out["scenario_path"], out["seed"])
                done += 1
                if done % progress_every == 0 or done == total:
                    print(f"[{proto.get('protocol_version', 'run')}] {done}/{total} runs done ({time.perf_counter()-t_start:.1f}s)", flush=True)
    else:
        for t in tasks:
            out = _execute_single_task(t)
            raw_rows.append(out["row"])
            op_rows.extend(out["op_rows"])
            if out["curve"] is not None:
                curves.append(out["curve"])
            if out["best_keys"] is not None:
                key = (out["instance"], out["algo"])
                if key not in best_track or out["best_profit"] > best_track[key][0]:
                    best_track[key] = (out["best_profit"], out["best_keys"], out["scenario_path"], out["seed"])
            done += 1
            if done % progress_every == 0 or done == total:
                print(f"[{proto.get('protocol_version', 'run')}] {done}/{total} runs done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Sort deterministically for clean diffs & reproducibility
    raw_rows.sort(key=lambda r: (r["instance"], r["algorithm"], r["seed"]))
    op_rows.sort(key=lambda r: (r["instance"], r["algorithm"], r["seed"], r["operator"]))
    curves.sort(key=lambda c: (c["instance"], c["algorithm"], c["seed"]))

    # Save raw CSV
    runs_csv = target / "runs_raw.csv"
    if raw_rows:
        with runs_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    # Save operator stats CSV
    ops_csv = target / "operator_stats_raw.csv"
    if op_rows:
        with ops_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(op_rows[0].keys()))
            writer.writeheader()
            writer.writerows(op_rows)

    # Save convergence curves JSONL
    curves_jsonl = target / "convergence_curves.jsonl"
    with curves_jsonl.open("w", encoding="utf-8") as f:
        for c in curves:
            f.write(json.dumps(c) + "\n")

    # Save best schedules per (instance, algo) for offline inspection & dashboard
    if save_best_schedules and best_track:
        sched_dir = target / "best_schedules"
        sched_dir.mkdir(parents=True, exist_ok=True)
        cache: Dict[str, Any] = {}
        for (inst, algo), (profit, keys, spath, best_seed) in sorted(best_track.items()):
            if spath not in cache:
                cache[spath] = load_scenario(spath)
            sc = cache[spath]
            sched = GreedyDecoder(sc).decode_keys(keys)
            export_schedule_json(
                sc,
                sched,
                sched_dir / f"{inst}__{algo}.json",
                extra={"algorithm": algo, "best_seed": best_seed, "max_fe": max_fe},
            )

    total_wall = time.perf_counter() - t_start
    n_errors = sum(1 for r in raw_rows if r["status"] != "ok")
    n_infeasible = sum(1 for r in raw_rows if r["status"] == "ok" and r["is_feasible"] != 1)
    meta = {
        "protocol_version": proto.get("protocol_version", "unknown"),
        "protocol_file": str(Path(protocol_path).name),
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "code_commit": _git_commit(root),
        "environment": _environment_info(),
        "instance_ids": instance_ids,
        "algorithms": algorithms,
        "seeds": seeds,
        "max_fe": max_fe,
        "hyperparams": algo_hparams,
        "total_runs": len(raw_rows),
        "errors": n_errors,
        "infeasible_runs": n_infeasible,
        "wall_time_s": round(total_wall, 3),
        "workers": workers,
    }
    (target / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
