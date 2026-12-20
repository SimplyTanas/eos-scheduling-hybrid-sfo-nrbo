"""Fair hyperparameter tuning on dev instances only (equal budget per method)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..data_io import load_scenario
from ..decoder import GreedyDecoder
from ..optimizers import run_algorithm_on_scenario


def tune_on_dev(
    dev_scenario_paths: List[Path],
    candidates_by_algo: Dict[str, List[Dict[str, Any]]],
    max_fe: int,
    seeds: List[int],
    out_path: str | Path,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate equal number of candidate configs per algorithm on dev instances only."""
    scenarios = [load_scenario(p) for p in dev_scenario_paths]
    decoders = {sc.scenario_id: GreedyDecoder(sc) for sc in scenarios}

    rows: List[Dict[str, Any]] = []
    best_by_algo: Dict[str, Dict[str, Any]] = {}

    for algo, configs in candidates_by_algo.items():
        best_score = -1e18
        best_cfg: Dict[str, Any] = {}
        for cid, cfg in enumerate(configs):
            profits: List[float] = []
            for sc in scenarios:
                for s in seeds:
                    res = run_algorithm_on_scenario(algo, sc, max_fe=max_fe, seed=s, hyperparams=cfg, decoder=decoders[sc.scenario_id])
                    profits.append(res.best_profit)
            med_p = float(np.median(profits))
            mean_p = float(np.mean(profits))
            rows.append(
                {
                    "algorithm": algo,
                    "config_id": cid,
                    "hyperparams_json": json.dumps(cfg, sort_keys=True),
                    "median_profit": round(med_p, 4),
                    "mean_profit": round(mean_p, 4),
                    "n_runs": len(profits),
                }
            )
            if med_p > best_score or (abs(med_p - best_score) <= 1e-9 and mean_p > best_cfg.get("_mean", -1e18)):
                best_score = med_p
                best_cfg = {"config": cfg, "median_profit": round(med_p, 4), "mean_profit": round(mean_p, 4), "_mean": mean_p}
        best_by_algo[algo] = {k: v for k, v in best_cfg.items() if k != "_mean"}

    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    with (op.parent / (op.stem + "_grid.csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    op.write_text(json.dumps(best_by_algo, indent=2), encoding="utf-8")
    return best_by_algo
