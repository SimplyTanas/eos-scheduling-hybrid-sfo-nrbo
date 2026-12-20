"""Tests for canonical scenario IO, EOS-Bench JSON adapter, and CSV/JSON schedule export."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from eos_sched.data_io import (
    export_schedule_csv,
    export_schedule_json,
    load_eos_bench_dict,
    load_scenario,
    save_scenario,
    schedule_from_csv,
)
from eos_sched.decoder import GreedyDecoder
from eos_sched.scenario_gen import build_toy_manual_scenario
from eos_sched.validator import validate_schedule


def test_canonical_roundtrip_and_schedule_export(tmp_path: Path) -> None:
    sc = build_toy_manual_scenario()
    sc_path = save_scenario(sc, tmp_path / "toy.json")
    sc2 = load_scenario(sc_path)
    assert sc2.scenario_id == sc.scenario_id
    assert sc2.n_tasks == sc.n_tasks
    assert sc2.n_windows == sc.n_windows

    sched = GreedyDecoder(sc2).decode_keys(np.array([0.8, 0.9, 0.2, 0.5, 0.7]))
    csv_path = export_schedule_csv(sc2, sched, tmp_path / "out.csv")
    json_path = export_schedule_json(sc2, sched, tmp_path / "out.json")
    assert csv_path.exists() and json_path.exists()

    sched_back = schedule_from_csv(csv_path, scenario_id=sc2.scenario_id)
    assert validate_schedule(sc2, sched_back).is_feasible
    assert abs(sched_back.total_profit - sched.total_profit) < 1e-9


def test_eos_bench_json_adapter() -> None:
    raw = {
        "scenario_id": "Scenario_EOSBench_Sample",
        "start_time": "2025-11-18T12:00:00Z",
        "end_time": "2025-11-18T14:00:00Z",
        "satellites": [{"id": "ALOS-2_39766", "maneuverability_type": "agile", "slew_rate_deg_per_s": 1.5}],
        "missions": [
            {
                "id": "M001",
                "lat": 10.82,
                "lon": 106.63,
                "priority": 9,
                "required_duration": 30,
                "windows": [
                    {
                        "window_id": 101,
                        "satellite_id": "ALOS-2_39766",
                        "start_time": "2025-11-18T12:10:00Z",
                        "end_time": "2025-11-18T12:12:00Z",
                        "agile_data": {"roll": 12.0, "pitch": -3.0},
                    }
                ],
            }
        ],
    }
    sc = load_eos_bench_dict(raw)
    assert sc.n_satellites == 1 and sc.n_tasks == 1 and sc.n_windows == 1
    assert sc.windows[0].start_s == 600.0
    assert sc.windows[0].off_nadir_roll_deg == 12.0
    sched = GreedyDecoder(sc).decode_keys(np.array([1.0]))
    assert validate_schedule(sc, sched).is_feasible
    assert sched.total_profit == 9.0
