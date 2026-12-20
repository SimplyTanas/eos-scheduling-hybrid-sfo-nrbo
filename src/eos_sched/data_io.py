"""Serialization helpers for canonical scenarios, EOS-Bench JSON adapter, and schedule export."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    Assignment,
    ObservationWindow,
    OrbitElements,
    Satellite,
    Scenario,
    Schedule,
    Task,
)


def _parse_iso(ts: str) -> datetime:
    s = (ts or "").strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def format_offset_iso(epoch_iso: str, offset_s: float) -> str:
    """Format horizon offset seconds as UTC ISO-8601 string."""
    dt = _parse_iso(epoch_iso) + timedelta(seconds=float(offset_s))
    return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def scenario_to_dict(scenario: Scenario) -> Dict[str, Any]:
    """Serialize canonical Scenario to JSON-compatible dict."""
    return {
        "schema": "eos_sched_v1",
        "scenario_id": scenario.scenario_id,
        "split": scenario.split,
        "scale": scenario.scale,
        "epoch_iso": scenario.epoch_iso,
        "horizon_s": scenario.horizon_s,
        "default_transition_s": scenario.default_transition_s,
        "metadata": scenario.metadata,
        "satellites": [asdict(s) for s in scenario.satellites],
        "tasks": [asdict(t) for t in scenario.tasks],
        "windows": [asdict(w) for w in scenario.windows],
    }


def scenario_from_dict(raw: Dict[str, Any]) -> Scenario:
    """Deserialize canonical Scenario dict."""
    satellites: List[Satellite] = []
    for s in raw["satellites"]:
        orb = OrbitElements(**s["orbit"]) if s.get("orbit") else None
        satellites.append(
            Satellite(
                id=s["id"],
                name=s.get("name", s["id"]),
                maneuverability_type=s.get("maneuverability_type", "agile"),
                slew_rate_deg_per_s=float(s.get("slew_rate_deg_per_s", 1.5)),
                stabilization_time_s=float(s.get("stabilization_time_s", 5.0)),
                max_off_nadir_deg=float(s.get("max_off_nadir_deg", 35.0)),
                swath_km=float(s.get("swath_km", 40.0)),
                color=s.get("color", "#38bdf8"),
                orbit=orb,
            )
        )

    tasks = [
        Task(
            id=t["id"],
            name=t.get("name", t["id"]),
            lat_deg=float(t["lat_deg"]),
            lon_deg=float(t["lon_deg"]),
            priority=float(t["priority"]),
            duration_s=float(t["duration_s"]),
            category=t.get("category", "general"),
        )
        for t in raw["tasks"]
    ]

    windows = [
        ObservationWindow(
            window_id=int(w["window_id"]),
            satellite_id=w["satellite_id"],
            task_id=w["task_id"],
            start_s=float(w["start_s"]),
            end_s=float(w["end_s"]),
            off_nadir_roll_deg=(
                float(w["off_nadir_roll_deg"]) if w.get("off_nadir_roll_deg") is not None else None
            ),
            off_nadir_pitch_deg=(
                float(w["off_nadir_pitch_deg"]) if w.get("off_nadir_pitch_deg") is not None else None
            ),
            orbit_number=int(w.get("orbit_number", 1)),
        )
        for w in raw["windows"]
    ]

    return Scenario(
        scenario_id=raw["scenario_id"],
        split=raw.get("split", "custom"),
        scale=raw.get("scale", "custom"),
        epoch_iso=raw.get("epoch_iso", "2026-12-01T00:00:00Z"),
        horizon_s=float(raw["horizon_s"]),
        satellites=satellites,
        tasks=tasks,
        windows=windows,
        default_transition_s=float(raw.get("default_transition_s", 15.0)),
        metadata=dict(raw.get("metadata", {})),
    )


def save_scenario(scenario: Scenario, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(scenario_to_dict(scenario), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_scenario(path: str | Path) -> Scenario:
    """Load canonical eos_sched_v1 JSON or native EOS-Bench scenario JSON."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if raw.get("schema") == "eos_sched_v1" or ("tasks" in raw and "windows" in raw):
        return scenario_from_dict(raw)
    return load_eos_bench_dict(raw, fallback_id=p.stem)


def load_eos_bench_dict(raw: Dict[str, Any], fallback_id: str = "eos_bench_scenario") -> Scenario:
    """Adapter for native Ethan19YQ/EOS-Bench scenario JSON format."""
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#60a5fa", "#f472b6", "#2dd4bf"]
    start_str = raw.get("start_time") or raw.get("scenario_start_time") or "2025-11-18T12:00:00Z"
    end_str = raw.get("end_time") or raw.get("scenario_end_time") or ""
    t0 = _parse_iso(start_str)
    horizon_s = (_parse_iso(end_str) - t0).total_seconds() if end_str else 86400.0

    sat_list: List[Satellite] = []
    for idx, s in enumerate(raw.get("satellites", [])):
        sid = str(s.get("id") or s.get("satellite_id") or f"SAT-{idx+1:02d}")
        sat_list.append(
            Satellite(
                id=sid,
                name=str(s.get("name", sid)),
                maneuverability_type=str(s.get("maneuverability_type", "agile")),
                slew_rate_deg_per_s=float(s.get("slew_rate_deg_per_s", 1.5)),
                stabilization_time_s=float(s.get("stabilization_time_s", 5.0)),
                color=palette[idx % len(palette)],
            )
        )

    tasks: List[Task] = []
    windows: List[ObservationWindow] = []
    win_id = 1
    missions = raw.get("missions") or raw.get("tasks_raw") or []
    for m in missions:
        tid = str(m.get("id") or m.get("mission_id"))
        lat = float(m.get("lat", m.get("latitude", 0.0)))
        lon = float(m.get("lon", m.get("longitude", 0.0)))
        prio = float(m.get("priority", m.get("profit", 1.0)))
        dur = float(m.get("required_duration", m.get("duration", 30.0)))
        tasks.append(Task(id=tid, name=str(m.get("name", tid)), lat_deg=lat, lon_deg=lon, priority=prio, duration_s=dur))

        for w in m.get("windows", m.get("observation_windows", [])):
            ws = (_parse_iso(w["start_time"]) - t0).total_seconds()
            we = (_parse_iso(w["end_time"]) - t0).total_seconds()
            if we - ws + 1e-9 < dur:
                continue
            roll, pitch = _extract_attitude(w)
            windows.append(
                ObservationWindow(
                    window_id=int(w.get("window_id", win_id)),
                    satellite_id=str(w["satellite_id"]),
                    task_id=tid,
                    start_s=ws,
                    end_s=we,
                    off_nadir_roll_deg=roll,
                    off_nadir_pitch_deg=pitch,
                    orbit_number=int(w.get("orbit_number", 1)),
                )
            )
            win_id += 1

    # Handle flat window list variant if present
    if not windows and "observation_windows" in raw:
        for w in raw["observation_windows"]:
            ws = (_parse_iso(w["start_time"]) - t0).total_seconds()
            we = (_parse_iso(w["end_time"]) - t0).total_seconds()
            roll, pitch = _extract_attitude(w)
            windows.append(
                ObservationWindow(
                    window_id=int(w.get("window_id", win_id)),
                    satellite_id=str(w["satellite_id"]),
                    task_id=str(w.get("mission_id") or w["task_id"]),
                    start_s=ws,
                    end_s=we,
                    off_nadir_roll_deg=roll,
                    off_nadir_pitch_deg=pitch,
                    orbit_number=int(w.get("orbit_number", 1)),
                )
            )
            win_id += 1

    return Scenario(
        scenario_id=str(raw.get("scenario_id", fallback_id)),
        split="external",
        scale="eos_bench",
        epoch_iso=t0.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z"),
        horizon_s=float(horizon_s),
        satellites=sat_list,
        tasks=tasks,
        windows=windows,
        default_transition_s=float(raw.get("default_transition_s", 15.0)),
        metadata={"source": "eos_bench_adapter"},
    )


def _extract_attitude(w: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    if "off_nadir_roll_deg" in w and "off_nadir_pitch_deg" in w:
        return float(w["off_nadir_roll_deg"]), float(w["off_nadir_pitch_deg"])
    agile = w.get("agile_data")
    if isinstance(agile, dict):
        r = agile.get("roll", agile.get("roll_angle"))
        p = agile.get("pitch", agile.get("pitch_angle"))
        if r is not None and p is not None:
            return float(r), float(p)
    return None, None


def schedule_to_records(scenario: Scenario, schedule: Schedule) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for a in sorted(schedule.assignments, key=lambda x: (x.satellite_id, x.start_s, x.window_id)):
        t = scenario.task_map.get(a.task_id)
        records.append(
            {
                "satellite_id": a.satellite_id,
                "task_id": a.task_id,
                "target_name": t.name if t else a.task_id,
                "window_id": a.window_id,
                "start_s": round(a.start_s, 3),
                "end_s": round(a.end_s, 3),
                "duration_s": round(a.end_s - a.start_s, 3),
                "start_iso": format_offset_iso(scenario.epoch_iso, a.start_s),
                "end_iso": format_offset_iso(scenario.epoch_iso, a.end_s),
                "priority": a.priority,
                "lat_deg": t.lat_deg if t else None,
                "lon_deg": t.lon_deg if t else None,
                "category": t.category if t else "general",
            }
        )
    return records


def export_schedule_csv(scenario: Scenario, schedule: Schedule, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = schedule_to_records(scenario, schedule)
    fieldnames = [
        "satellite_id",
        "task_id",
        "target_name",
        "window_id",
        "start_s",
        "end_s",
        "duration_s",
        "start_iso",
        "end_iso",
        "priority",
        "lat_deg",
        "lon_deg",
        "category",
    ]
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return p


def export_schedule_json(
    scenario: Scenario,
    schedule: Schedule,
    path: str | Path,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "epoch_iso": scenario.epoch_iso,
        "n_scheduled": schedule.n_scheduled,
        "total_profit": schedule.total_profit,
        "assignments": schedule_to_records(scenario, schedule),
    }
    if extra:
        payload["metadata"] = extra
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def schedule_from_csv(path: str | Path, scenario_id: str = "") -> Schedule:
    p = Path(path)
    assignments: List[Assignment] = []
    with p.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assignments.append(
                Assignment(
                    task_id=row["task_id"],
                    satellite_id=row["satellite_id"],
                    window_id=int(row["window_id"]),
                    start_s=float(row["start_s"]),
                    end_s=float(row["end_s"]),
                    priority=float(row["priority"]),
                )
            )
    return Schedule(assignments=assignments, scenario_id=scenario_id)
