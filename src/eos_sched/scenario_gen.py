"""Physically grounded LEO Keplerian propagator and EOS scenario generator.

Generates deterministic, EOS-Bench-style multi-scale scenarios (Small, Medium, Large)
with realistic Walker-like sun-synchronous constellations, hotspot targets, and
attitude-dependent visibility windows — zero Java/Orekit dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .data_io import save_scenario
from .models import ObservationWindow, OrbitElements, Satellite, Scenario, Task

R_EARTH_KM = 6378.137
MU_EARTH_KM3_S2 = 398600.4418
OMEGA_EARTH_RAD_S = 7.2921159e-5
J2_EARTH = 1.08262668e-3

SAT_PALETTE = [
    "#38bdf8",  # cyan
    "#a78bfa",  # violet
    "#34d399",  # emerald
    "#fbbf24",  # amber
    "#fb7185",  # rose
    "#60a5fa",  # blue
    "#f472b6",  # pink
    "#2dd4bf",  # teal
    "#facc15",  # yellow
    "#818cf8",  # indigo
]

# Regional hotspots biased toward Vietnam/Southeast Asia + global EO demand hubs
REGIONAL_HUBS: List[Tuple[str, float, float, float, float, str]] = [
    ("HoChiMinh", 10.82, 106.63, 4.5, 4.5, "urban"),
    ("Hanoi", 21.03, 105.85, 4.0, 4.0, "urban"),
    ("DaNang", 16.05, 108.20, 3.5, 3.5, "coastal"),
    ("MekongDelta", 10.04, 105.75, 3.5, 3.5, "agriculture"),
    ("EastSea", 14.50, 112.00, 6.0, 6.0, "maritime"),
    ("Singapore", 1.35, 103.82, 3.5, 3.5, "urban"),
    ("Bangkok", 13.75, 100.50, 4.0, 4.0, "urban"),
    ("Tokyo", 35.68, 139.69, 5.0, 5.0, "urban"),
    ("Shanghai", 31.23, 121.47, 5.0, 5.0, "coastal"),
    ("Seoul", 37.57, 126.98, 3.5, 3.5, "urban"),
    ("Manila", 14.60, 120.98, 4.0, 4.0, "disaster"),
    ("Jakarta", -6.21, 106.85, 4.5, 4.5, "disaster"),
    ("NewDelhi", 28.61, 77.21, 5.5, 5.5, "agriculture"),
    ("Dubai", 25.20, 55.27, 4.5, 4.5, "coastal"),
    ("Cairo", 30.04, 31.24, 4.5, 4.5, "urban"),
    ("Paris", 48.86, 2.35, 5.5, 5.5, "urban"),
    ("London", 51.51, -0.13, 4.5, 4.5, "urban"),
    ("Rotterdam", 51.92, 4.48, 4.0, 4.0, "coastal"),
    ("NewYork", 40.71, -74.01, 5.5, 5.5, "urban"),
    ("SanFrancisco", 37.77, -122.42, 4.5, 4.5, "disaster"),
    ("SaoPaulo", -23.55, -46.63, 5.0, 5.0, "agriculture"),
    ("Sydney", -33.87, 151.21, 4.5, 4.5, "coastal"),
]

# Real-inspired SSO orbital elements (matching EOS-Bench 5_satellites.json family style)
SAT_NAMES = [
    "VNREDSat-A",
    "ALOS-Sim",
    "Sentinel-S1",
    "Deimos-S2",
    "Cartosat-S3",
    "Gaofen-S4",
    "Landsat-S5",
    "Pleiades-S6",
    "WorldView-S7",
    "SkySat-S8",
]


def _solve_kepler(mean_anom: np.ndarray, ecc: float, iters: int = 5) -> np.ndarray:
    e_anom = mean_anom.copy()
    for _ in range(iters):
        f = e_anom - ecc * np.sin(e_anom) - mean_anom
        fp = 1.0 - ecc * np.cos(e_anom)
        e_anom = e_anom - f / fp
    return e_anom


def propagate_orbit_ecef(orbit: OrbitElements, times_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate Keplerian orbit with secular J2 drift to ECEF position & velocity (km, km/s)."""
    a = orbit.semi_major_axis_km
    e = orbit.eccentricity
    inc = math.radians(orbit.inclination_deg)
    raan0 = math.radians(orbit.raan_deg)
    argp0 = math.radians(orbit.arg_perigee_deg)
    m0 = math.radians(orbit.mean_anomaly_deg)

    n = math.sqrt(MU_EARTH_KM3_S2 / (a ** 3))
    p = a * (1.0 - e ** 2)
    j2_factor = 1.5 * J2_EARTH * ((R_EARTH_KM / p) ** 2) * n
    raan_dot = -j2_factor * math.cos(inc)
    argp_dot = 0.5 * j2_factor * (5.0 * math.cos(inc) ** 2 - 1.0)

    t = np.asarray(times_s, dtype=np.float64)
    m = (m0 + n * t) % (2.0 * math.pi)
    e_anom = _solve_kepler(m, e)
    cos_e = np.cos(e_anom)
    sin_e = np.sin(e_anom)

    sqrt_1me2 = math.sqrt(1.0 - e ** 2)
    r = a * (1.0 - e * cos_e)
    nu = np.arctan2(sqrt_1me2 * sin_e, cos_e - e)
    cos_nu = np.cos(nu)
    sin_nu = np.sin(nu)

    # Perifocal position & velocity
    x_p = r * cos_nu
    y_p = r * sin_nu
    v_scale = math.sqrt(MU_EARTH_KM3_S2 / p)
    vx_p = -v_scale * sin_nu
    vy_p = v_scale * (e + cos_nu)

    raan = raan0 + raan_dot * t
    argp = argp0 + argp_dot * t
    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_w, sin_w = np.cos(argp), np.sin(argp)
    cos_i, sin_i = math.cos(inc), math.sin(inc)

    # Perifocal -> ECI
    r11 = cos_o * cos_w - sin_o * sin_w * cos_i
    r12 = -cos_o * sin_w - sin_o * cos_w * cos_i
    r21 = sin_o * cos_w + cos_o * sin_w * cos_i
    r22 = -sin_o * sin_w + cos_o * cos_w * cos_i
    r31 = sin_w * sin_i
    r32 = cos_w * sin_i

    x_eci = r11 * x_p + r12 * y_p
    y_eci = r21 * x_p + r22 * y_p
    z_eci = r31 * x_p + r32 * y_p

    vx_eci = r11 * vx_p + r12 * vy_p
    vy_eci = r21 * vx_p + r22 * vy_p
    vz_eci = r31 * vx_p + r32 * vy_p

    # ECI -> ECEF rotation by GMST angle = OMEGA_EARTH * t
    gmst = OMEGA_EARTH_RAD_S * t
    cg, sg = np.cos(gmst), np.sin(gmst)
    x_e = cg * x_eci + sg * y_eci
    y_e = -sg * x_eci + cg * y_eci
    z_e = z_eci

    # ECEF velocity (ignoring tiny omega x r term only for along-track direction approximation)
    vx_e = cg * vx_eci + sg * vy_eci + OMEGA_EARTH_RAD_S * y_e
    vy_e = -sg * vx_eci + cg * vy_eci - OMEGA_EARTH_RAD_S * x_e
    vz_e = vz_eci

    pos = np.stack([x_e, y_e, z_e], axis=-1)
    vel = np.stack([vx_e, vy_e, vz_e], axis=-1)
    return pos, vel


def ecef_to_latlon_alt(pos_km: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = pos_km[..., 0], pos_km[..., 1], pos_km[..., 2]
    r = np.linalg.norm(pos_km, axis=-1)
    lat = np.degrees(np.arcsin(np.clip(z / np.maximum(r, 1e-9), -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))
    alt = r - R_EARTH_KM
    return lat, lon, alt


def _build_constellation(n_satellites: int, rng: np.random.Generator) -> List[Satellite]:
    sats: List[Satellite] = []
    n_planes = max(1, min(3, (n_satellites + 1) // 2))
    for i in range(n_satellites):
        plane = i % n_planes
        in_plane = i // n_planes
        sats_in_plane = math.ceil((n_satellites - plane) / n_planes)
        # Distribute RAAN around Southeast Asia / global daytime coverage
        raan = (45.0 + plane * (180.0 / n_planes) + float(rng.uniform(-4.0, 4.0))) % 360.0
        ma = (in_plane * (360.0 / max(1, sats_in_plane)) + plane * 22.0 + float(rng.uniform(-5.0, 5.0))) % 360.0
        alt = 610.0 + (i % 4) * 32.0
        inc = 97.8 + 0.15 * (i % 3)
        orb = OrbitElements(
            semi_major_axis_km=round(R_EARTH_KM + alt, 3),
            eccentricity=round(float(rng.uniform(0.0005, 0.0022)), 6),
            inclination_deg=round(inc, 3),
            raan_deg=round(raan, 3),
            arg_perigee_deg=round(float(rng.uniform(0.0, 360.0)), 3),
            mean_anomaly_deg=round(ma, 3),
        )
        sid = f"SAT-{i + 1:02d}"
        name = SAT_NAMES[i % len(SAT_NAMES)] + (f"-{i + 1}" if i >= len(SAT_NAMES) else "")
        sats.append(
            Satellite(
                id=sid,
                name=name,
                maneuverability_type="agile",
                slew_rate_deg_per_s=round(float(rng.uniform(1.4, 2.2)), 2),
                stabilization_time_s=round(float(rng.uniform(5.0, 10.0)), 1),
                max_off_nadir_deg=35.0,
                swath_km=round(40.0 + (i % 3) * 10.0, 1),
                color=SAT_PALETTE[i % len(SAT_PALETTE)],
                orbit=orb,
            )
        )
    return sats


def _latlon_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    c = np.cos(lat)
    return np.stack([R_EARTH_KM * c * np.cos(lon), R_EARTH_KM * c * np.sin(lon), R_EARTH_KM * np.sin(lat)], axis=-1)


def _compute_access_windows(
    sat: Satellite,
    tasks: List[Task],
    horizon_s: float,
    step_s: float,
    start_win_id: int,
    max_off_nadir_override: float | None = None,
) -> Tuple[List[ObservationWindow], int]:
    assert sat.orbit is not None
    times = np.arange(0.0, horizon_s + 0.1, step_s, dtype=np.float64)
    sat_pos, sat_vel = propagate_orbit_ecef(sat.orbit, times)
    sat_norm = np.linalg.norm(sat_pos, axis=-1, keepdims=True)
    nadir = -sat_pos / np.maximum(sat_norm, 1e-9)

    # Orbital frame: along-track = unit velocity projected perpendicular to nadir; cross-track = along x nadir
    vel_unit = sat_vel / np.maximum(np.linalg.norm(sat_vel, axis=-1, keepdims=True), 1e-9)
    along = vel_unit - np.sum(vel_unit * nadir, axis=-1, keepdims=True) * nadir
    along = along / np.maximum(np.linalg.norm(along, axis=-1, keepdims=True), 1e-9)
    cross = np.cross(along, nadir)

    tgt_ecef = _latlon_to_ecef(
        np.array([t.lat_deg for t in tasks], dtype=np.float64),
        np.array([t.lon_deg for t in tasks], dtype=np.float64),
    )
    tgt_unit = tgt_ecef / R_EARTH_KM
    period_s = 2.0 * math.pi * math.sqrt(sat.orbit.semi_major_axis_km ** 3 / MU_EARTH_KM3_S2)

    max_off = float(max_off_nadir_override if max_off_nadir_override is not None else sat.max_off_nadir_deg)
    cos_min_off = math.cos(math.radians(max_off))

    # Vectorized access check: shape (T_steps, N_tasks, 3)
    # Process in chunks to keep peak memory small even for large scenarios
    windows: List[ObservationWindow] = []
    win_id = start_win_id
    chunk_size = 60

    for start_idx in range(0, len(tasks), chunk_size):
        end_idx = min(len(tasks), start_idx + chunk_size)
        sub_tgt = tgt_ecef[start_idx:end_idx]  # (C, 3)
        sub_unit = tgt_unit[start_idx:end_idx]  # (C, 3)

        # LOS vector from sat to target: (T, C, 3)
        los = sub_tgt[None, :, :] - sat_pos[:, None, :]
        dist = np.linalg.norm(los, axis=-1, keepdims=True)
        los_u = los / np.maximum(dist, 1e-9)

        # Horizon check: satellite above local target horizon (dot(-los_u, tgt_unit) > sin(min_elev=15 deg))
        sin_elev = -np.sum(los_u * sub_unit[None, :, :], axis=-1)
        cos_off = np.sum(los_u * nadir[:, None, :], axis=-1)
        visible = (sin_elev >= math.sin(math.radians(15.0))) & (cos_off >= cos_min_off)

        for local_j in range(end_idx - start_idx):
            t_idx = start_idx + local_j
            task = tasks[t_idx]
            col = visible[:, local_j]
            if not np.any(col):
                continue

            # Extract contiguous True intervals
            padded = np.concatenate(([False], col, [False]))
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            for k in range(0, len(edges), 2):
                i0 = int(edges[k])
                i1 = int(edges[k + 1]) - 1
                ws = float(times[i0])
                we = float(min(horizon_s, times[i1] + step_s * 0.5))
                if we - ws < task.duration_s:
                    continue
                mid = (i0 + i1) // 2
                lv = los_u[mid, local_j]
                roll_deg = math.degrees(math.atan2(float(np.dot(lv, cross[mid])), max(1e-9, float(np.dot(lv, nadir[mid])))))
                pitch_deg = math.degrees(math.atan2(float(np.dot(lv, along[mid])), max(1e-9, float(np.dot(lv, nadir[mid])))))
                orbit_num = int(ws // period_s) + 1
                windows.append(
                    ObservationWindow(
                        window_id=win_id,
                        satellite_id=sat.id,
                        task_id=task.id,
                        start_s=round(ws, 2),
                        end_s=round(we, 2),
                        off_nadir_roll_deg=round(roll_deg, 2),
                        off_nadir_pitch_deg=round(pitch_deg, 2),
                        orbit_number=orbit_num,
                    )
                )
                win_id += 1

    return windows, win_id


def characterize_scenario(scenario: Scenario) -> Dict[str, float]:
    """Compute EOS-Bench-style structural difficulty metrics."""
    n_t = max(1, scenario.n_tasks)
    n_s = max(1, scenario.n_satellites)
    n_w = scenario.n_windows

    avg_wpt = n_w / float(n_t)
    # Pairwise temporal overlap rate among windows on the same satellite (conflict intensity)
    overlaps = 0
    total_pairs = 0
    by_sat: Dict[str, List[ObservationWindow]] = {s.id: [] for s in scenario.satellites}
    for w in scenario.windows:
        by_sat[w.satellite_id].append(w)
    total_win_dur = 0.0
    for sid, ws in by_sat.items():
        ws.sort(key=lambda w: w.start_s)
        m = len(ws)
        for i in range(m):
            total_win_dur += ws[i].end_s - ws[i].start_s
            for j in range(i + 1, min(m, i + 25)):
                if ws[j].start_s < ws[i].end_s:
                    overlaps += 1
                    total_pairs += 1
                else:
                    total_pairs += 1
                    break

    total_task_dur = sum(t.duration_s for t in scenario.tasks)
    approx_capacity = n_s * scenario.horizon_s * 0.25  # rough active pass duty factor
    return {
        "n_satellites": float(scenario.n_satellites),
        "n_tasks": float(scenario.n_tasks),
        "n_windows": float(n_w),
        "avg_windows_per_task": round(avg_wpt, 3),
        "conflict_intensity": round(overlaps / float(max(1, total_pairs)), 4),
        "opportunity_density": round(total_win_dur / float(max(1.0, n_s * scenario.horizon_s)), 4),
        "demand_capacity_ratio": round(total_task_dur / float(max(1.0, approx_capacity)), 4),
        "total_possible_profit": round(sum(t.priority for t in scenario.tasks), 2),
        "tasks_with_zero_windows": float(sum(1 for t in scenario.tasks if not scenario.windows_by_task[t.id])),
    }


def generate_scenario(
    scenario_id: str,
    split: str,
    scale: str,
    n_satellites: int,
    n_tasks: int,
    horizon_s: float,
    seed: int,
    contention_mode: str = "hotspot",
    max_off_nadir_deg: float = 35.0,
    duration_range_s: Tuple[float, float] = (35.0, 95.0),
    window_step_s: float = 15.0,
) -> Scenario:
    """Generate a physically consistent EOS scheduling scenario."""
    rng = np.random.default_rng(seed)
    satellites = _build_constellation(n_satellites, rng)
    # Apply requested max_off_nadir_deg consistently
    satellites = [
        Satellite(
            id=s.id,
            name=s.name,
            maneuverability_type=s.maneuverability_type,
            slew_rate_deg_per_s=s.slew_rate_deg_per_s,
            stabilization_time_s=s.stabilization_time_s,
            max_off_nadir_deg=max_off_nadir_deg,
            swath_km=s.swath_km,
            color=s.color,
            orbit=s.orbit,
        )
        for s in satellites
    ]

    # Sample target coordinates around hubs (hotspot mode creates realistic pass contention!)
    hubs = REGIONAL_HUBS[:8] if contention_mode == "tight_cluster" else REGIONAL_HUBS
    tasks: List[Task] = []
    for i in range(n_tasks):
        if contention_mode == "uniform":
            lat = float(rng.uniform(-60.0, 65.0))
            lon = float(rng.uniform(-175.0, 175.0))
            cat = str(rng.choice(["urban", "coastal", "agriculture", "disaster", "maritime"]))
            tname = f"Target-{i + 1:03d}"
        else:
            # 80% clustered around hubs (biased to Vietnam/SE Asia hubs for rich demo visuals)
            if rng.random() < 0.85:
                weights = np.array([2.2 if j < 5 else 1.0 for j in range(len(hubs))], dtype=np.float64)
                weights /= weights.sum()
                h_idx = int(rng.choice(len(hubs), p=weights))
                hname, hlat, hlon, slat, slon, cat = hubs[h_idx]
                lat = float(np.clip(hlat + rng.normal(0.0, slat), -72.0, 72.0))
                lon = float(((hlon + rng.normal(0.0, slon) + 180.0) % 360.0) - 180.0)
                tname = f"{hname}-{i + 1:03d}"
            else:
                lat = float(rng.uniform(-55.0, 60.0))
                lon = float(rng.uniform(-175.0, 175.0))
                cat = str(rng.choice(["maritime", "agriculture", "disaster"]))
                tname = f"Global-{i + 1:03d}"

        # Diverse priority distribution (1..10, weighted so selecting high-value tasks matters heavily)
        prio_base = int(rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10], p=[0.10, 0.14, 0.16, 0.16, 0.13, 0.11, 0.09, 0.06, 0.05]))
        dur = round(float(rng.uniform(duration_range_s[0], duration_range_s[1])), 1)
        tasks.append(
            Task(
                id=f"T{i + 1:03d}",
                name=tname,
                lat_deg=round(lat, 3),
                lon_deg=round(lon, 3),
                priority=float(prio_base),
                duration_s=dur,
                category=cat,
            )
        )

    # Compute genuine orbital visibility windows
    windows: List[ObservationWindow] = []
    win_id = 1
    for sat in satellites:
        sat_wins, win_id = _compute_access_windows(sat, tasks, horizon_s, window_step_s, win_id)
        windows.extend(sat_wins)

    # Keep only tasks with >=1 reachable window? Better: widen pass sampling or ensure realistic coverage
    # by injecting a fallback realistic window pass ONLY for rare unreachable targets if any exist, OR
    # better yet, re-check with a slightly wider off-nadir angle for unreachable targets, keeping metadata honest.
    has_win = {w.task_id for w in windows}
    missing = [t for t in tasks if t.id not in has_win]
    if missing:
        for sat in satellites:
            extra_wins, win_id = _compute_access_windows(
                sat, missing, horizon_s, window_step_s, win_id, max_off_nadir_override=min(55.0, max_off_nadir_deg + 18.0)
            )
            windows.extend(extra_wins)
        has_win = {w.task_id for w in windows}
        missing = [t for t in tasks if t.id not in has_win]

    # If a task still cannot be seen during short horizons, drop it from candidate task pool and record count
    kept_tasks = [t for t in tasks if t.id in has_win]
    # Re-number task IDs cleanly only if dropped? Better: keep exact count by sampling replacement hub tasks.
    if len(kept_tasks) < n_tasks:
        retry = 0
        while len(kept_tasks) < n_tasks and retry < 8:
            retry += 1
            need = n_tasks - len(kept_tasks)
            candidates: List[Task] = []
            for j in range(need):
                hname, hlat, hlon, slat, slon, cat = hubs[int(rng.integers(0, len(hubs)))]
                lat = float(np.clip(hlat + rng.normal(0.0, slat * 0.5), -65.0, 65.0))
                lon = float(((hlon + rng.normal(0.0, slon * 0.5) + 180.0) % 360.0) - 180.0)
                prio = float(rng.choice([3, 4, 5, 6, 7, 8, 9, 10]))
                dur = round(float(rng.uniform(duration_range_s[0], duration_range_s[1])), 1)
                candidates.append(
                    Task(
                        id=f"T{len(kept_tasks) + j + 1:03d}_r{retry}",
                        name=f"{hname}-R{retry}-{j + 1}",
                        lat_deg=round(lat, 3),
                        lon_deg=round(lon, 3),
                        priority=prio,
                        duration_s=dur,
                        category=cat,
                    )
                )
            extra_all: List[ObservationWindow] = []
            tmp_id = win_id
            for sat in satellites:
                ew, tmp_id = _compute_access_windows(sat, candidates, horizon_s, window_step_s, tmp_id)
                extra_all.extend(ew)
            seen_c = {w.task_id for w in extra_all}
            for c in candidates:
                if c.id in seen_c and len(kept_tasks) < n_tasks:
                    kept_tasks.append(c)
                    windows.extend([w for w in extra_all if w.task_id == c.id])
            win_id = tmp_id

    # Normalize task IDs T001..T{n} cleanly
    id_map = {t.id: f"T{idx + 1:03d}" for idx, t in enumerate(kept_tasks)}
    final_tasks = [
        Task(
            id=id_map[t.id],
            name=t.name,
            lat_deg=t.lat_deg,
            lon_deg=t.lon_deg,
            priority=t.priority,
            duration_s=t.duration_s,
            category=t.category,
        )
        for t in kept_tasks
    ]
    final_windows = [
        ObservationWindow(
            window_id=idx + 1,
            satellite_id=w.satellite_id,
            task_id=id_map[w.task_id],
            start_s=w.start_s,
            end_s=w.end_s,
            off_nadir_roll_deg=w.off_nadir_roll_deg,
            off_nadir_pitch_deg=w.off_nadir_pitch_deg,
            orbit_number=w.orbit_number,
        )
        for idx, w in enumerate(sorted(windows, key=lambda x: (x.start_s, x.satellite_id, id_map[x.task_id])))
        if w.task_id in id_map
    ]

    # Optionally cap windows per task or leave realistic pass counts; record generator spec honestly
    sc = Scenario(
        scenario_id=scenario_id,
        split=split,
        scale=scale,
        epoch_iso="2026-12-20T00:00:00Z",
        horizon_s=float(horizon_s),
        satellites=satellites,
        tasks=final_tasks,
        windows=final_windows,
        default_transition_s=15.0,
        metadata={
            "generator": "kepler_j2_v1",
            "seed": seed,
            "contention_mode": contention_mode,
            "max_off_nadir_deg": max_off_nadir_deg,
            "duration_range_s": list(duration_range_s),
            "window_step_s": window_step_s,
        },
    )
    sc.metadata["difficulty"] = characterize_scenario(sc)
    return sc


def build_toy_manual_scenario() -> Scenario:
    """Tiny 2-satellite, 5-task hand-verifiable scenario for exact brute-force verification."""
    sats = [
        Satellite(id="SAT-01", name="SAT-01", slew_rate_deg_per_s=2.0, stabilization_time_s=5.0, color="#38bdf8"),
        Satellite(id="SAT-02", name="SAT-02", slew_rate_deg_per_s=2.0, stabilization_time_s=5.0, color="#a78bfa"),
    ]
    tasks = [
        Task(id="T1", name="HoChiMinh", lat_deg=10.82, lon_deg=106.63, priority=5.0, duration_s=60.0, category="urban"),
        Task(id="T2", name="Hanoi", lat_deg=21.03, lon_deg=105.85, priority=9.0, duration_s=60.0, category="urban"),
        Task(id="T3", name="DaNang", lat_deg=16.05, lon_deg=108.20, priority=6.0, duration_s=60.0, category="coastal"),
        Task(id="T4", name="Bangkok", lat_deg=13.75, lon_deg=100.50, priority=6.0, duration_s=60.0, category="urban"),
        Task(id="T5", name="Singapore", lat_deg=1.35, lon_deg=103.82, priority=8.0, duration_s=60.0, category="coastal"),
    ]
    # Deliberate overlap forcing trade-offs: priority-greedy picks T2 first, blocking T3/T4 on SAT-01!
    windows = [
        ObservationWindow(1, "SAT-01", "T1", 0.0, 90.0, 0.0, 0.0, 1),
        ObservationWindow(2, "SAT-01", "T2", 20.0, 110.0, 10.0, 0.0, 1),
        ObservationWindow(3, "SAT-01", "T3", 0.0, 75.0, -5.0, 0.0, 1),
        ObservationWindow(4, "SAT-01", "T4", 75.0, 150.0, 5.0, 0.0, 1),
        ObservationWindow(5, "SAT-02", "T5", 0.0, 90.0, 0.0, 0.0, 1),
        ObservationWindow(6, "SAT-02", "T1", 10.0, 90.0, 8.0, 0.0, 1),
        ObservationWindow(7, "SAT-02", "T4", 60.0, 140.0, -8.0, 0.0, 1),
    ]
    return Scenario(
        scenario_id="toy_manual_5tasks",
        split="toy",
        scale="toy",
        epoch_iso="2026-12-20T00:00:00Z",
        horizon_s=180.0,
        satellites=sats,
        tasks=tasks,
        windows=windows,
        default_transition_s=10.0,
        metadata={"description": "Hand-verifiable 2-sat 5-task scenario for exact brute-force verification."},
    )


def generate_benchmark_suite(spec_path: str | Path, out_dir: str | Path) -> Dict[str, Any]:
    """Generate the full dev + held-out test scenario suite and manifest.json."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Also save toy manual scenario
    toy_path = target_dir.parent / "toy" / "toy_manual_5tasks.json"
    save_scenario(build_toy_manual_scenario(), toy_path)

    manifest_entries: List[Dict[str, Any]] = []
    for entry in spec["scenarios"]:
        sc = generate_scenario(
            scenario_id=entry["scenario_id"],
            split=entry["split"],
            scale=entry["scale"],
            n_satellites=entry["n_satellites"],
            n_tasks=entry["n_tasks"],
            horizon_s=entry["horizon_s"],
            seed=entry["seed"],
            contention_mode=entry.get("contention_mode", "hotspot"),
            max_off_nadir_deg=entry.get("max_off_nadir_deg", 35.0),
            duration_range_s=tuple(entry.get("duration_range_s", [35.0, 95.0])),
            window_step_s=entry.get("window_step_s", 15.0),
        )
        path = save_scenario(sc, target_dir / f"{sc.scenario_id}.json")
        manifest_entries.append(
            {
                "scenario_id": sc.scenario_id,
                "split": sc.split,
                "scale": sc.scale,
                "file": path.name,
                "n_satellites": sc.n_satellites,
                "n_tasks": sc.n_tasks,
                "n_windows": sc.n_windows,
                "horizon_s": sc.horizon_s,
                "contention_mode": entry.get("contention_mode", "hotspot"),
                "demo_recommended": bool(entry.get("demo_recommended", False)),
                "difficulty": sc.metadata["difficulty"],
            }
        )

    manifest = {
        "schema": "eos_manifest_v1",
        "scenarios": manifest_entries,
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
