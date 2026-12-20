"""Zero-dependency offline HTTP backend for the EOS Mission Control 3D Dashboard."""

from __future__ import annotations

import csv
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse
import webbrowser

from ..data_io import load_scenario, scenario_to_dict, schedule_to_records
from ..decoder import GreedyDecoder
from ..metrics import compute_metrics
from ..optimizers import ALGORITHM_LABELS, run_algorithm_on_scenario
from ..validator import validate_schedule


def _active_results_dir(root: Path) -> Optional[Path]:
    for cand in [root / "results" / "confirm", root / "results" / "pilot"]:
        if (cand / "summary_by_instance.csv").exists():
            return cand
    return None


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _make_handler(repo_root: Path):
    static_dir = Path(__file__).resolve().parent / "static"
    scen_dir = repo_root / "data" / "scenarios"
    toy_path = repo_root / "data" / "toy" / "toy_manual_5tasks.json"
    scenario_cache: Dict[str, Any] = {}

    def get_scenario(scenario_id: str):
        if scenario_id in scenario_cache:
            return scenario_cache[scenario_id]
        if scenario_id == "toy_manual_5tasks" and toy_path.exists():
            sc = load_scenario(toy_path)
            scenario_cache[scenario_id] = sc
            return sc
        p = scen_dir / f"{scenario_id}.json"
        if not p.exists():
            raise FileNotFoundError(f"Scenario not found: {scenario_id}")
        sc = load_scenario(p)
        scenario_cache[scenario_id] = sc
        return sc

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output quiet unless debugging
            pass

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, content_type: Optional[str] = None) -> None:
            if not path.exists() or not path.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                self._send_json({"status": "ok", "algorithms": ALGORITHM_LABELS})
                return

            if path == "/api/scenarios":
                manifest_path = scen_dir / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"scenarios": []}
                rdir = _active_results_dir(repo_root)
                avail_best: Dict[str, List[str]] = {}
                if rdir and (rdir / "best_schedules").exists():
                    for f in sorted((rdir / "best_schedules").glob("*.json")):
                        if "__" in f.stem:
                            sid, algo = f.stem.split("__", 1)
                            avail_best.setdefault(sid, []).append(algo)
                self._send_json(
                    {
                        "scenarios": manifest.get("scenarios", []),
                        "algorithms": ALGORITHM_LABELS,
                        "results_source": rdir.name if rdir else None,
                        "precomputed_schedules": avail_best,
                    }
                )
                return

            if path.startswith("/api/scenario/"):
                sid = path.removeprefix("/api/scenario/").strip("/")
                try:
                    sc = get_scenario(sid)
                    data = scenario_to_dict(sc)
                    # Compact window payload for snappy browser rendering while keeping full metadata
                    data["windows_count"] = len(data["windows"])
                    self._send_json(data)
                except FileNotFoundError:
                    self._send_json({"error": f"Unknown scenario '{sid}'"}, status=404)
                return

            if path == "/api/benchmarks":
                rdir = _active_results_dir(repo_root)
                if rdir is None:
                    self._send_json({"available": False})
                    return
                analysis_path = rdir / "analysis_summary.json"
                meta_path = rdir / "run_metadata.json"
                fig_dir = rdir / "figures"
                figs = sorted(f.name for f in fig_dir.glob("*.png")) if fig_dir.exists() else []
                self._send_json(
                    {
                        "available": True,
                        "source": rdir.name,
                        "metadata": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {},
                        "analysis": json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.exists() else {},
                        "summary": _read_csv_records(rdir / "summary_by_instance.csv"),
                        "gain_ab": _read_csv_records(rdir / "gain_ab_by_instance.csv"),
                        "pairwise": _read_csv_records(rdir / "pairwise_cross_instance.csv"),
                        "operators": _read_csv_records(rdir / "operator_summary.csv"),
                        "figures": figs,
                    }
                )
                return

            if path.startswith("/api/best_schedule/"):
                rest = path.removeprefix("/api/best_schedule/").strip("/")
                parts = rest.split("/")
                if len(parts) != 2:
                    self._send_json({"error": "Expected /api/best_schedule/<scenario_id>/<algorithm>"}, status=400)
                    return
                sid, algo = parts
                for cand in [repo_root / "results" / "confirm", repo_root / "results" / "pilot"]:
                    sp = cand / "best_schedules" / f"{sid}__{algo}.json"
                    if sp.exists():
                        self._send_file(sp, "application/json; charset=utf-8")
                        return
                self._send_json({"error": "Precomputed schedule not found"}, status=404)
                return

            if path.startswith("/api/figures/"):
                name = Path(path.removeprefix("/api/figures/")).name
                rdir = _active_results_dir(repo_root)
                if rdir is None:
                    self._send_json({"error": "No figures available"}, status=404)
                    return
                self._send_file(rdir / "figures" / name, "image/png")
                return

            # Static files (safe resolution within static_dir)
            if path in ("", "/"):
                target = static_dir / "index.html"
            else:
                rel = path.lstrip("/")
                target = (static_dir / rel).resolve()
                if not str(target).startswith(str(static_dir.resolve())):
                    self._send_json({"error": "Forbidden"}, status=403)
                    return
            self._send_file(target)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            if path == "/api/optimize":
                try:
                    sid = str(body.get("scenario_id", "dev_medium_01"))
                    algo = str(body.get("algorithm", "sfo_nrbo"))
                    max_fe = max(1, min(10000, int(body.get("max_fe", 600))))
                    seed = int(body.get("seed", 0))
                    hyperparams = body.get("hyperparams") or {}

                    sc = get_scenario(sid)
                    dec = GreedyDecoder(sc)
                    res = run_algorithm_on_scenario(algo, sc, max_fe=max_fe, seed=seed, hyperparams=hyperparams, decoder=dec)
                    sched = dec.decode_keys(res.best_x)
                    vres = validate_schedule(sc, sched)
                    metrics = compute_metrics(sc, sched, runtime_s=res.runtime_s, fe_used=res.fe_used, skip_validation=True)
                    records = schedule_to_records(sc, sched)

                    # Also run quick greedy baseline comparison automatically for the UI delta readout
                    g_res = run_algorithm_on_scenario("greedy", sc, max_fe=1, seed=0, decoder=dec)
                    greedy_profit = float(g_res.best_profit)

                    self._send_json(
                        {
                            "algorithm": algo,
                            "algorithm_label": ALGORITHM_LABELS.get(algo, algo),
                            "scenario_id": sid,
                            "seed": seed,
                            "max_fe": max_fe,
                            "fe_used": res.fe_used,
                            "metrics": {
                                **metrics.to_dict(),
                                "is_feasible": vres.is_feasible,
                                "constraint_violation": vres.constraint_violation,
                                "greedy_baseline_profit": greedy_profit,
                                "gain_vs_greedy_pct": round(
                                    100.0 * (metrics.task_profit - greedy_profit) / max(1e-9, greedy_profit), 2
                                ),
                            },
                            "validation_counts": vres.counts,
                            "records": records,
                            "convergence_fe": [[int(fe), round(float(-j), 3)] for fe, j in res.convergence_fe],
                            "convergence_time": [[round(float(t), 4), round(float(-j), 3)] for t, j in res.convergence_time],
                            "operator_stats": {k: v.to_dict() for k, v in res.operator_stats.items()},
                        }
                    )
                except Exception as exc:
                    self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/export":
                fmt = str(body.get("format", "json")).lower()
                sid = str(body.get("scenario_id", "schedule"))
                algo = str(body.get("algorithm", "sfo_nrbo"))
                records = list(body.get("records", []))
                if fmt == "csv":
                    buf = io.StringIO()
                    fieldnames = [
                        "satellite_id", "task_id", "target_name", "window_id",
                        "start_s", "end_s", "duration_s", "start_iso", "end_iso",
                        "priority", "lat_deg", "lon_deg", "category",
                    ]
                    writer = csv.DictWriter(buf, fieldnames=fieldnames)
                    writer.writeheader()
                    for r in records:
                        writer.writerow({k: r.get(k, "") for k in fieldnames})
                    payload = buf.getvalue().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{sid}__{algo}.csv"')
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    payload = json.dumps(
                        {"scenario_id": sid, "algorithm": algo, "n_scheduled": len(records), "assignments": records},
                        indent=2,
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{sid}__{algo}.json"')
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def create_server(repo_root: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = _make_handler(repo_root)
    return ThreadingHTTPServer((host, port), handler)


def serve_dashboard(repo_root: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = create_server(repo_root, host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"EOS Mission Control 3D Dashboard running offline at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()
