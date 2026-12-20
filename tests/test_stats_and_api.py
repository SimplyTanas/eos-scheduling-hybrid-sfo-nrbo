"""Tests for statistical analysis helpers and offline dashboard REST API."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np

from eos_sched.dashboard.server import create_server
from eos_sched.experiments.analysis import cliffs_delta, holm_bonferroni, vargha_delaney_a12

ROOT = Path(__file__).resolve().parents[1]


def test_stats_helpers() -> None:
    x = np.array([10.0, 11.0, 12.0])
    y = np.array([5.0, 6.0, 7.0])
    assert abs(vargha_delaney_a12(x, y) - 1.0) < 1e-9
    assert abs(cliffs_delta(x, y) - 1.0) < 1e-9
    assert abs(vargha_delaney_a12(x, x) - 0.5) < 1e-9

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert abs(adj[0] - 0.03) < 1e-9
    assert abs(adj[1] - 0.08) < 1e-9
    assert abs(adj[2] - 0.20) < 1e-9


def test_dashboard_api_smoke() -> None:
    srv = create_server(ROOT, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{base}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok"

        with opener.open(f"{base}/api/scenarios", timeout=5) as r:
            sc_list = json.loads(r.read().decode())
            assert len(sc_list["scenarios"]) == 12

        with opener.open(f"{base}/", timeout=5) as r:
            html = r.read().decode()
            assert "EOS MISSION CONTROL" in html

        req = urllib.request.Request(
            f"{base}/api/optimize",
            data=json.dumps({"scenario_id": "dev_small_01", "algorithm": "sfo_nrbo", "max_fe": 120, "seed": 1}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=15) as r:
            out = json.loads(r.read().decode())
            assert out["fe_used"] == 120
            assert out["metrics"]["is_feasible"] is True
            assert out["metrics"]["constraint_violation"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()
