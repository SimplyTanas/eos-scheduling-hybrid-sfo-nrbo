"""Unified CLI for scenario generation, experiments, analysis, plotting, and dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eos-sched", description="EOS Constellation Scheduling with Hybrid SFO-NRBO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate dev/test EOS scenarios and toy manual scenario")
    p_gen.add_argument("--spec", default="configs/scenarios_spec.json")
    p_gen.add_argument("--out", default="data/scenarios")

    p_run = sub.add_parser("run-experiment", help="Run a locked protocol JSON")
    p_run.add_argument("--protocol", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--no-schedules", action="store_true")

    p_ana = sub.add_parser("analyze", help="Run statistical tests & generate STEP 0 figures")
    p_ana.add_argument("--results-dir", required=True)
    p_ana.add_argument("--focal", default="sfo_nrbo")
    p_ana.add_argument("--no-plots", action="store_true")

    p_dash = sub.add_parser("dashboard", help="Launch offline Mission Control 3D Dashboard")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)
    p_dash.add_argument("--no-open", action="store_true")

    args = parser.parse_args(argv)
    root = _repo_root()

    if args.cmd == "generate-data":
        from .scenario_gen import generate_benchmark_suite

        manifest = generate_benchmark_suite(root / args.spec, root / args.out)
        print(f"Generated {len(manifest['scenarios'])} scenarios + toy scenario.")
        return 0

    if args.cmd == "run-experiment":
        from .experiments.runner import run_protocol

        meta = run_protocol(
            protocol_path=root / args.protocol,
            repo_root=root,
            out_dir=root / args.out,
            workers=args.workers,
            save_best_schedules=not args.no_schedules,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.cmd == "analyze":
        from .experiments.analysis import analyze_results
        from .experiments.plots import generate_step0_figures

        rdir = root / args.results_dir
        report = analyze_results(rdir, focal_algo=args.focal)
        print(json.dumps(report["decision_gates"], indent=2))
        if not args.no_plots:
            figs = generate_step0_figures(rdir)
            print("Saved figures:", [f.name for f in figs])
        return 0

    if args.cmd == "dashboard":
        from .dashboard.server import serve_dashboard

        serve_dashboard(repo_root=root, host=args.host, port=args.port, open_browser=not args.no_open)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
