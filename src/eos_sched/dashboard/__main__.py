"""Allow running the dashboard via ``python -m eos_sched.dashboard``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .server import serve_dashboard


def main() -> int:
    parser = argparse.ArgumentParser(description="EOS Mission Control 3D Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    serve_dashboard(repo_root=root, host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
