#!/usr/bin/env python3
"""One-command reproducibility driver for the STAT5291 RQ1 deliverables."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true", help="Reuse the saved raw CSV")
    args = parser.parse_args()
    if not args.skip_download:
        run([sys.executable, str(ROOT / "fetch_nyc311.py")])
    run(["Rscript", str(ROOT / "rq1.R")])
    run(["Rscript", str(ROOT / "rq1_plotting.R")])


if __name__ == "__main__":
    main()
