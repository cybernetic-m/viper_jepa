#!/usr/bin/env python3
"""Plot the training curves, and optionally the success rates, of a run.

Usage::

    python scripts/plot_metrics.py results/policy/2026_06_27__18_08
"""

from __future__ import annotations

import argparse
import glob
import json
import os

from viper_jepa.utils.plotting import plot_success_rates, plot_training_curves


def main() -> None:
    """Parse the arguments and write every figure the run has data for."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="training run directory")
    parser.add_argument("--output-dir", default=None, help="defaults to run_dir")
    args = parser.parse_args()

    output_dir = args.output_dir or args.run_dir
    for path in plot_training_curves(os.path.join(args.run_dir, "metrics.csv"), output_dir):
        print(f"written: {path}")

    # Evaluation reports are named "<suite>_<head>_metrics.json".
    reports = {}
    suite_name = ""
    for path in sorted(glob.glob(os.path.join(args.run_dir, "*_metrics.json"))):
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
        if "overall_success_rate" in report:
            reports[report["policy_head"]] = report
            suite_name = report["benchmark_name"]

    if reports:
        path = plot_success_rates(
            reports, os.path.join(output_dir, f"{suite_name}_success_rates.png"), suite_name
        )
        print(f"written: {path}")


if __name__ == "__main__":
    main()
