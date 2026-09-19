#!/usr/bin/env python3
"""Evaluate a trained policy in the LIBERO simulator and report success rates.

Usage::

    python scripts/evaluate.py results/policy/2026_06_27__18_08
    python scripts/evaluate.py <run_dir> --heads actor refiner average
    python scripts/evaluate.py <run_dir> --suite libero_goal --episodes-per-task 20

The run directory is the one produced by ``scripts/train_policy.py``: it holds
``best_model.pth`` and the ``config.json`` describing the architecture, so the
model is rebuilt without restating any hyper-parameter.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from viper_jepa.config import ExperimentConfig, ModelConfig, PathsConfig
from viper_jepa.evaluation.libero import POLICY_HEADS, evaluate_suite
from viper_jepa.models import ActionJEPA
from viper_jepa.utils.plotting import plot_success_rates
from viper_jepa.utils.runtime import select_device


def load_run(run_dir: str, configs_dir: str) -> tuple[ModelConfig, PathsConfig, list[str]]:
    """Read the architecture and the training suites of a finished run.

    Args:
        run_dir: Directory holding ``config.json`` and ``best_model.pth``.
        configs_dir: Directory holding the current ``paths.json``, used because
            checkpoint paths are machine-specific and should not be reused.

    Returns:
        Tuple ``(model config, paths config, training suites)``.
    """
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        saved = json.load(handle)

    model_config = ModelConfig.from_dict(saved["model"])
    paths = ExperimentConfig.load(configs_dir).paths
    suites = saved.get("training", {}).get("datasets", [])
    return model_config, paths, suites


def main() -> None:
    """Parse the arguments, roll out every requested head and write the reports."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="training run directory to evaluate")
    parser.add_argument("--configs-dir", default="configs", help="directory holding paths.json")
    parser.add_argument("--checkpoint", default="best_model.pth", help="checkpoint file inside run_dir")
    parser.add_argument(
        "--heads",
        nargs="+",
        default=["actor", "refiner", "average"],
        choices=POLICY_HEADS,
        help="action sources to compare on identical initial states",
    )
    parser.add_argument("--suite", default=None, help="LIBERO suite; defaults to the training suite")
    parser.add_argument("--num-tasks", type=int, default=None, help="tasks to evaluate")
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=250, help="step budget per episode")
    parser.add_argument("--max-videos-per-task", type=int, default=4)
    args = parser.parse_args()

    device = select_device()
    model_config, paths, suites = load_run(args.run_dir, args.configs_dir)
    suite_name = args.suite or (suites[0] if suites else None)
    if suite_name is None:
        parser.error("the run config names no dataset; pass --suite explicitly")

    print(f"Device: {device} | suite: {suite_name} | heads: {', '.join(args.heads)}")

    model = ActionJEPA.from_configs(model_config, paths, device=device).to(device)
    checkpoint = torch.load(os.path.join(args.run_dir, args.checkpoint), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    reports = {}
    for head in args.heads:
        report = evaluate_suite(
            model=model,
            suite_name=suite_name,
            head=head,
            device=device,
            output_dir=args.run_dir,
            num_tasks=args.num_tasks,
            episodes_per_task=args.episodes_per_task,
            max_steps=args.max_steps,
            max_videos_per_task=args.max_videos_per_task,
        )
        reports[head] = report

        report_path = os.path.join(args.run_dir, f"{suite_name}_{head}_metrics.json")
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=4, ensure_ascii=False)
        print(f"\nReport written to {report_path}")

    print("\n" + "=" * 70)
    for head, report in reports.items():
        print(
            f"{head:<10} {report['global_success_count']}/{report['total_episodes']} "
            f"({report['overall_success_rate']:.2f}%)"
        )
    print("=" * 70)

    figure = plot_success_rates(
        reports, os.path.join(args.run_dir, f"{suite_name}_success_rates.png"), suite_name
    )
    print(f"Bar chart written to {figure}")


if __name__ == "__main__":
    main()
