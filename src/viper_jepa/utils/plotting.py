"""Publication-oriented figures for training curves and success rates."""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

#: Shared palette, kept consistent across every figure of the thesis.
COLOURS = {
    "train": "#a72222",
    "val": "#e8911e",
    "actor": "#5e3c99",
    "refiner": "#e7298a",
    "predictor": "#4a4a4a",
    "lr": "#28b377",
}

#: Style applied to every figure, matching a LaTeX document's serif body text.
STYLE = {"font.size": 12, "font.family": "serif"}


def plot_training_curves(metrics_csv: str, output_dir: str | None = None) -> list[str]:
    """Plot losses, action metrics and hyper-parameter schedules of a run.

    Three figures are produced: the loss breakdown, the interpretable action
    metrics, and the learning-rate / loss-weight schedules. Training curves are
    drawn faded behind the validation curves, so the generalisation gap is
    visible without a second figure.

    Args:
        metrics_csv: ``metrics.csv`` written by the training loop.
        output_dir: Destination directory; defaults to the CSV's directory.

    Returns:
        Paths of the figures that were written.
    """
    frame = pd.read_csv(metrics_csv)
    output_dir = output_dir or os.path.dirname(metrics_csv) or "."
    os.makedirs(output_dir, exist_ok=True)

    plt.rcParams.update(STYLE)
    written = []

    # --- Losses ----------------------------------------------------------- #
    figure, axes = plt.subplots(1, 4, figsize=(22, 5))
    for axis, (title, column) in zip(
        axes,
        [
            ("Total Loss", "loss"),
            ("Actor Loss", "loss_actor"),
            ("Refiner Loss", "loss_refiner"),
            ("Predictor Loss", "loss_predictor"),
        ],
        strict=True,
    ):
        _plot_split(axis, frame, column, title)
    written.append(_save(figure, output_dir, "plots_losses.png"))

    # --- Action metrics --------------------------------------------------- #
    figure, axes = plt.subplots(1, 3, figsize=(18, 6))
    for axis, (title, suffix) in zip(
        axes,
        [
            ("MAE XYZ", "mae_xyz"),
            ("MAE Gripper", "mae_gripper"),
            ("Cosine Similarity Orientation", "cosim_ori"),
        ],
        strict=True,
    ):
        _plot_heads(axis, frame, suffix, title)
    written.append(_save(figure, output_dir, "plots_metrics.png"))

    # --- Schedules -------------------------------------------------------- #
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    _plot_lines(
        axes[0],
        frame,
        [("lr_train", "Learning Rate", COLOURS["lr"])],
        "Learning Rate",
    )
    axes[0].ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    _plot_lines(
        axes[1],
        frame,
        [
            ("lambda_actor_train", "Actor", COLOURS["actor"]),
            ("lambda_refiner_train", "Refiner", COLOURS["refiner"]),
        ],
        "Loss Weights",
    )
    written.append(_save(figure, output_dir, "plots_schedules.png"))

    return written


def plot_success_rates(
    reports: dict[str, dict[str, Any]],
    output_path: str,
    suite_name: str = "",
) -> str:
    """Draw a grouped bar chart comparing policy heads task by task.

    Args:
        reports: Evaluation reports keyed by policy head, as produced by
            :func:`~viper_jepa.evaluation.libero.evaluate_suite`.
        output_path: Destination PNG file.
        suite_name: Suite name used in the x-axis label.

    Returns:
        The path that was written.

    Raises:
        ValueError: If ``reports`` is empty.
    """
    if not reports:
        raise ValueError("no evaluation report to plot")

    plt.rcParams.update(STYLE)
    task_ids = sorted({int(t) for report in reports.values() for t in report["tasks"]})
    bar_width = 0.8 / len(reports)

    figure, axis = plt.subplots(figsize=(10, 5))
    for position, (head, report) in enumerate(reports.items()):
        rates = [report["tasks"].get(str(t), {}).get("success_rate_percentage", 0.0) for t in task_ids]
        offsets = [t + (position - (len(reports) - 1) / 2) * bar_width for t in task_ids]
        axis.bar(
            offsets,
            rates,
            width=bar_width,
            edgecolor="black",
            label=f"{head} ({report['overall_success_rate']:.1f}% overall)",
            color=COLOURS.get(head, COLOURS["predictor"]),
        )

    axis.set_xlabel(f"Task ID{f' ({suite_name})' if suite_name else ''}", fontweight="bold", fontsize=14)
    axis.set_ylabel("Success Rate (%)", fontweight="bold", fontsize=14)
    axis.set_xticks(task_ids)
    axis.set_ylim([0, 110])
    axis.grid(axis="y", linestyle="--", alpha=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(reports), frameon=False)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _plot_lines(axis, frame: pd.DataFrame, series, title: str) -> None:
    """Draw several named columns on one axis, skipping missing ones.

    Args:
        axis: Matplotlib axis to draw on.
        frame: Metrics table.
        series: Iterable of ``(column, label, colour)`` triples.
        title: Axis title.
    """
    for column, label, colour in series:
        if column in frame.columns:
            axis.plot(frame["Epoch"], frame[column], label=label, color=colour, linewidth=2.0)
    axis.set_title(title, fontweight="bold")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Value")
    axis.grid(True, alpha=0.3)
    axis.legend()


def _plot_split(axis, frame: pd.DataFrame, column: str, title: str) -> None:
    """Draw the train and validation curves of a single metric.

    Args:
        axis: Matplotlib axis to draw on.
        frame: Metrics table.
        column: Metric name, without the ``_train`` / ``_val`` suffix.
        title: Axis title.
    """
    _plot_lines(
        axis,
        frame,
        [
            (f"{column}_train", "Train", COLOURS["train"]),
            (f"{column}_val", "Validation", COLOURS["val"]),
        ],
        title,
    )


def _plot_heads(axis, frame: pd.DataFrame, suffix: str, title: str) -> None:
    """Compare actor and refiner on one metric, train faded behind validation.

    Args:
        axis: Matplotlib axis to draw on.
        frame: Metrics table.
        suffix: Metric suffix, e.g. ``"mae_xyz"``.
        title: Axis title.
    """
    for head in ("actor", "refiner"):
        for split, width, alpha in (("train", 1.5, 0.35), ("val", 2.5, 1.0)):
            column = f"{head}_{suffix}_{split}"
            if column in frame.columns:
                axis.plot(
                    frame["Epoch"],
                    frame[column],
                    label=f"{head.capitalize()} {split.capitalize()}",
                    color=COLOURS[head],
                    linewidth=width,
                    alpha=alpha,
                )
    axis.set_title(title, fontweight="bold")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Value")
    axis.grid(True, alpha=0.3)
    axis.legend()


def _save(figure, output_dir: str, filename: str) -> str:
    """Tighten, save and close a figure.

    Args:
        figure: Figure to write.
        output_dir: Destination directory.
        filename: File name inside ``output_dir``.

    Returns:
        The full path that was written.
    """
    path = os.path.join(output_dir, filename)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)
    return path
