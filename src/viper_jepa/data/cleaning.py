"""Removing failed demonstrations from the resampled dataset.

Replaying a recorded demonstration in the simulator does not always reproduce
the original outcome: small numerical differences accumulate and the robot can
miss the object entirely. Training on those replays teaches the policy to fail,
so they are filtered out before training.

Two passes are available:

* :func:`apply_labels` — replays a stored ``success``/``fail`` label file. This
  is the reproducible pass, and it is how the shipped labels in
  ``assets/cleaning_labels/`` are consumed.
* :func:`review_interactively` — a small OpenCV review tool that plays each
  demonstration's GIF and records the verdict. This is how those label files
  were produced in the first place.

Rejected demonstrations are *moved* into a sibling ``fail/`` directory rather
than deleted, so a labelling mistake can always be undone.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
from pathlib import Path
from typing import Any

#: Name of the directory rejected demonstrations are moved into.
FAIL_DIRNAME = "fail"


def apply_labels(resampled_data_dir: str, labels_path: str) -> dict[str, dict[str, int]]:
    """Move every demonstration labelled ``fail`` out of the training set.

    The suite name is taken from the label file's stem, e.g.
    ``libero_goal.json`` cleans ``<resampled_data_dir>/libero_goal``.

    Args:
        resampled_data_dir: Root of the resampled dataset.
        labels_path: JSON file mapping ``task_<id>_demo_<n>`` to
            ``"success"`` or ``"fail"``.

    Returns:
        Per-task counts, keyed by task id, each with ``success`` and ``fail``.

    Raises:
        FileNotFoundError: If ``labels_path`` does not exist.
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Label file {labels_path} not found.")

    with open(labels_path, encoding="utf-8") as handle:
        labels: dict[str, str] = json.load(handle)

    suite = Path(labels_path).stem
    stats: dict[str, dict[str, int]] = {}

    for demo_key, status in labels.items():
        # Keys look like "task_0_demo_17"; the task id is the second field.
        task_id = demo_key.split("_")[1]
        task_stats = stats.setdefault(task_id, {"success": 0, "fail": 0})

        if status != "fail":
            task_stats["success"] += 1
            continue

        task_stats["fail"] += 1
        task_dir = os.path.join(resampled_data_dir, suite, task_id)
        source = os.path.join(task_dir, "data", f"{demo_key}.pt")
        if os.path.exists(source):
            destination = os.path.join(task_dir, FAIL_DIRNAME)
            os.makedirs(destination, exist_ok=True)
            shutil.move(source, os.path.join(destination, f"{demo_key}.pt"))

    for task_id, task_stats in stats.items():
        task_dir = os.path.join(resampled_data_dir, suite, task_id)
        if os.path.isdir(task_dir):
            update_info(task_dir, {"automatic_cleaning_stats": task_stats})

    return stats


def review_interactively(resampled_data_dir: str) -> None:
    """Review demonstrations one by one and record the verdicts.

    Each demonstration's GIF loops in an OpenCV window until a verdict is
    given: ``s`` keeps it, ``f`` rejects it, ``q`` quits. Progress is written
    to ``cleaning.json`` inside each task directory after every verdict, so the
    review can be interrupted and resumed at any point.

    Args:
        resampled_data_dir: Root of the resampled dataset.
    """
    import cv2
    import imageio

    for task_dir in sorted(glob.glob(os.path.join(resampled_data_dir, "*", "*"))):
        suite = os.path.basename(os.path.dirname(task_dir))
        history_path = os.path.join(task_dir, "cleaning.json")
        history = _read_json(history_path)
        info = _read_json(os.path.join(task_dir, "info.json"))
        info.setdefault("manual_cleaning_stats", {"success": 0, "fail": 0})

        demo_files = sorted(glob.glob(os.path.join(task_dir, "data", "*.pt")))
        pending = [d for d in demo_files if Path(d).stem not in history]
        if not pending:
            continue

        cv2.namedWindow("Robot View")
        cv2.namedWindow("Review")
        cv2.moveWindow("Robot View", 100, 100)
        cv2.moveWindow("Review", 1150, 100)

        for position, demo_path in enumerate(pending, start=1):
            demo_name = Path(demo_path).stem
            gif_path = os.path.join(task_dir, "gifs", f"{demo_name}.gif")
            frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for frame in imageio.mimread(gif_path)]

            panel = _review_panel(
                suite=suite,
                demo_name=demo_name,
                position=position,
                total=len(pending),
                stats=info["manual_cleaning_stats"],
            )

            choice = _await_verdict(frames, panel)
            if choice is None:  # the reviewer quit
                cv2.destroyAllWindows()
                return

            history[demo_name] = choice
            _write_json(history_path, history)

            info["manual_cleaning_stats"][choice] += 1
            if choice == "fail":
                fail_dir = os.path.join(task_dir, FAIL_DIRNAME)
                os.makedirs(fail_dir, exist_ok=True)
                shutil.move(demo_path, os.path.join(fail_dir, f"{demo_name}.pt"))
            _write_json(os.path.join(task_dir, "info.json"), info)

        cv2.destroyAllWindows()


def update_info(task_dir: str, extra: dict[str, Any]) -> None:
    """Merge extra fields into a task's ``info.json``.

    Args:
        task_dir: Directory of the task.
        extra: Fields to add or replace.
    """
    path = os.path.join(task_dir, "info.json")
    info = _read_json(path)
    info.update(extra)
    _write_json(path, info)


# --------------------------------------------------------------------------- #
# Interactive review helpers
# --------------------------------------------------------------------------- #

#: Geometry of the review panel, in pixels.
_PANEL_SIZE = (380, 512)
_PLAYBACK_DELAY_MS = 30


def _review_panel(suite, demo_name, position, total, stats):
    """Render the static side panel shown next to the robot view.

    Args:
        suite: LIBERO suite name.
        demo_name: Name of the demonstration under review.
        position: 1-based index of the demonstration in this session.
        total: Number of demonstrations to review in this session.
        stats: Running ``{"success": int, "fail": int}`` counters.

    Returns:
        The rendered panel image.
    """
    import cv2
    import numpy as np

    font = cv2.FONT_HERSHEY_SIMPLEX
    panel = np.full((*_PANEL_SIZE, 3), (45, 45, 45), dtype=np.uint8)
    rows = [
        (f"DATASET: {suite.upper()}", (20, 35), 0.7, (255, 255, 0), 2),
        (f"Demo: {demo_name}", (20, 160), 0.6, (200, 200, 200), 1),
        (f"Progress: {position}/{total}", (20, 195), 0.7, (255, 255, 255), 2),
        (f"SUCCESS: {stats['success']}", (20, 240), 0.8, (0, 255, 0), 2),
        (f"FAIL: {stats['fail']}", (280, 240), 0.8, (0, 0, 255), 2),
    ]
    for text, origin, scale, colour, thickness in rows:
        cv2.putText(panel, text, origin, font, scale, colour, thickness)

    cv2.putText(panel, "[S] success   [F] fail   [Q] quit", (20, 300), font, 0.6, (255, 255, 255), 1)
    return panel


def _await_verdict(frames, panel) -> str | None:
    """Loop the demonstration until the reviewer presses a key.

    Args:
        frames: BGR frames of the demonstration.
        panel: Side panel image.

    Returns:
        ``"success"``, ``"fail"``, or ``None`` if the reviewer quit.
    """
    import cv2

    keys = {ord("s"): "success", ord("f"): "fail"}
    while True:
        for frame in frames:
            cv2.imshow("Robot View", cv2.resize(frame, (1024, 1024)))
            cv2.imshow("Review", panel)
            key = cv2.waitKey(_PLAYBACK_DELAY_MS) & 0xFF
            if key in keys:
                return keys[key]
            if key == ord("q"):
                return None


def _read_json(path: str) -> dict[str, Any]:
    """Read a JSON file, returning an empty dict if it is missing or corrupt.

    Args:
        path: File to read.

    Returns:
        The decoded object, or ``{}``.
    """
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {}


def _write_json(path: str, payload: dict[str, Any]) -> None:
    """Write a dictionary as indented JSON.

    Args:
        path: Destination file.
        payload: Object to serialise.
    """
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)
