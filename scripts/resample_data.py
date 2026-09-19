#!/usr/bin/env python3
"""Replay LIBERO demonstrations to produce the frames used for training.

Usage::

    python scripts/resample_data.py --datasets libero_object libero_goal
    python scripts/resample_data.py --datasets libero_90 --no-save-gifs
"""

from __future__ import annotations

import argparse
import glob
import os

from viper_jepa.config import PathsConfig
from viper_jepa.data.resampling import resample_task
from viper_jepa.third_party import ensure_libero

ensure_libero()

from libero.libero import benchmark  # noqa: E402

#: Demonstrations LIBERO ships per task; a task with fewer is incomplete.
DEMOS_PER_TASK = 50


def main() -> None:
    """Resample every requested suite, skipping tasks that are already done."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="LIBERO suites to resample, e.g. libero_goal libero_object",
    )
    parser.add_argument("--configs-dir", default="configs", help="directory holding paths.json")
    parser.add_argument("--output-dir", default=None, help="override the resampled data directory")
    parser.add_argument(
        "--save-gifs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write a captioned GIF per demonstration (needed by the manual cleaning tool)",
    )
    parser.add_argument("--force", action="store_true", help="resample tasks that are already complete")
    args = parser.parse_args()

    paths_file = os.path.join(args.configs_dir, "paths.json")
    paths = PathsConfig.from_json(paths_file) if os.path.exists(paths_file) else PathsConfig()
    output_dir = args.output_dir or paths.resampled_data_dir

    for suite_name in args.datasets:
        print(f"\n{'=' * 70}\nResampling {suite_name}\n{'=' * 70}")
        task_names = benchmark.get_benchmark_dict()[suite_name]().get_task_names()
        hdf5_files = sorted(glob.glob(os.path.join(paths.libero_datasets_dir, suite_name, "*.hdf5")))

        if not hdf5_files:
            print(f"no HDF5 file found in {paths.libero_datasets_dir}/{suite_name}, skipping")
            continue

        for hdf5_path in hdf5_files:
            task_name = os.path.basename(hdf5_path).replace("_demo.hdf5", "")
            task_id = task_names.index(task_name)

            existing = glob.glob(os.path.join(output_dir, suite_name, str(task_id), "data", "*.pt"))
            if len(existing) >= DEMOS_PER_TASK and not args.force:
                print(f"task {task_id} ({task_name}): already complete, skipping")
                continue

            resample_task(
                hdf5_path=hdf5_path,
                output_dir=output_dir,
                task_id=task_id,
                suite_name=suite_name,
                save_gifs=args.save_gifs,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
