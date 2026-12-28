
# Author: Massimo Romano
# Master Thesis - Sapienza University of Rome
# Date: 2026

import sys
import os
import json
import glob

# Project paths
script_dir = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.abspath(os.path.join(script_dir, "../"))
libero_path = os.path.join(root_path, "LIBERO")

if libero_path not in sys.path:
    sys.path.insert(0, libero_path)

if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from utils import resample_data
from libero.libero import benchmark


if __name__ == "__main__":

    # ----------------------------------------
    # LOAD CONFIGURATIONS
    # ----------------------------------------

    with open(os.path.join(root_path, "config", "config_path.json"), "r") as f:
        paths = json.load(f)

    with open(os.path.join(root_path, "config", "config_training_policy.json"), "r") as f:
        config = json.load(f)

    datasets_dir = os.path.abspath(
        os.path.join(root_path, paths["datasets_dir"])
    )

    resample_data_dir = os.path.abspath(
        os.path.join(root_path, paths["resample_data_dir"])
    )

    DATASETS = config["datasets_resampling"]

    print("=" * 60)
    print("LIBERO DATASET RESAMPLING")
    print(f"Datasets path: {datasets_dir}")
    print(f"Output path: {resample_data_dir}")
    print(f"Datasets: {DATASETS}")
    print("=" * 60)

    # ----------------------------------------
    # RESAMPLING
    # ----------------------------------------

    benchmark_dict = benchmark.get_benchmark_dict()

    for dataset_name in DATASETS:

        print(f"\n[START] Resampling dataset: {dataset_name}")

        files = sorted(
            glob.glob(
                os.path.join(datasets_dir, dataset_name, "*.hdf5")
            )
        )

        if not files:
            raise FileNotFoundError(
                f"No HDF5 files found for dataset: {dataset_name}"
            )

        task_suite = benchmark_dict[dataset_name]()
        all_task_names = task_suite.get_task_names()

        completed_tasks = 0
        processed_tasks = 0

        for file_path in files:

            task_name = os.path.basename(file_path).replace(
                "_demo.hdf5", ""
            )

            if task_name not in all_task_names:
                raise ValueError(
                    f"Task '{task_name}' not found in {dataset_name}"
                )

            task_id = all_task_names.index(task_name)

            # Task output paths
            task_output_dir = os.path.join(
                resample_data_dir,
                dataset_name,
                str(task_id)
            )

            data_dir = os.path.join(task_output_dir, "data")
            info_path = os.path.join(task_output_dir, "info.json")

            # ----------------------------------------
            # CHECK IF TASK IS COMPLETED
            # ----------------------------------------

            completed = False
            successful_demos = 0
            failed_demos = 0

            saved_files = glob.glob(
                os.path.join(data_dir, "*.pt")
            )

            if os.path.isfile(info_path):

                try:
                    with open(info_path, "r") as f:
                        info = json.load(f)

                    total_demos = info.get("total_demos", 0)
                    successful_demos = info.get("successful_demos", 0)
                    failed_demos = info.get("failed_demos", 0)

                    completed = (
                        isinstance(total_demos, int)
                        and isinstance(successful_demos, int)
                        and isinstance(failed_demos, int)
                        and total_demos > 0
                        and successful_demos >= 0
                        and failed_demos >= 0
                        and successful_demos + failed_demos == total_demos
                        and len(saved_files) == successful_demos
                    )

                except (OSError, ValueError, TypeError):
                    completed = False

            # ----------------------------------------
            # RESUME OR SKIP
            # ----------------------------------------

            if completed:

                completed_tasks += 1

                print(
                    f"[SKIP] Task {task_id}: {task_name} | "
                    f"Saved: {successful_demos} | "
                    f"Discarded: {failed_demos}"
                )

                continue

            if saved_files:
                print(
                    f"\n[RESUME] Task {task_id}: {task_name} | "
                    f"{len(saved_files)} demonstrations already saved"
                )
            else:
                print(
                    f"\n[START] Task {task_id}: {task_name}"
                )

            # resample_data() must skip valid existing .pt files
            resample_data(
                hdf5_path=file_path,
                task_id=task_id,
                output_dir=resample_data_dir,
                task_suite_name=dataset_name
            )

            processed_tasks += 1

            print(
                f"[END] Task {task_id}: resampling completed!"
            )

        # ----------------------------------------
        # DATASET REPORT
        # ----------------------------------------

        print("\n" + "=" * 60)
        print(f"DATASET COMPLETED: {dataset_name}")
        print(f"Total tasks: {len(files)}")
        print(f"Processed / resumed tasks: {processed_tasks}")
        print(f"Already completed tasks: {completed_tasks}")
        print("=" * 60)

    print("\n[END] All LIBERO datasets resampled!")
