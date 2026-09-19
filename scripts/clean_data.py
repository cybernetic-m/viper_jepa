#!/usr/bin/env python3
"""Move failed demonstration replays out of the training set.

Apply the shipped labels::

    python scripts/clean_data.py --labels assets/cleaning_labels/*.json

Produce new labels by reviewing the GIFs yourself::

    python scripts/clean_data.py --interactive
"""

from __future__ import annotations

import argparse
import os

from viper_jepa.config import PathsConfig
from viper_jepa.data.cleaning import apply_labels, review_interactively


def main() -> None:
    """Run either the label-driven or the interactive cleaning pass."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", nargs="*", default=[], help="JSON label files to apply")
    parser.add_argument("--interactive", action="store_true", help="review demonstrations by hand")
    parser.add_argument("--configs-dir", default="configs", help="directory holding paths.json")
    parser.add_argument("--data-dir", default=None, help="override the resampled data directory")
    args = parser.parse_args()

    if not args.labels and not args.interactive:
        parser.error("pass --labels FILE... or --interactive")

    paths_file = os.path.join(args.configs_dir, "paths.json")
    paths = PathsConfig.from_json(paths_file) if os.path.exists(paths_file) else PathsConfig()
    data_dir = args.data_dir or paths.resampled_data_dir

    for labels_path in args.labels:
        stats = apply_labels(data_dir, labels_path)
        rejected = sum(entry["fail"] for entry in stats.values())
        kept = sum(entry["success"] for entry in stats.values())
        print(f"{os.path.basename(labels_path)}: kept {kept}, rejected {rejected}")

    if args.interactive:
        review_interactively(data_dir)


if __name__ == "__main__":
    main()
