#!/usr/bin/env python3
"""Download the three pre-trained backbones into the checkpoints directory.

Usage::

    python scripts/download_models.py [--checkpoints-dir ./checkpoints]
"""

from __future__ import annotations

import argparse
import os

from huggingface_hub import hf_hub_download, snapshot_download

from viper_jepa.config import (
    CLIP_ENCODER_REPO,
    VJEPA_ENCODER_REPO,
    VJEPA_PREDICTOR_FILE,
    PathsConfig,
)


def download(identifier: str, target_dir: str) -> str:
    """Download one repository or one file from the Hugging Face Hub.

    An identifier ending in ``.pth.tar`` names a single file inside a
    repository; anything else is a whole repository snapshot.

    Args:
        identifier: Repository id, or ``<repo>/<path/to/file.pth.tar>``.
        target_dir: Root of the local checkpoints directory.

    Returns:
        Local directory the weights were written to.
    """
    local_dir = os.path.join(target_dir, identifier)
    if os.path.exists(local_dir):
        print(f"already present, skipping: {local_dir}")
        return local_dir

    print(f"downloading {identifier} -> {local_dir}")
    if identifier.endswith(".pth.tar"):
        parts = identifier.split("/")
        hf_hub_download(
            repo_id="/".join(parts[:2]),
            filename="/".join(parts[2:]),
            local_dir=local_dir,
        )
    else:
        snapshot_download(repo_id=identifier, local_dir=local_dir, revision="main")
    return local_dir


def main() -> None:
    """Parse the arguments and download every backbone."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs-dir", default="configs", help="directory holding paths.json")
    parser.add_argument("--checkpoints-dir", default=None, help="override the checkpoints directory")
    args = parser.parse_args()

    paths_file = os.path.join(args.configs_dir, "paths.json")
    paths = PathsConfig.from_json(paths_file) if os.path.exists(paths_file) else PathsConfig()
    target_dir = args.checkpoints_dir or paths.checkpoints_dir
    os.makedirs(target_dir, exist_ok=True)

    for identifier in (VJEPA_ENCODER_REPO, CLIP_ENCODER_REPO, VJEPA_PREDICTOR_FILE):
        download(identifier, target_dir)

    print(f"\nAll backbones are available under {target_dir}")


if __name__ == "__main__":
    main()
