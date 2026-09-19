#!/usr/bin/env python3
"""Pre-train the V-JEPA 2 world model on LIBERO before attaching a policy.

The released predictor was trained on DROID. This script adapts it to LIBERO
on its own objective — predict the latent of the next tubelet given the current
one and the action taken — which is cheaper and better conditioned than letting
the policy's refinement loss drag it there.

The resulting checkpoint is loaded by passing ``finetuned=True`` to
:class:`~viper_jepa.models.encoders.predictor.PredictorAC`.

Usage::

    python scripts/train_predictor.py --datasets libero_object --num-epochs 20
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader, random_split

from viper_jepa.config import ExperimentConfig, add_config_arguments, apply_overrides
from viper_jepa.data.predictor_dataset import PredictorDataset
from viper_jepa.models.encoders.predictor import PredictorAC
from viper_jepa.models.encoders.vjepa import VJEPAEncoder
from viper_jepa.training.trainer import train_predictor
from viper_jepa.utils.runtime import select_device, set_seed


def main() -> None:
    """Parse the arguments, build everything and run the pre-training loop."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs-dir", default="configs", help="directory holding the JSON configs")
    parser.add_argument(
        "--results-subdir",
        default="./results/predictor",
        help="where the run directory is created",
    )
    add_config_arguments(parser)
    args = parser.parse_args()

    config = apply_overrides(ExperimentConfig.load(args.configs_dir), args)
    config.paths.results_dir = args.results_subdir
    set_seed(config.training.seed)
    device = select_device()
    print(f"Device: {device}")

    vision_encoder = VJEPAEncoder(model_path=config.paths.vjepa_encoder_path, frozen=True, device=device).to(
        device
    )
    predictor = PredictorAC(
        model_path=config.paths.vjepa_predictor_path,
        num_frames=config.model.num_frames,
        action_dim=config.model.action_dim,
        frozen=False,
        device=device,
    ).to(device)

    # Normalising frames inside the DataLoader workers keeps the GPU busy with
    # the encoder instead of with preprocessing.
    dataset = PredictorDataset(
        root=config.paths.resampled_data_dir,
        datasets=config.training.datasets,
        task_ids=config.training.task_ids,
        preprocess_fn=vision_encoder.preprocess_frames,
    )
    train_size = int(config.training.train_split * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    print(f"Windows: {len(dataset)} total | {train_size} train | {val_size} val")

    loader_kwargs = {
        "batch_size": config.training.batch_size,
        "num_workers": config.training.num_workers,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    train_predictor(
        predictor=predictor,
        vision_encoder=vision_encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=torch.optim.AdamW(predictor.parameters(), lr=config.training.learning_rate),
        loss_fn=nn.L1Loss(),
        config=config,
        device=device,
        scaler=GradScaler() if config.training.mixed_precision else None,
    )


if __name__ == "__main__":
    main()
