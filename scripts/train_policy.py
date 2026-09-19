#!/usr/bin/env python3
"""Train the VIPER-JEPA policy on resampled LIBERO demonstrations.

Usage::

    python scripts/train_policy.py
    python scripts/train_policy.py --datasets libero_goal --num-epochs 50
    python scripts/train_policy.py --resume-from results/policy/2026_06_26__15_38/best_model.pth

Every field of ``configs/*.json`` has a matching ``--flag``; flags win over the
files, and the merged result is saved with the checkpoint.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader, random_split

from viper_jepa.config import ExperimentConfig, add_config_arguments, apply_overrides
from viper_jepa.data.policy_dataset import PolicyDataset
from viper_jepa.models import ActionJEPA
from viper_jepa.training.trainer import train_policy
from viper_jepa.utils.runtime import select_device, set_seed


def build_dataloaders(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, int]:
    """Build the training and validation dataloaders.

    Args:
        config: Full experiment configuration.

    Returns:
        Tuple ``(train_loader, val_loader, test_size)``. The test split is
        carved out and reported but not used here; it is held back for a final
        evaluation.
    """
    dataset = PolicyDataset(
        root=config.paths.resampled_data_dir,
        datasets=config.training.datasets,
        task_ids=config.training.task_ids,
        num_frames=config.model.num_frames,
        action_chunk_size=config.model.action_chunk_size,
        full_load_ram=config.training.full_load_ram,
    )

    train_size = int(config.training.train_split * len(dataset))
    val_size = int(config.training.val_split * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_set, val_set, _ = random_split(dataset, [train_size, val_size, test_size])

    print(f"Windows: {len(dataset)} total | {train_size} train | {val_size} val | {test_size} test")

    loader_kwargs = {
        "batch_size": config.training.batch_size,
        "num_workers": config.training.num_workers,
        "pin_memory": True,
        # Only meaningful with worker processes; passing them with
        # num_workers=0 raises.
        **(
            {
                "prefetch_factor": config.training.prefetch_factor,
                "persistent_workers": True,
            }
            if config.training.num_workers > 0
            else {}
        ),
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_size


def main() -> None:
    """Parse the arguments, build everything and run the training loop."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs-dir", default="configs", help="directory holding the JSON configs")
    parser.add_argument(
        "--resume-from",
        default=None,
        help="checkpoint to initialise the weights from; omit to train from scratch",
    )
    add_config_arguments(parser)
    args = parser.parse_args()

    config = apply_overrides(ExperimentConfig.load(args.configs_dir), args)
    set_seed(config.training.seed)
    device = select_device()
    print(f"Device: {device}")

    train_loader, val_loader, _ = build_dataloaders(config)

    model = ActionJEPA.from_configs(config.model, config.paths, device=device).to(device)
    if args.resume_from:
        checkpoint = torch.load(args.resume_from, map_location="cpu")
        # ``strict=False``: the frozen backbones are rebuilt from their own
        # weights and need not be present in the checkpoint.
        missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        print(f"Resumed from {args.resume_from}")
        print(f"  missing keys: {len(missing)} | unexpected keys: {len(unexpected)}")
    print(model.summary())

    train_policy(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate),
        loss_fn=nn.L1Loss(),
        config=config,
        device=device,
        scaler=GradScaler() if config.training.mixed_precision else None,
    )


if __name__ == "__main__":
    main()
