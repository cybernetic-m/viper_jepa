"""Multi-epoch training loops with checkpointing and metric logging.

Every run writes to its own timestamped directory::

    <results_dir>/<YYYY_MM_DD__HH_MM>/
    ├── config.json      # the exact configuration that produced the run
    ├── metrics.csv      # one row per epoch, train and validation side by side
    └── best_model.pth   # weights of the best epoch, plus optimiser state
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader

from viper_jepa.config import ExperimentConfig
from viper_jepa.training.epoch import run_policy_epoch, run_predictor_epoch
from viper_jepa.training.schedules import get_loss_weights

#: Floor of the cosine learning-rate decay.
MIN_LEARNING_RATE = 1e-6

#: Validation metric used to pick the best checkpoint. Translation error of the
#: refiner is the closest proxy to task success that is cheap to compute.
BEST_MODEL_METRIC = "refiner_mae_xyz"


def train_policy(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    config: ExperimentConfig,
    device: str,
    scaler: torch.amp.GradScaler | None = None,
) -> str:
    """Train the policy and keep the best checkpoint by validation error.

    Args:
        model: The :class:`~viper_jepa.models.ActionJEPA` policy.
        train_loader: Training batches.
        val_loader: Validation batches.
        optimizer: Optimiser to step.
        loss_fn: Regression loss shared by the three objective terms.
        config: Full experiment configuration; saved next to the checkpoint.
        device: Device to train on.
        scaler: Gradient scaler enabling mixed precision; ``None`` for float32.

    Returns:
        Path of the run directory.
    """
    run_dir = _create_run_dir(config.paths.results_dir)
    config.save(os.path.join(run_dir, "config.json"))
    num_epochs = config.training.num_epochs

    print(f"Run directory: {run_dir}")
    print(f"Precision: {'mixed (fp16)' if scaler is not None else 'full (fp32)'}")

    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=MIN_LEARNING_RATE)

    history: list[dict[str, Any]] = []
    best_metric = float("inf")

    for epoch in range(num_epochs):
        learning_rate = optimizer.param_groups[0]["lr"]
        lambda_actor, lambda_refiner = get_loss_weights(
            config.training.loss_weight_schedule, epoch, num_epochs
        )

        print(f"\n{'=' * 70}")
        print(
            f"EPOCH {epoch + 1}/{num_epochs} | lr {learning_rate:.2e} | "
            f"lambda actor {lambda_actor:.2f} refiner {lambda_refiner:.2f}"
        )
        print("=" * 70)

        epoch_kwargs = {
            "model": model,
            "optimizer": optimizer,
            "loss_fn": loss_fn,
            "device": device,
            "scaler": scaler,
            "lambda_actor": lambda_actor,
            "lambda_refiner": lambda_refiner,
            "lambda_predictor": config.training.lambda_predictor,
        }
        train_metrics = run_policy_epoch(dataloader=train_loader, **epoch_kwargs)
        val_metrics = run_policy_epoch(dataloader=val_loader, validation=True, **epoch_kwargs)

        train_metrics.update(lr=learning_rate, lambda_actor=lambda_actor, lambda_refiner=lambda_refiner)
        scheduler.step()

        _print_policy_epoch(train_metrics, val_metrics)
        history.append({"train": train_metrics, "val": val_metrics})
        _write_history(history, os.path.join(run_dir, "metrics.csv"))

        if val_metrics[BEST_MODEL_METRIC] < best_metric:
            best_metric = val_metrics[BEST_MODEL_METRIC]
            _save_checkpoint(
                path=os.path.join(run_dir, "best_model.pth"),
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
            )
            print(f"New best model: {BEST_MODEL_METRIC} = {best_metric:.4f} (epoch {epoch + 1})")

    return run_dir


def train_predictor(
    predictor: nn.Module,
    vision_encoder: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    config: ExperimentConfig,
    device: str,
    scaler: torch.amp.GradScaler | None = None,
) -> str:
    """Pre-train the world model on its own latent-prediction objective.

    Useful to adapt the DROID-pre-trained predictor to LIBERO before attaching
    a policy; the resulting checkpoint is then loaded with ``finetuned=True``.

    Args:
        predictor: The :class:`~viper_jepa.models.encoders.predictor.PredictorAC`.
        vision_encoder: Frozen V-JEPA 2 encoder producing the latents.
        train_loader: Training batches.
        val_loader: Validation batches.
        optimizer: Optimiser to step.
        loss_fn: Regression loss in latent space.
        config: Full experiment configuration; saved next to the checkpoint.
        device: Device to train on.
        scaler: Gradient scaler enabling mixed precision; ``None`` for float32.

    Returns:
        Path of the run directory.
    """
    run_dir = _create_run_dir(config.paths.results_dir)
    config.save(os.path.join(run_dir, "config.json"))

    print(f"Run directory: {run_dir}")
    print(f"Precision: {'mixed (fp16)' if scaler is not None else 'full (fp32)'}")

    history: list[dict[str, Any]] = []
    best_loss = float("inf")

    for epoch in range(config.training.num_epochs):
        print(f"\n{'=' * 70}")
        print(f"EPOCH {epoch + 1}/{config.training.num_epochs}")
        print("=" * 70)

        epoch_kwargs = {
            "predictor": predictor,
            "vision_encoder": vision_encoder,
            "optimizer": optimizer,
            "loss_fn": loss_fn,
            "device": device,
            "scaler": scaler,
        }
        train_metrics = run_predictor_epoch(dataloader=train_loader, **epoch_kwargs)
        val_metrics = run_predictor_epoch(dataloader=val_loader, validation=True, **epoch_kwargs)

        print(f"TRAIN      | loss {train_metrics['loss']:.4f}")
        print(f"VALIDATION | loss {val_metrics['loss']:.4f}")

        history.append({"train": train_metrics, "val": val_metrics})
        _write_history(history, os.path.join(run_dir, "metrics.csv"))

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            _save_checkpoint(
                path=os.path.join(run_dir, "best_model.pth"),
                epoch=epoch + 1,
                model=predictor,
                optimizer=optimizer,
                scheduler=None,
                config=config,
            )
            print(f"New best model: loss = {best_loss:.4f} (epoch {epoch + 1})")

    return run_dir


# --------------------------------------------------------------------------- #
# Shared bookkeeping
# --------------------------------------------------------------------------- #


def _create_run_dir(results_dir: str) -> str:
    """Create a timestamped directory for a run.

    Args:
        results_dir: Root under which run directories are created.

    Returns:
        Path of the created directory.
    """
    run_dir = os.path.join(results_dir, datetime.now().strftime("%Y_%m_%d__%H_%M"))
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _save_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: lr_scheduler.LRScheduler | None,
    config: ExperimentConfig,
) -> None:
    """Write a checkpoint that is enough to resume or to evaluate.

    The configuration is embedded so that ``scripts/evaluate.py`` can rebuild
    the exact architecture without being told the hyper-parameters again.

    Args:
        path: Destination file.
        epoch: 1-based index of the epoch being saved.
        model: Module whose ``state_dict`` is stored.
        optimizer: Optimiser whose state is stored.
        scheduler: Scheduler whose state is stored, if any.
        config: Configuration of the run.
    """
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_config": config.training.to_dict(),
        "model_config": config.model.to_dict(),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, path)


def _write_history(history: list[dict[str, dict[str, float]]], path: str) -> None:
    """Write the epoch history to CSV, rewritten after every epoch.

    Rewriting rather than appending means an interrupted run still leaves a
    complete, readable file.

    Args:
        history: One ``{"train": ..., "val": ...}`` entry per completed epoch.
        path: Destination CSV file.
    """
    frame = pd.concat(
        [
            pd.DataFrame([entry["train"] for entry in history]).add_suffix("_train"),
            pd.DataFrame([entry["val"] for entry in history]).add_suffix("_val"),
        ],
        axis=1,
    )
    frame.index = range(1, len(frame) + 1)
    frame.index.name = "Epoch"
    frame.to_csv(path)


def _print_policy_epoch(train: dict[str, float], val: dict[str, float]) -> None:
    """Print the one-screen summary of a policy epoch.

    Args:
        train: Training metrics of the epoch.
        val: Validation metrics of the epoch.
    """
    print("-" * 70)
    for name, metrics in (("TRAIN     ", train), ("VALIDATION", val)):
        print(
            f"{name} | loss {metrics['loss']:.4f} | actor {metrics['loss_actor']:.4f} | "
            f"refiner {metrics['loss_refiner']:.4f} | predictor {metrics['loss_predictor']:.4f}"
        )
    for head in ("actor", "refiner"):
        print(
            f"{head.upper():<10} | val xyz err {val[f'{head}_mae_xyz']:.4f} | "
            f"gripper err {val[f'{head}_mae_gripper']:.4f} | "
            f"orientation cos-sim {val[f'{head}_cosim_ori']:.4f}"
        )
    print("-" * 70)
