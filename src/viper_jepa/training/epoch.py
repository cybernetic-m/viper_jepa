"""A single pass over a dataloader, for the policy and for the world model."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from viper_jepa.training.metrics import MetricAccumulator, action_metrics

#: Maximum gradient norm for policy training. The transformer decoders are
#: unstable without it. Standalone predictor pre-training runs unclipped.
GRAD_CLIP_NORM = 1.0


def run_policy_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str,
    scaler: torch.amp.GradScaler | None = None,
    lambda_actor: float = 1.0,
    lambda_refiner: float = 1.0,
    lambda_predictor: float = 1.0,
    validation: bool = False,
) -> dict[str, float]:
    """Run one training or validation epoch of the policy.

    The objective has three terms: the actor and the refiner are both
    regressed onto the demonstrated action chunk, while the world model is
    regressed onto the true latent of the next frame. That third term keeps the
    predictor honest — without it, it could drift into producing whatever
    latent makes the refiner's job easiest.

    Args:
        model: The :class:`~viper_jepa.models.ActionJEPA` policy.
        dataloader: Source of batches.
        optimizer: Optimiser; unused when ``validation`` is set.
        loss_fn: Regression loss applied to all three terms.
        device: Device the batch is moved to.
        scaler: Gradient scaler enabling mixed precision; ``None`` for float32.
        lambda_actor: Weight of the actor term.
        lambda_refiner: Weight of the refiner term.
        lambda_predictor: Weight of the world-model consistency term.
        validation: Disable gradients and parameter updates.

    Returns:
        Epoch averages: ``loss``, the three per-term losses, and the actor and
        refiner action metrics.
    """
    model.train(mode=not validation)
    accumulator = MetricAccumulator()
    progress = tqdm(dataloader, desc="Validation" if validation else "Training")

    with torch.no_grad() if validation else torch.enable_grad():
        for batch in progress:
            vision_input = batch["vision_input"].to(device)
            joint_input = batch["joint_input"].to(device)
            action_target = batch["action_seq_target"].to(device)
            vision_target = batch["vision_target"].to(device)
            text_input = batch["text_input"]
            if torch.is_tensor(text_input):
                text_input = text_input.to(device)

            # Target of the world-model term: the true latent of the next frame.
            with torch.no_grad():
                z_target = model.preprocess_frames(vision_target)

            with autocast(device_type="cuda", enabled=(device == "cuda")):
                actor_action, refiner_action, z_pred = model(text_input, vision_input, joint_input)

                loss_actor = loss_fn(actor_action, action_target)
                loss_refiner = loss_fn(refiner_action, action_target)
                loss_predictor = loss_fn(z_pred, z_target)
                loss = (
                    lambda_actor * loss_actor
                    + lambda_refiner * loss_refiner
                    + lambda_predictor * loss_predictor
                )

            if not validation:
                _optimisation_step(model, optimizer, loss, scaler)

            accumulator.update(
                {
                    "loss": loss.item(),
                    "loss_actor": loss_actor.item(),
                    "loss_refiner": loss_refiner.item(),
                    "loss_predictor": loss_predictor.item(),
                    **action_metrics(actor_action, action_target, "actor"),
                    **action_metrics(refiner_action, action_target, "refiner"),
                }
            )
            progress.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "actor": f"{loss_actor.item():.4f}",
                    "refiner": f"{loss_refiner.item():.4f}",
                    "pred": f"{loss_predictor.item():.4f}",
                }
            )

    return accumulator.average()


def run_predictor_epoch(
    predictor: nn.Module,
    vision_encoder: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str,
    scaler: torch.amp.GradScaler | None = None,
    validation: bool = False,
) -> dict[str, float]:
    """Run one epoch of standalone world-model pre-training.

    The predictor is trained on its own objective — given the latent of the
    current tubelet and the action taken, reproduce the latent of the next
    tubelet — so it can be adapted to LIBERO before any policy is attached.

    Args:
        predictor: The :class:`~viper_jepa.models.encoders.predictor.PredictorAC`.
        vision_encoder: Frozen V-JEPA 2 encoder producing the latents.
        dataloader: Source of batches from
            :class:`~viper_jepa.data.predictor_dataset.PredictorDataset`.
        optimizer: Optimiser; unused when ``validation`` is set.
        loss_fn: Regression loss in latent space.
        device: Device the batch is moved to.
        scaler: Gradient scaler enabling mixed precision; ``None`` for float32.
        validation: Disable gradients and parameter updates.

    Returns:
        Epoch average of the latent-space loss, under the key ``loss``.
    """
    predictor.train(mode=not validation)
    vision_encoder.eval()
    accumulator = MetricAccumulator()
    progress = tqdm(dataloader, desc="Validation" if validation else "Training")

    with torch.no_grad() if validation else torch.enable_grad():
        for batch in progress:
            frames_current = batch["frames_current"].to(device)
            frames_next = batch["frames_next"].to(device)
            action = batch["action"].to(device).unsqueeze(1)

            with autocast(device_type="cuda", enabled=(device == "cuda")):
                with torch.no_grad():
                    z_current = vision_encoder(frames_current)
                    z_next = vision_encoder(frames_next)

                z_pred, _, _ = predictor(z_current, action)
                loss = loss_fn(z_pred, z_next)

            if not validation:
                # No clipping here: the predictor alone trains stably, and
                # clipping would change the dynamics of the official weights.
                _optimisation_step(predictor, optimizer, loss, scaler, clip_norm=None)

            accumulator.update({"loss": loss.item()})
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

    return accumulator.average()


def _optimisation_step(
    module: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss: torch.Tensor,
    scaler: torch.amp.GradScaler | None,
    clip_norm: float | None = GRAD_CLIP_NORM,
) -> None:
    """Back-propagate, optionally clip the gradients, and step the optimiser.

    With mixed precision the gradients must be unscaled before clipping, or the
    threshold would apply to scaled values and carry no consistent meaning.

    Args:
        module: Module whose gradients are clipped.
        optimizer: Optimiser to step.
        loss: Scalar loss to back-propagate.
        scaler: Gradient scaler, or ``None`` for plain float32 training.
        clip_norm: Maximum gradient norm, or ``None`` to skip clipping.
    """
    optimizer.zero_grad()

    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

    if clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=clip_norm)

    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
