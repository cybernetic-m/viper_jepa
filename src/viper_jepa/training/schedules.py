"""How the actor and refiner loss weights evolve during training."""

from __future__ import annotations


def constant_weights(epoch: int, total_epochs: int) -> tuple[float, float]:
    """Weight the actor and the refiner equally for the whole run.

    Args:
        epoch: Zero-based epoch index (unused).
        total_epochs: Total number of epochs (unused).

    Returns:
        Tuple ``(lambda_actor, lambda_refiner)``, always ``(1.0, 1.0)``.
    """
    del epoch, total_epochs
    return 1.0, 1.0


def curriculum_weights(epoch: int, total_epochs: int) -> tuple[float, float]:
    """Shift emphasis from the actor to the refiner as training progresses.

    The refiner corrects the actor's proposal, so early on it is learning from
    a moving target and its gradient is mostly noise. The schedule therefore
    lets the actor stabilise first and only then makes the refiner dominant:

    * first 10% — refiner ramps from 0.5 to 1.0 while the actor stays at 1.0;
    * 10% to 50% — actor decays to 0.5 while the refiner grows to 2.0;
    * remainder — held at 0.5 / 2.0.

    Args:
        epoch: Zero-based epoch index.
        total_epochs: Total number of epochs, used to normalise progress.

    Returns:
        Tuple ``(lambda_actor, lambda_refiner)``.
    """
    progress = epoch / total_epochs

    if progress <= 0.1:
        alpha = progress / 0.1
        return 1.0, 0.5 + alpha * 0.5

    if progress <= 0.5:
        alpha = (progress - 0.1) / 0.4
        return 1.0 - alpha * 0.5, 1.0 + alpha

    return 0.5, 2.0


#: Schedules selectable through ``training.loss_weight_schedule``.
SCHEDULES = {
    "constant": constant_weights,
    "curriculum": curriculum_weights,
}


def get_loss_weights(schedule: str, epoch: int, total_epochs: int) -> tuple[float, float]:
    """Look up a schedule by name and evaluate it.

    Args:
        schedule: Schedule name, a key of :data:`SCHEDULES`.
        epoch: Zero-based epoch index.
        total_epochs: Total number of epochs.

    Returns:
        Tuple ``(lambda_actor, lambda_refiner)``.

    Raises:
        ValueError: If ``schedule`` is unknown.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown loss weight schedule {schedule!r}; expected one of {list(SCHEDULES)}")
    return SCHEDULES[schedule](epoch, total_epochs)
