"""Interpretable metrics for action prediction.

The training loss is a single L1 number over a 7-D action, which mixes
quantities with different units and scales. These metrics split it into the
three parts a roboticist actually reasons about: where the gripper goes, how it
is oriented, and whether it opens or closes.
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F


def action_metrics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    prefix: str,
) -> dict[str, float]:
    """Break an action chunk down into per-component errors.

    Args:
        predicted: Predicted actions, shape ``(B, chunk, 7)``.
        target: Ground-truth actions, same shape.
        prefix: Namespace for the returned keys, e.g. ``"actor"``.

    Returns:
        Mapping with three entries:

        * ``<prefix>_mae_xyz`` — mean absolute translation error.
        * ``<prefix>_mae_gripper`` — mean absolute gripper error, on a scale
          where the command lives in ``[-1, 1]``.
        * ``<prefix>_cosim_ori`` — cosine similarity between the predicted and
          target axis-angle rotations. Cosine similarity rather than a distance
          because only the rotation *direction* is comparable across magnitudes.
    """
    with torch.no_grad():
        predicted_orientation = predicted[:, :, 3:6].reshape(-1, 3)
        target_orientation = target[:, :, 3:6].reshape(-1, 3)
        return {
            f"{prefix}_mae_xyz": torch.abs(predicted[:, :, :3] - target[:, :, :3]).mean().item(),
            f"{prefix}_mae_gripper": torch.abs(predicted[:, :, -1] - target[:, :, -1]).mean().item(),
            f"{prefix}_cosim_ori": F.cosine_similarity(predicted_orientation, target_orientation, dim=-1)
            .mean()
            .item(),
        }


class MetricAccumulator:
    """Running mean of a dictionary of scalars.

    Keeps the per-epoch bookkeeping in one place instead of one accumulator
    variable per metric.
    """

    def __init__(self) -> None:
        self._sums: dict[str, float] = defaultdict(float)
        self._count = 0

    def update(self, values: dict[str, float]) -> None:
        """Add one batch worth of metrics.

        Args:
            values: Scalar metrics for the current batch.
        """
        for key, value in values.items():
            self._sums[key] += value
        self._count += 1

    def average(self) -> dict[str, float]:
        """Return the mean of every metric seen so far.

        Returns:
            Mapping from metric name to its mean; empty if nothing was added.
        """
        if self._count == 0:
            return {}
        return {key: total / self._count for key, total in self._sums.items()}
