"""Plain multi-layer perceptron used as the actor/refiner regression head."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Stack of ``Linear -> ReLU -> Dropout`` blocks ending in a linear output.

    Args:
        input_dim: Width of the input features.
        hidden_dims: Width of each hidden layer, in order.
        output_dim: Width of the output.
        dropout: Dropout probability; no dropout layer is added when ``0``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the MLP.

        Args:
            x: Input tensor of shape ``(..., input_dim)``.

        Returns:
            Tensor of shape ``(..., output_dim)``.
        """
        return self.mlp(x)
