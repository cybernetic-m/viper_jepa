"""Pooling of a token sequence into a single context vector.

Both the actor and the refiner need to compress a variable-length sequence of
patch tokens into one token before it is handed to a transformer decoder. The
three strategies live here so the two call sites cannot drift apart.
"""

from __future__ import annotations

import torch

from viper_jepa.config import AGGREGATION_MODES


def aggregate_tokens(
    tokens: torch.Tensor,
    mode: str,
    query: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool a token sequence into a single context token.

    Args:
        tokens: Token sequence of shape ``(B, N, D)``.
        mode: Pooling strategy.

            * ``"CMA"`` — cross-modal attention: the tokens are weighted by
              their similarity to ``query``, so the language instruction
              decides which patches matter.
            * ``"GAP"`` — global average pooling.
            * ``"MAX"`` — global max pooling.
        query: Query token of shape ``(B, 1, D)``. Required by ``"CMA"``.

    Returns:
        Context tensor of shape ``(B, 1, D)``.

    Raises:
        ValueError: If ``mode`` is unknown, or if ``"CMA"`` is used without a
            query.
    """
    if mode == "CMA":
        if query is None:
            raise ValueError("aggregation mode 'CMA' requires a query tensor")
        attention_logits = torch.bmm(tokens, query.transpose(1, 2))  # (B, N, 1)
        attention_weights = torch.softmax(attention_logits, dim=1)
        return torch.sum(tokens * attention_weights, dim=1, keepdim=True)

    if mode == "GAP":
        return torch.mean(tokens, dim=1, keepdim=True)

    if mode == "MAX":
        return torch.max(tokens, dim=1, keepdim=True)[0]

    raise ValueError(f"unknown aggregation mode {mode!r}; expected one of {AGGREGATION_MODES}")
