"""Model definitions: the policy, its encoders and the pooling strategies.

:class:`~viper_jepa.models.action_jepa.ActionJEPA` is exposed lazily so that
importing a leaf module — ``aggregation``, for instance — does not pull in
``transformers`` and ``jepa-wms``.
"""

from __future__ import annotations

from typing import Any

from viper_jepa.models.aggregation import aggregate_tokens

__all__ = ["ActionJEPA", "aggregate_tokens"]


def __getattr__(name: str) -> Any:
    """Import the heavyweight model on first access (PEP 562).

    Args:
        name: Attribute being looked up on the package.

    Returns:
        The requested attribute.

    Raises:
        AttributeError: If the package has no such attribute.
    """
    if name == "ActionJEPA":
        from viper_jepa.models.action_jepa import ActionJEPA

        return ActionJEPA
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
