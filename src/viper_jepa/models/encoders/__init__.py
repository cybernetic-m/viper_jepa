"""Pre-trained backbones and the small MLP head.

Only :class:`~viper_jepa.models.encoders.mlp.MLP` is imported eagerly; the
others pull in ``transformers`` or ``jepa-wms`` and are imported on demand.
"""

from viper_jepa.models.encoders.mlp import MLP

__all__ = ["MLP"]
