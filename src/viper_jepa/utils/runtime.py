"""Device selection and reproducibility."""

from __future__ import annotations

import random

import numpy as np
import torch


def select_device() -> str:
    """Pick the best available device.

    Returns:
        ``"cuda"`` on NVIDIA GPUs, ``"mps"`` on Apple Silicon, else ``"cpu"``.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    """Seed every random number generator used by the project.

    cuDNN is put in deterministic mode, which costs some throughput but makes
    runs comparable — the point of recording a seed in the first place.

    Args:
        seed: Seed shared by ``torch``, ``numpy`` and ``random``.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
