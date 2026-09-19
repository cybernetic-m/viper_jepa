"""V-JEPA 2 vision encoder wrapper."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from transformers import AutoModel, AutoVideoProcessor


class VJEPAEncoder(nn.Module):
    """Encodes a stack of RGB frames into V-JEPA 2 patch tokens.

    The encoder processes frames in tubelets of two and emits
    ``tokens_per_frame`` tokens per tubelet, so a ``num_frames`` window yields
    ``num_frames // 2 * tokens_per_frame`` tokens of width ``vision_dim``.

    Args:
        model_path: Local directory holding the Hugging Face weights.
        frozen: Freeze the encoder and keep it in eval mode.
        device: Device the preprocessed tensors are moved to.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
    """

    def __init__(self, model_path: str, frozen: bool = True, device: str = "cpu") -> None:
        super().__init__()

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"V-JEPA 2 encoder not found in {model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )

        self.device = device
        self.frozen = frozen

        # ``local_files_only`` keeps the constructor offline: a missing file is
        # an error, never a silent download.
        model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.vision_encoder = model.encoder
        self.vision_processor = AutoVideoProcessor.from_pretrained(model_path, local_files_only=True)

        self.vision_encoder.requires_grad_(not frozen)
        self.vision_encoder.train(mode=not frozen)

    def preprocess_frames(self, video_frames, device: str | None = None) -> torch.Tensor:
        """Normalise and patchify raw frames.

        Args:
            video_frames: Frames as ``uint8`` arrays/tensors shaped
                ``(..., T, H, W, 3)``.
            device: Override for the destination device.

        Returns:
            Pixel-value tensor accepted by :meth:`forward`.
        """
        processed = self.vision_processor(videos=video_frames, return_tensors="pt")
        return processed.to(device or self.device)["pixel_values_videos"]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode preprocessed pixels into patch tokens.

        Args:
            pixel_values: Output of :meth:`preprocess_frames`.

        Returns:
            Tensor of shape ``(B, num_tokens, vision_dim)``.
        """
        if self.frozen:
            with torch.no_grad():
                return self.vision_encoder(pixel_values).last_hidden_state
        return self.vision_encoder(pixel_values).last_hidden_state
