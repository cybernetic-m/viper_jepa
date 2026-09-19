"""Action-conditioned V-JEPA 2 predictor (the world model).

Given the latent tokens of the current observation and a candidate action, the
predictor rolls the latent state forward and returns the tokens of the
predicted next observation. It is the component that lets the policy "imagine"
the consequence of an action before committing to it.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from viper_jepa.third_party import ensure_jepa_wms

ensure_jepa_wms()

from src.models.ac_predictor import VisionTransformerPredictorAC  # noqa: E402
from src.models.utils.modules import build_action_block_causal_attention_mask  # noqa: E402


class PredictorAC(nn.Module):
    """Wrapper around ``jepa-wms``' :class:`VisionTransformerPredictorAC`.

    Args:
        model_path: Local path of the ``vjepa2_ac_droid.pth.tar`` checkpoint,
            or of a checkpoint produced by ``scripts/train_predictor.py``.
        num_frames: Frames in the observation window. V-JEPA 2 groups frames in
            tubelets of two, hence ``T = num_frames // 2`` latent time steps.
        grid_h: Patch-grid height (256 / 16 for a 256x256 input).
        grid_w: Patch-grid width.
        cond_tokens: Conditioning tokens (action + proprioception) prepended to
            each time step by the attention mask.
        embed_dim: Width of the incoming V-JEPA 2 tokens.
        predictor_embed_dim: Internal width of the predictor.
        action_dim: Width of the action vector.
        depth: Number of predictor blocks.
        frozen: Freeze the predictor and keep it in eval mode.
        finetuned: Read the weights from the ``model_state_dict`` key written by
            our own training loop instead of the ``predictor`` key used by the
            official release.
        device: Device the predictor and its attention mask live on.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
    """

    def __init__(
        self,
        model_path: str,
        num_frames: int,
        grid_h: int = 16,
        grid_w: int = 16,
        cond_tokens: int = 2,
        embed_dim: int = 1408,
        predictor_embed_dim: int = 1024,
        action_dim: int = 7,
        depth: int = 24,
        frozen: bool = True,
        finetuned: bool = False,
        device: str = "cpu",
    ) -> None:
        super().__init__()

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"V-JEPA 2 AC predictor not found in {model_path}. "
                "Run 'python scripts/download_models.py' to download it."
            )

        self.device = device
        self.frozen = frozen
        self.num_frames = num_frames
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.cond_tokens = cond_tokens
        # Latent time steps: V-JEPA 2 collapses every pair of frames into one.
        self.T = num_frames // 2

        self.predictor = VisionTransformerPredictorAC(
            embed_dim=embed_dim,
            predictor_embed_dim=predictor_embed_dim,
            action_embed_dim=action_dim,
            img_size=(grid_h * 16, grid_w * 16),
            patch_size=16,
            depth=depth,
        ).to(device)

        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint["model_state_dict"] if finetuned else checkpoint["predictor"]
        self.predictor.load_state_dict(_strip_prefixes(state_dict))

        # Block-causal mask: a time step may attend to itself and to the past,
        # never to the future.
        mask = build_action_block_causal_attention_mask(
            self.T, self.grid_h, self.grid_w, add_tokens=self.cond_tokens
        )
        self.predictor.attn_mask = mask.to(device)
        self.predictor.is_frame_causal = True

        self.predictor.requires_grad_(not frozen)
        self.predictor.train(mode=not frozen)

    @property
    def tokens_per_frame(self) -> int:
        """Number of patch tokens produced for a single latent time step."""
        return self.grid_h * self.grid_w

    def forward(
        self,
        x: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor | None = None,
        extrinsics: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict the latent tokens of the next observation.

        Args:
            x: Current observation tokens, shape ``(B, T * tokens_per_frame, embed_dim)``.
            actions: Candidate actions, shape ``(B, T, action_dim)``.
            states: Optional proprioceptive conditioning; zeros when omitted.
            extrinsics: Optional camera extrinsics.

        Returns:
            Tuple ``(predicted_tokens, action_features, proprio_features)``.
        """
        if states is None:
            states = torch.zeros(x.shape[0], self.T, 1, 1024, device=x.device)
        return self.predictor(x, actions, states, extrinsics)


def _strip_prefixes(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Drop the wrapper prefixes found in the two checkpoint flavours.

    The official release stores keys as ``module.predictor_blocks.…`` (from
    ``DistributedDataParallel``), while our fine-tuning loop stores them as
    ``predictor.predictor_blocks.…``. Both are normalised to bare names.

    Args:
        state_dict: Raw state dictionary read from the checkpoint.

    Returns:
        State dictionary with the prefixes removed.
    """
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "predictor."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        cleaned[key] = value
    return cleaned
