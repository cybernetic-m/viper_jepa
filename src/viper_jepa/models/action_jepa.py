"""The VIPER-JEPA policy: an actor whose actions are refined by a world model.

Data flow of a single forward pass::

    frames    --V-JEPA 2 encoder--> z_obs   ---.
    text      --CLIP text encoder-> z_text  ---+--> ACTOR   --> actor_action
    joints    --linear projection-> z_joint ---'                    |
                                                                    v
                        z_obs + actor_action[0] --predictor--> z_pred (imagined future)
                                                                    |
    actor context + pooled z_pred  ----------------> REFINER  --> refiner_action

The actor proposes an action chunk from what it currently sees. The world model
imagines the observation that the first proposed action would produce, and the
refiner corrects the chunk in light of that imagined outcome.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from viper_jepa.config import ModelConfig, PathsConfig
from viper_jepa.models.aggregation import aggregate_tokens
from viper_jepa.models.encoders.clip import CLIPEncoder
from viper_jepa.models.encoders.mlp import MLP
from viper_jepa.models.encoders.predictor import PredictorAC
from viper_jepa.models.encoders.vjepa import VJEPAEncoder


class ActionJEPA(nn.Module):
    """Vision-language-action policy with a world-model refinement stage.

    Attribute names are part of the on-disk contract: they become the keys of
    ``state_dict``, so renaming any submodule breaks every existing checkpoint.

    Args:
        config: Architecture hyper-parameters.
        vjepa_encoder_path: Local path of the V-JEPA 2 encoder weights.
        vjepa_predictor_path: Local path of the action-conditioned predictor.
        clip_model_path: Local path of the CLIP weights.
        device: Device the backbones are built on.
    """

    def __init__(
        self,
        config: ModelConfig,
        vjepa_encoder_path: str,
        vjepa_predictor_path: str,
        clip_model_path: str,
        device: str = "cuda",
    ) -> None:
        super().__init__()

        self.config = config
        self.device = device
        # Frequently read attributes are mirrored for convenience: the
        # evaluation loop sizes its frame buffer from ``num_frames``.
        self.num_frames = config.num_frames
        self.action_dim = config.action_dim
        self.action_chunk_size = config.action_chunk_size

        # --- Backbones ---------------------------------------------------- #
        self.vision_backbone = VJEPAEncoder(
            model_path=vjepa_encoder_path,
            frozen=config.frozen_backbone,
            device=device,
        )
        self.language_backbone = CLIPEncoder(
            model_path=clip_model_path,
            max_length=config.max_length,
            frozen=config.frozen_backbone,
            device=device,
        )
        # The predictor is always trainable: the world-model consistency loss
        # adapts it from DROID to LIBERO during policy training.
        self.predictor = PredictorAC(
            model_path=vjepa_predictor_path,
            num_frames=config.num_frames,
            action_dim=config.action_dim,
            frozen=False,
            device=device,
        )

        # --- Projections into the shared latent space --------------------- #
        embed_dim = config.embed_dim
        self.joint_proj = nn.Linear(config.joint_dim, embed_dim)
        self.language_proj = nn.Linear(config.language_dim, embed_dim)
        self.vision_proj = nn.Linear(config.vision_dim, embed_dim)

        # One learnable query per action of the chunk; the decoders turn these
        # queries into the latent actions the heads regress from.
        self.action_token = nn.Parameter(torch.randn(1, config.action_chunk_size, embed_dim))

        # --- Decoders and regression heads -------------------------------- #
        self.actor = _build_decoder(config)
        self.refiner = _build_decoder(config)
        self.actor_head = MLP(
            input_dim=embed_dim,
            hidden_dims=config.mlp_hidden_dims,
            output_dim=config.action_dim,
            dropout=config.mlp_dropout,
        )
        self.refiner_head = MLP(
            input_dim=embed_dim,
            hidden_dims=config.mlp_hidden_dims,
            output_dim=config.action_dim,
            dropout=config.mlp_dropout,
        )

    @classmethod
    def from_configs(
        cls,
        model_config: ModelConfig,
        paths: PathsConfig,
        device: str = "cuda",
    ) -> ActionJEPA:
        """Build the policy from the experiment configuration.

        Args:
            model_config: Architecture hyper-parameters.
            paths: Filesystem layout, used to locate the backbone weights.
            device: Device the backbones are built on.

        Returns:
            The instantiated policy, not yet moved to ``device``.
        """
        return cls(
            config=model_config,
            vjepa_encoder_path=paths.vjepa_encoder_path,
            vjepa_predictor_path=paths.vjepa_predictor_path,
            clip_model_path=paths.clip_encoder_path,
            device=device,
        )

    # ------------------------------------------------------------------ #
    # Feature extraction
    # ------------------------------------------------------------------ #

    def preprocess_frames(self, vision_input: torch.Tensor) -> torch.Tensor:
        """Encode raw frames into V-JEPA 2 patch tokens.

        Also used by the training loop to encode the target frame of the
        world-model consistency loss.

        Args:
            vision_input: Raw ``uint8`` frames, shape ``(B, num_frames, H, W, 3)``.

        Returns:
            Token tensor of shape ``(B, N, vision_dim)``.
        """
        return self.vision_backbone(self.vision_backbone.preprocess_frames(vision_input))

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        language_input: str | list[str],
        vision_input: torch.Tensor,
        joint_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict an action chunk, then refine it with the world model.

        Args:
            language_input: Task instruction, one string per batch element.
            vision_input: Raw ``uint8`` frames, shape ``(B, num_frames, H, W, 3)``.
            joint_input: Joint positions, shape ``(B, joint_dim)``.

        Returns:
            Tuple ``(actor_action, refiner_action, z_pred)`` where both action
            tensors have shape ``(B, action_chunk_size, action_dim)`` and
            ``z_pred`` holds the imagined next-observation tokens.
        """
        # The backbones are frozen feature extractors; gradients start at the
        # projection layers.
        with torch.no_grad():
            z_obs = self.preprocess_frames(vision_input)
            z_sentence = self.language_backbone.encode_sentence(language_input)

        batch_size = z_obs.shape[0]

        z_obs_proj = self.vision_proj(z_obs)
        z_text_proj = self.language_proj(z_sentence).unsqueeze(1)
        z_joint_proj = self.joint_proj(joint_input).unsqueeze(1)

        action_token = self.action_token.expand(batch_size, -1, -1)

        # --- Actor: act on what is currently observed --------------------- #
        z_obs_context = aggregate_tokens(z_obs_proj, self.config.aggregation_mode_actor, query=z_text_proj)
        actor_context = torch.cat([z_obs_context, z_text_proj, z_joint_proj], dim=1)
        actor_action = self._decode(self.actor, self.actor_head, action_token, actor_context)

        # --- World model: imagine the effect of the first action ---------- #
        # Only the most recent latent time step conditions the prediction.
        z_obs_last = z_obs[:, -self.predictor.tokens_per_frame :, :]
        z_pred, _, _ = self.predictor(z_obs_last, actor_action[:, 0:1, :])
        z_pred_proj = self.vision_proj(z_pred)

        # --- Refiner: correct the chunk given the imagined future ---------- #
        z_pred_context = aggregate_tokens(
            z_pred_proj, self.config.aggregation_mode_refiner, query=z_text_proj
        )
        refiner_context = torch.cat([actor_context, z_pred_context], dim=1)
        refiner_action = self._decode(self.refiner, self.refiner_head, action_token, refiner_context)

        return actor_action, refiner_action, z_pred

    def _decode(
        self,
        decoder: nn.TransformerDecoder,
        head: MLP,
        action_token: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """Run one decoder and regress its latent queries into actions.

        Args:
            decoder: Actor or refiner transformer decoder.
            head: Matching regression head.
            action_token: Learnable queries, shape ``(B, chunk, embed_dim)``.
            context: Memory attended by the decoder, shape ``(B, M, embed_dim)``.

        Returns:
            Action chunk of shape ``(B, action_chunk_size, action_dim)``.
        """
        batch_size = action_token.shape[0]
        latent = decoder(action_token, context)
        actions = head(latent.view(batch_size * self.action_chunk_size, -1))
        return actions.view(batch_size, self.action_chunk_size, self.action_dim)

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #

    def parameter_counts(self) -> dict[str, int]:
        """Count total and trainable parameters, overall and per component.

        Returns:
            Mapping from component name to trainable parameter count, plus the
            ``"total"`` and ``"trainable"`` totals.
        """
        counts = {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
        for name, module in self.named_children():
            counts[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return counts

    def summary(self) -> str:
        """Return a short human-readable description of the model.

        Returns:
            Multi-line string listing the configuration and the parameter
            budget, which is what actually matters when backbones are frozen.
        """
        counts = self.parameter_counts()
        lines = [
            "ActionJEPA",
            f"  frames={self.num_frames}  chunk={self.action_chunk_size}  embed_dim={self.config.embed_dim}",
            f"  aggregation: actor={self.config.aggregation_mode_actor} "
            f"refiner={self.config.aggregation_mode_refiner}",
            f"  frozen backbone: {self.config.frozen_backbone}",
            f"  parameters: {counts['trainable']:,} trainable / {counts['total']:,} total",
        ]
        lines += [
            f"    {name:<20} {counts[name]:>12,}" for name, _ in self.named_children() if counts[name] > 0
        ]
        return "\n".join(lines)


def _build_decoder(config: ModelConfig) -> nn.TransformerDecoder:
    """Build a transformer decoder from the model configuration.

    Args:
        config: Architecture hyper-parameters.

    Returns:
        A batch-first :class:`~torch.nn.TransformerDecoder`.
    """
    layer = nn.TransformerDecoderLayer(
        d_model=config.embed_dim,
        nhead=config.transformer_heads,
        dim_feedforward=config.transformer_ff_dim,
        dropout=config.transformer_dropout,
        batch_first=True,
    )
    return nn.TransformerDecoder(layer, num_layers=config.transformer_layers)
