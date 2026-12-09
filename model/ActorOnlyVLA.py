
import torch
import torch.nn as nn

from model.modules.CLIPEncoder import CLIPEncoder
from model.modules.VJEPAEncoder import VJEPAEncoder
from model.modules.MLP import MLP


class ActorOnlyVLA(nn.Module):

    def __init__(
        self,
        vjepa_encoder_path,
        clip_model_path,
        policy="transformer",
        aggregation_mode_actor="CMA",
        num_frames=2,
        action_chunk_size=4,
        max_length=77,
        vision_dim=1408,
        language_dim=768,
        action_dim=7,
        joint_dim=7,
        embed_dim=768,
        frozen_backbone=True,
        transformer_layers=6,
        transformer_heads=12,
        transformer_ff_dim=3072,
        transformer_dropout=0.1,
        mlp_hidden_dims=(512, 256, 128),
        mlp_dropout=0.1,
        device="cuda"
    ):
        super(ActorOnlyVLA, self).__init__()

        if policy != "transformer":
            raise ValueError(f"Unsupported policy: {policy}")

        if aggregation_mode_actor not in {"CMA", "GAP", "MAX", "FULL"}:
            raise ValueError(
                f"Invalid aggregation mode: {aggregation_mode_actor}"
            )

        if not frozen_backbone:
            raise ValueError("ActorOnlyVLA requires frozen backbones")

        # Model configuration
        self.device = device
        self.policy = policy
        self.frozen_backbone = frozen_backbone

        self.num_frames = num_frames
        self.action_chunk_size = action_chunk_size
        self.max_length = max_length
        self.vision_dim = vision_dim
        self.language_dim = language_dim
        self.action_dim = action_dim
        self.joint_dim = joint_dim
        self.embed_dim = embed_dim

        self.aggregation_mode_actor = aggregation_mode_actor

        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.transformer_ff_dim = transformer_ff_dim
        self.transformer_dropout = transformer_dropout

        self.mlp_hidden_dims = mlp_hidden_dims
        self.mlp_dropout = mlp_dropout

        # ==========================================
        # BACKBONES
        # ==========================================

        self.vision_backbone = VJEPAEncoder(
            model_path=vjepa_encoder_path,
            frozen=frozen_backbone,
            device=device
        )

        self.language_backbone = CLIPEncoder(
            model_path=clip_model_path,
            max_length=max_length,
            frozen=frozen_backbone,
            device=device
        )

        # ==========================================
        # PROJECTION LAYERS
        # ==========================================

        self.vision_proj = nn.Linear(
            vision_dim, embed_dim
        )

        self.language_proj = nn.Linear(
            language_dim, embed_dim
        )

        self.joint_proj = nn.Linear(
            joint_dim, embed_dim
        )

        # ==========================================
        # LEARNABLE ACTION TOKEN
        # ==========================================

        # Same initialization as the original VIPER-JEPA
        self.action_token = nn.Parameter(
            torch.randn(1, action_chunk_size, embed_dim)
        )

        # ==========================================
        # ACTOR TRANSFORMER
        # ==========================================

        actor_decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=transformer_dropout,
            batch_first=True
        )

        self.actor = nn.TransformerDecoder(
            actor_decoder_layer,
            num_layers=transformer_layers
        )

        # ==========================================
        # ACTOR HEAD
        # ==========================================

        self.actor_head = MLP(
            input_dim=embed_dim,
            hidden_dims=mlp_hidden_dims,
            output_dim=action_dim,
            dropout=mlp_dropout
        )

    # ==============================================
    # FEATURE EXTRACTION
    # ==============================================

    def preprocess_frames(self, vision_input):

        z_frames = self.vision_backbone.preprocess_frames(
            vision_input
        )

        z_obs = self.vision_backbone(z_frames)

        return z_obs

    def preprocess_text(self, language_input):

        z_tokens = self.language_backbone.tokenization(
            language_input
        )

        eot_pos = (
            z_tokens["input_ids"]
            == self.language_backbone.tokenizer.eos_token_id
        ).int().argmax(dim=-1)

        z_text = self.language_backbone(z_tokens)

        return z_text, eot_pos

    # ==============================================
    # FORWARD
    # ==============================================

    def forward(self, language_input, vision_input, joint_input):

        # ==========================================
        # FEATURE EXTRACTION
        # ==========================================

        with torch.no_grad():
            z_obs = self.preprocess_frames(vision_input)
            z_text, eot_pos = self.preprocess_text(language_input)

        B = z_obs.shape[0]

        # ==========================================
        # END-OF-TEXT EMBEDDING
        # ==========================================

        batch_indices = torch.arange(
            B, device=z_text.device
        )

        eot_embedding = z_text[
            batch_indices, eot_pos
        ]

        # ==========================================
        # PROJECTIONS
        # ==========================================

        z_obs_proj = self.vision_proj(z_obs)

        z_text_proj = self.language_proj(
            eot_embedding
        ).unsqueeze(1)

        z_joint_proj = self.joint_proj(
            joint_input
        ).unsqueeze(1)

        # ==========================================
        # LEARNABLE ACTION TOKENS
        # ==========================================

        action_token = self.action_token.expand(
            B, -1, -1
        )

        # ==========================================
        # VISUAL AGGREGATION
        # ==========================================

        if self.aggregation_mode_actor == "FULL":

            # Preserve all visual tokens
            z_obs_context = z_obs_proj

        elif self.aggregation_mode_actor == "CMA":

            # Cross-Modal Attention pooling
            attn_logits = torch.bmm(
                z_obs_proj,
                z_text_proj.transpose(1, 2)
            )

            attn_weights = torch.softmax(
                attn_logits, dim=1
            )

            z_obs_context = torch.sum(
                z_obs_proj * attn_weights,
                dim=1,
                keepdim=True
            )

        elif self.aggregation_mode_actor == "GAP":

            # Global Average Pooling
            z_obs_context = torch.mean(
                z_obs_proj,
                dim=1,
                keepdim=True
            )

        elif self.aggregation_mode_actor == "MAX":

            # Global Max Pooling
            z_obs_context = torch.max(
                z_obs_proj,
                dim=1,
                keepdim=True
            )[0]

        # ==========================================
        # ACTOR CONTEXT
        # ==========================================

        actor_context = torch.cat(
            [
                z_obs_context,
                z_text_proj,
                z_joint_proj
            ],
            dim=1
        )

        # ==========================================
        # ACTOR TRANSFORMER
        # ==========================================

        latent_actor_action = self.actor(
            action_token,
            actor_context
        )

        # ==========================================
        # ACTOR HEAD
        # ==========================================

        actor_action = self.actor_head(
            latent_actor_action.reshape(
                B * self.action_chunk_size,
                -1
            )
        )

        actor_action = actor_action.reshape(
            B,
            self.action_chunk_size,
            self.action_dim
        )

        return actor_action

    # ==============================================
    # MODEL INFORMATION
    # ==============================================

    def print_model_info(self):

        print("\n========== ACTOR-ONLY VLA ==========")

        print(f"Policy: {self.policy}")
        print(f"Aggregation: {self.aggregation_mode_actor}")
        print(f"Observed Frames: {self.num_frames}")
        print(f"Action Chunk Size: {self.action_chunk_size}")
        print(f"Embedding Dimension: {self.embed_dim}")
        print(f"Transformer Layers: {self.transformer_layers}")
        print(f"Attention Heads: {self.transformer_heads}")
        print(f"FFN Dimension: {self.transformer_ff_dim}")

        components = {
            "Vision Backbone (V-JEPA2)": self.vision_backbone,
            "Language Backbone (CLIP)": self.language_backbone,
            "Vision Projector": self.vision_proj,
            "Language Projector": self.language_proj,
            "Joint Projector": self.joint_proj,
            "Actor": self.actor,
            "Actor Head": self.actor_head,
            "Learnable Action Token": self.action_token
        }

        print("\n========== PARAMETERS BY COMPONENT ==========")

        for name, component in components.items():

            if isinstance(component, nn.Parameter):
                params = [component]
            else:
                params = list(component.parameters())

            total = sum(
                p.numel() for p in params
            )

            trainable = sum(
                p.numel() for p in params
                if p.requires_grad
            )

            frozen = total - trainable

            print(
                f"{name:<30} "
                f"Total: {total:>12,} | "
                f"Trainable: {trainable:>12,} | "
                f"Frozen: {frozen:>12,}"
            )

        # ==========================================
        # TOTAL PARAMETERS
        # ==========================================

        total_params = sum(
            p.numel() for p in self.parameters()
        )

        trainable_params = sum(
            p.numel() for p in self.parameters()
            if p.requires_grad
        )

        frozen_params = total_params - trainable_params

        print("\n========== TOTAL MODEL PARAMETERS ==========")

        print(
            f"Total:     {total_params:,} "
            f"({total_params / 1e6:.2f}M)"
        )

        print(
            f"Trainable: {trainable_params:,} "
            f"({trainable_params / 1e6:.2f}M)"
        )

        print(
            f"Frozen:    {frozen_params:,} "
            f"({frozen_params / 1e6:.2f}M)"
        )
