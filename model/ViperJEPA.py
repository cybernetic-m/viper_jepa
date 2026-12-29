import torch
import torch.nn as nn
from model.modules.PredictorAC import PredictorAC
from model.modules.CLIPEncoder import CLIPEncoder
from model.modules.VJEPAEncoder import VJEPAEncoder
from model.modules.MLP import MLP
from model.modules.TransformerPooling import TrasformerPooling
#from src.models.utils.modules import build_action_block_causal_attention_mask

class ViperJEPA(nn.Module):
    def __init__(self, 
                 vjepa_encoder_path, 
                 vjepa_predictor_path,
                 clip_model_path,
                 num_frames=2,
                 action_chunk_size = 4,
                 vision_dim = 1408,
                 language_dim = 768,
                 action_dim = 7,
                 joint_dim = 7, 
                 embed_dim = 768,
                 transformer_layers = 6,
                 transformer_heads = 8,
                 transformer_ff_dim = 2048,
                 transformer_dropout = 0.1,
                 mlp_hidden_dims = [512, 256, 128],
                 mlp_dropout = 0.1,
                 frozen_backbone = True,
                 aggregation_mode_actor = "CMA",
                 aggregation_mode_refiner = "MAX",
                 refiner_future_source = "predictor",
                 pooling_num_queries = 16,
                 pooling_num_layers = 2,
                 pooling_ff_dim = 1536,
                 pooling_transformer_heads = 8,
                 camera_view = "agentview",
                 device="cuda"):
        super(ViperJEPA, self).__init__()

        self.device = device
        self.vision_dim = vision_dim
        self.language_dim = language_dim
        self.action_dim = action_dim
        self.num_frames = num_frames
        self.frozen_backbone = frozen_backbone
        self.joint_dim = joint_dim
        self.embed_dim = embed_dim
        self.transformer_layers = transformer_layers
        self.transformer_heads = transformer_heads
        self.transformer_ff_dim = transformer_ff_dim
        self.transformer_dropout = transformer_dropout
        self.mlp_hidden_dims = mlp_hidden_dims
        self.mlp_dropout = mlp_dropout
        self.action_chunk_size = action_chunk_size
        self.aggregation_mode_actor = aggregation_mode_actor
        self.aggregation_mode_refiner = aggregation_mode_refiner
        self.refiner_future_source = refiner_future_source
        self.pooling_num_queries = pooling_num_queries
        self.pooling_num_layers = pooling_num_layers
        self.pooling_ff_dim = pooling_ff_dim
        self.pooling_transformer_heads = pooling_transformer_heads
        self.policy = 'transformer'

        if camera_view not in ("agentview", "eye_in_hand", "both"):
            raise ValueError(f"Invalid camera view: {camera_view}")

        self.camera_view = camera_view

        self.vision_backbone = VJEPAEncoder(model_path=vjepa_encoder_path, frozen=frozen_backbone, device=device)
        self.language_backbone = CLIPEncoder(model_path=clip_model_path, frozen=frozen_backbone, device=device)
        
        self.predictor = PredictorAC(model_path=vjepa_predictor_path, num_frames=self.num_frames, frozen=False, device=device)
  
        self.joint_proj = nn.Linear(joint_dim, embed_dim)
        self.language_proj = nn.Linear(language_dim, embed_dim)
        self.vision_proj = nn.Linear(vision_dim, embed_dim)

        self.camera_embeddings = nn.Parameter(torch.randn(2, embed_dim) * 0.02) if self.camera_view == "both" else None

        self.visual_pooling_actor = None
        self.visual_pooling_refiner = None

        if self.aggregation_mode_actor == "LEARNABLE":
            self.visual_pooling_actor = TrasformerPooling(
                embed_dim=self.embed_dim,
                pooling_num_queries=self.pooling_num_queries,
                pooling_num_heads=self.pooling_transformer_heads,
                pooling_num_layers=self.pooling_num_layers,
                pooling_ff_dim=self.pooling_ff_dim,
                dropout=transformer_dropout
            )
        if self.aggregation_mode_refiner == "LEARNABLE":
            self.visual_pooling_refiner = TrasformerPooling(
                embed_dim=self.embed_dim,
                pooling_num_queries=self.pooling_num_queries,
                pooling_num_heads=self.pooling_transformer_heads,
                pooling_num_layers=self.pooling_num_layers,
                pooling_ff_dim=self.pooling_ff_dim,
                dropout=transformer_dropout
            )

        self.action_token = nn.Parameter(torch.randn(1, self.action_chunk_size, embed_dim))

        if self.refiner_future_source == "learnable":
            self.learnable_future_token = nn.Parameter(torch.randn(1, 1, embed_dim))     
        else:
            self.learnable_future_token = None
        
        self.actor = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=embed_dim, 
                nhead=self.transformer_heads, 
                dim_feedforward=self.transformer_ff_dim, 
                dropout=self.transformer_dropout, 
                batch_first = True),
            num_layers = self.transformer_layers
                )
        
        self.refiner = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=embed_dim, 
                nhead=self.transformer_heads, 
                dim_feedforward=self.transformer_ff_dim, 
                dropout=self.transformer_dropout, 
                batch_first = True),
            num_layers = self.transformer_layers
                )

        self.actor_head = MLP(input_dim=embed_dim, hidden_dims=self.mlp_hidden_dims, output_dim=action_dim, dropout=self.mlp_dropout)
        self.refiner_head = MLP(input_dim=embed_dim, hidden_dims=self.mlp_hidden_dims, output_dim=action_dim, dropout=self.mlp_dropout)

        #self.apply(self._init_weights)

    def preprocess_frames(self, vision_input):

        # SINGLE VIEW: agentview or eye_in_hand
        # Expected: [B, T, H, W, C]
        if vision_input.ndim == 5:
            z_frames = self.vision_backbone.preprocess_frames(vision_input)
            z_obs = self.vision_backbone(z_frames)
            return z_obs

        # MULTIVIEW: agentview + eye_in_hand
        # Expected: [B, 2, T, H, W, C]
        elif vision_input.ndim == 6 and vision_input.shape[1] == 2:

            agentview_frames = vision_input[:, 0]
            wrist_frames = vision_input[:, 1]

            z_wrist = self.vision_backbone(
                self.vision_backbone.preprocess_frames(wrist_frames)
            )

            z_agent = self.vision_backbone(
                self.vision_backbone.preprocess_frames(agentview_frames)
            )

            if z_agent.shape[1] != 256 or z_wrist.shape[1] != 256:
                raise ValueError(
                    f"Unexpected token counts: "
                    f"agent={z_agent.shape}, wrist={z_wrist.shape}"
                )

            # Agentview last because Predictor uses the last 256 tokens
            z_obs = torch.cat([z_wrist, z_agent], dim=1)

            return z_obs

        else:
            raise ValueError(
                f"Invalid vision_input shape: {tuple(vision_input.shape)}"
            )
        
    def preprocess_text(self, language_input):
        z_tokens = self.language_backbone.tokenization(language_input)
        eot_pos = (z_tokens['input_ids'] == self.language_backbone.tokenizer.eos_token_id).int().argmax(dim=-1)
        z_text = self.language_backbone(z_tokens)
        return z_text, eot_pos
    
    def _init_weights(self, layer):

        # Initialize the MLP head weights through HE initialization, while for the projectors we use a normal distribution, all the biases to zero
        # the trunc normal is used also for linear layers inside the transformers actor and refiner
        if isinstance(layer, nn.Linear):
            if any(name in str(layer) for name in ['actor_head', 'refiner_head']):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            else:
                nn.init.trunc_normal_(layer.weight, std=0.02)
            
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)

        # LayerNorm layers weights will have bias 0 and weights 1
        elif isinstance(layer, nn.LayerNorm):
            nn.init.constant_(layer.bias, 0)
            nn.init.constant_(layer.weight, 1.0)
        
        # For the action token we have normally distributed weights with std 0.02
        elif isinstance(layer, nn.Parameter):
            nn.init.normal_(layer, std=0.02)

    def forward(self, language_input, vision_input, joint_input):
        
        # FEATURE EXTRACTION
        with torch.no_grad():
            z_obs = self.preprocess_frames(vision_input)
            z_text, eot_pos = self.preprocess_text(language_input)
        
        B, N, D = z_obs.shape   # B = Batch, N = num of tokens, D = dim of each token

        # END OF TOKEN EMBEDDING
        eot_embedding = z_text[torch.arange(B), eot_pos]

        # PROJECTION
        z_obs_proj = self.vision_proj(z_obs)

        # CAMERA EMBEDDINGS
        if self.camera_view == "both":
            z_wrist_proj = z_obs_proj[:, :256, :] + self.camera_embeddings[0]
            z_agent_proj = z_obs_proj[:, 256:, :] + self.camera_embeddings[1]
            z_obs_proj = torch.cat([z_wrist_proj, z_agent_proj], dim=1)

        z_text_proj = self.language_proj(eot_embedding).unsqueeze(1)
        z_joint_proj = self.joint_proj(joint_input).unsqueeze(1)

        # batching the action token
        action_token = self.action_token.expand(B, -1, -1)

        if self.aggregation_mode_actor == "LEARNABLE":
            z_obs_context = self.visual_pooling_actor(
                visual_tokens=z_obs_proj,
                text_tokens=z_text_proj
            )
        elif self.aggregation_mode_actor == "CMA":
            # ATTENTION TEXT*PATCHES
            attn_logits = torch.bmm(z_obs_proj, z_text_proj.transpose(1, 2)) 
            attn_weights = torch.softmax(attn_logits, dim=1)
            z_obs_context = torch.sum(z_obs_proj * attn_weights, dim=1, keepdim=True) 
        elif self.aggregation_mode_actor == "GAP":
            # GLOBAL AVERAGE POOLING
            z_obs_context = torch.mean(z_obs_proj, dim=1, keepdim=True)
        elif self.aggregation_mode_actor == "MAX":
            # GLOBAL MAX POOLING
            z_obs_context = torch.max(z_obs_proj, dim=1, keepdim=True)[0]

        # ACTOR 
        actor_context = torch.cat([z_obs_context, z_text_proj, z_joint_proj], dim=1)
        latent_actor_action = self.actor(action_token, actor_context)
        actor_action = self.actor_head(latent_actor_action.view(B*self.action_chunk_size, -1))
        actor_action = actor_action.view(B, self.action_chunk_size, self.action_dim)

        # PREDICTOR
        actor_action_for_predictor = actor_action[:, 0:1, :]
        z_pred, _, _ = self.predictor(z_obs[:,-256:,:], actor_action_for_predictor)
        z_pred_proj = self.vision_proj(z_pred)

        if self.refiner_future_source == "learnable":
            z_pred_context = self.learnable_future_token.expand(B,-1,-1)
        else:
            if self.aggregation_mode_refiner == "LEARNABLE":
                z_pred_context = self.visual_pooling_refiner(
                    visual_tokens=z_pred_proj,
                    text_tokens=z_text_proj
                )
            elif self.aggregation_mode_refiner == "CMA":
                # CROSS-MODAL ATTENTION 
                attn_logits_pred = torch.bmm(z_pred_proj, z_text_proj.transpose(1, 2)) 
                attn_weights_pred = torch.softmax(attn_logits_pred, dim=1)
                z_pred_context = torch.sum(z_pred_proj * attn_weights_pred, dim=1, keepdim=True) 
            elif self.aggregation_mode_refiner == "GAP":
                # GLOBAL AVERAGE POOLING
                z_pred_context = torch.mean(z_pred_proj, dim=1, keepdim=True)
            elif self.aggregation_mode_refiner == "MAX":
                # GLOBAL MAX POOLING
                z_pred_context = torch.max(z_pred_proj, dim=1, keepdim=True)[0]
        
        # REFINER
        refiner_context = torch.cat([actor_context, z_pred_context], dim=1)
        latent_refiner_action = self.refiner(action_token, refiner_context)
        refiner_action = self.refiner_head(latent_refiner_action.view(B*self.action_chunk_size, -1))
        refiner_action = refiner_action.view(B, self.action_chunk_size, self.action_dim)

        return actor_action, refiner_action, z_pred
    
    def print_model_info(self):
        print("MODEL INFO:\n")
        print(f"VISION BACKBONE: {self.vision_backbone.__class__.__name__}\n{self.vision_backbone}")
        print(f"LANGUAGE BACKBONE {self.language_backbone.__class__.__name__}\n{self.language_backbone}")
        print(f"LEARNABLE ACTION TOKEN:\n{self.action_token.shape}")
        if self.learnable_future_token is not None:
            print(f"LEARNABLE FUTURE TOKEN:\n{self.learnable_future_token.shape}")
        if self.visual_pooling_actor is not None:
            print(f"LEARNABLE ACTOR POOLING TRASFORMER:\n{self.visual_pooling_actor.__class__.__name__}\n{self.visual_pooling_actor}")
        if self.visual_pooling_refiner is not None:
            print(f"LEARNABLE REFINER POOLING TRASFORMER:\n{self.visual_pooling_refiner.__class__.__name__}\n{self.visual_pooling_refiner}")
        if self.camera_view == "both":
            print(f"LEARNABLE CAMERA EMBEDDINGS:\n{self.camera_embeddings.shape}")
        print(f"PREDICTOR LAYERS:\n{self.predictor.__class__.__name__}\n{self.predictor}")
        print(f"LANGUAGE PROJECTOR LAYERS:\n{self.language_proj}")
        print(f"VISION PROJECTOR LAYERS:\n{self.vision_proj}")
        print(f"JOINT PROJECTOR LAYERS:\n{self.joint_proj}")
        print(f"ACTOR LAYERS:\n{self.actor}")
        print(f"REFINER LAYERS:\n{self.refiner}")
        print(f"ACTOR HEAD LAYERS:\n{self.actor_head}")
        print(f"REFINER HEAD LAYERS:\n{self.refiner_head}")

        # Dictionary containing all model components
        components = {
            "Vision Backbone (V-JEPA2)": self.vision_backbone,
            "Language Backbone (CLIP)": self.language_backbone,
            "Predictor (V-JEPA2-AC)": self.predictor,
            "Actor Visual Pooling": self.visual_pooling_actor,
            "Refiner Visual Pooling": self.visual_pooling_refiner,
            "Camera Embeddings": self.camera_embeddings,
            "Actor": self.actor,
            "Refiner": self.refiner,
            "Actor Head": self.actor_head,
            "Refiner Head": self.refiner_head,
            "Vision Projector": self.vision_proj,
            "Language Projector": self.language_proj,
            "Joint Projector": self.joint_proj,
            "Action Token": self.action_token,
            "Learnable Future Token": self.learnable_future_token,
        }

        print("\n========== PARAMETERS BY COMPONENT ==========")

        for name, component in components.items():

            # Skip components that are not enabled
            if component is None:
                continue

            # nn.Parameter represents a single parameter tensor,
            # while nn.Module contains multiple parameters.
            if isinstance(component, nn.Parameter):
                params = [component]
            else:
                params = list(component.parameters())

            total = sum(p.numel() for p in params)

            trainable = sum(
                p.numel() for p in params if p.requires_grad
            )

            frozen = total - trainable

            print(
                f"{name:<30} "
                f"Total: {total / 1e6:>8.2f}M | "
                f"Trainable: {trainable / 1e6:>8.2f}M | "
                f"Frozen: {frozen / 1e6:>8.2f}M"
            )

        # Total parameters of the entire model
        total_params = sum(p.numel() for p in self.parameters())

        trainable_params = sum(
            p.numel() for p in self.parameters()
            if p.requires_grad
        )

        print("\n========== TOTAL MODEL PARAMETERS ==========")
        print(f"Total:     {total_params:,} ({total_params / 1e6:.2f}M)")
        print(f"Trainable: {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
        print(f"Frozen:    {total_params - trainable_params:,} "
              f"({(total_params - trainable_params) / 1e6:.2f}M)")