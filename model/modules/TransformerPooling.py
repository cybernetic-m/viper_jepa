import torch
import torch.nn as nn

class TrasformerPooling(nn.Module):
    def __init__ (self, embed_dim=768, pooling_num_queries = 16, pooling_num_heads=12, pooling_num_layers=2, pooling_ff_dim=1536, dropout=0.1):
        
        super().__init__()

        self.embed_dim = embed_dim
        self.num_queries = pooling_num_queries
        self.num_heads = pooling_num_heads
        self.num_layers = pooling_num_layers
        self.ff_dim = pooling_ff_dim
        self.dropout = dropout

        self.learnable_vision_tokens = nn.Parameter(torch.randn(1, self.num_queries, self.embed_dim))

        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
            d_model=self.embed_dim, 
            nhead=self.num_heads, 
            dim_feedforward=self.ff_dim, 
            dropout=self.dropout, 
            batch_first=True
            ),
            num_layers=self.num_layers
        )

    def forward(self, visual_tokens, text_tokens):
        
        B = visual_tokens.shape[0] # batch_size

        queries = self.learnable_vision_tokens.expand(B, -1, -1)
        queries = queries + text_tokens

        pooled_visual_tokens = self.decoder(queries, visual_tokens)

        return pooled_visual_tokens
