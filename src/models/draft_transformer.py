import torch
import torch.nn as nn
import math

class DraftTransformer(nn.Module):
    def __init__(self, num_champions, embedding_dim=128, nhead=4, num_layers=2, max_seq_len=20, dropout=0.1):
        super().__init__()
        
        # 1. Champion Embedding (Input is indices, not One-Hot)
        # padding_idx=0 assumes 0 is used for padding. If 0 is a champion, remove this.
        self.champ_embedding = nn.Embedding(num_champions, embedding_dim)
        
        # 2. Positional Embedding (Learnable)
        # Tells the model which turn of the draft it is (0 to 19)
        self.pos_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, 
            nhead=nhead, 
            dim_feedforward=embedding_dim * 4,
            dropout=dropout, 
            batch_first=True,
            norm_first=True # Usually stabilizes training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output Head
        self.norm = nn.LayerNorm(embedding_dim)
        self.fc_out = nn.Linear(embedding_dim, num_champions)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        # Good initialization helps Transformers converge
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, lengths):
        """
        x: (Batch, Seq_Len) -> Indices (Integers), NOT One-Hot
        lengths: (Batch)
        """
        batch_size, seq_len = x.shape[0], x.shape[1]
        device = x.device

        # x should already be indices from train_step
        x = x.long()  # Just ensure it's long, don't convert from one-hot
        
        # Generate position indices
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Combine Embeddings
        x_emb = self.champ_embedding(x) + self.pos_embedding(positions)
        x_emb = self.dropout(x_emb)

        # Create Padding Mask
        key_padding_mask = torch.arange(seq_len, device=device).unsqueeze(0) >= lengths.unsqueeze(1)

        # Pass through Transformer
        out = self.transformer(x_emb, src_key_padding_mask=key_padding_mask)
        
        # Extract last valid token
        last_token_indices = (lengths - 1).clamp(min=0)
        pooled_out = out[torch.arange(batch_size, device=device), last_token_indices]
        
        pooled_out = self.norm(pooled_out)
        logits = self.fc_out(pooled_out)
        
        return logits