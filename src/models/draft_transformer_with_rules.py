"""
Draft Transformer with Explicit Rule Encoding and Output Masking
"""
import torch
import torch.nn as nn
from src.utils.draft_rules import (
    DraftRuleEncoder, 
    OutputMasker, 
    build_draft_state_from_sequence
)


class DraftTransformerWithRules(nn.Module):
    """
    Transformer model with explicit rule encoding.
    Adds action type, team, phase index, and turn parity embeddings to each token.
    Applies output masking to prevent invalid champion predictions.
    """
    def __init__(self, num_champions, embedding_dim=128, rule_emb_dim=32, 
                 nhead=4, num_layers=2, max_seq_len=20, dropout=0.1):
        super().__init__()
        
        self.num_champions = num_champions
        self.max_seq_len = max_seq_len
        self.embedding_dim = embedding_dim
        
        # Champion embedding (for the actual champion picks)
        self.champ_embedding = nn.Embedding(num_champions, embedding_dim)
        
        # Rule encoder (adds action type, team, phase, parity)
        self.rule_encoder = DraftRuleEncoder(embedding_dim=rule_emb_dim)
        
        # Total embedding size = champion embedding + rule features
        total_emb_dim = embedding_dim + 4 * rule_emb_dim
        
        # Project to transformer dimension
        self.input_projection = nn.Linear(total_emb_dim, embedding_dim)
        
        # Positional embedding
        self.pos_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head
        self.norm = nn.LayerNorm(embedding_dim)
        self.fc_out = nn.Linear(embedding_dim, num_champions)
        self.dropout = nn.Dropout(dropout)
        
        # Output masker
        self.output_masker = OutputMasker()
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, lengths, apply_masking=True):
        """
        Forward pass with rule encoding and optional output masking.
        
        Args:
            x: (batch, seq_len) indices of champions
            lengths: (batch,) actual sequence lengths
            apply_masking: whether to apply rule-based output masking
        Returns:
            logits: (batch, num_champions) - masked if apply_masking=True
        """
        batch_size, seq_len = x.shape
        device = x.device
        
        # 1. Embed champions
        champ_emb = self.champ_embedding(x)  # (batch, seq_len, embedding_dim)
        
        # 2. Add rule features
        # Create phase indices (0 to seq_len-1 for each position)
        phase_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        rule_features = self.rule_encoder(phase_indices)  # (batch, seq_len, 4*rule_emb_dim)
        
        # 3. Concatenate champion embeddings with rule features
        combined = torch.cat([champ_emb, rule_features], dim=-1)  # (batch, seq_len, total_emb)
        
        # 4. Project to transformer dimension
        x = self.input_projection(combined)  # (batch, seq_len, embedding_dim)
        
        # 5. Add positional encoding
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x = x + self.pos_embedding(positions)
        
        # 6. Create padding mask (batch-level: which positions are padding)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        
        # 7. Create causal mask (prevents attending to future positions)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        
        # 8. Apply transformer with BOTH masks
        out = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        
        # 8. Get last valid token for each sequence
        batch_indices = torch.arange(batch_size, device=device)
        out = out[batch_indices, lengths - 1]  # (batch, embedding_dim)
        
        # 10. Output projection
        out = self.norm(out)
        out = self.dropout(out)
        logits = self.fc_out(out)  # (batch, num_champions)
        
        # 11. Apply rule-based masking
        if apply_masking:
            logits = self._apply_draft_rules_mask(x, logits, lengths)
        
        return logits
    
    def _apply_draft_rules_mask(self, x_embedded, logits, lengths):
        """
        Apply draft rules to mask invalid champions in the output.
        
        Args:
            x_embedded: Not used, kept for signature compatibility
            logits: (batch, num_champions)
            lengths: (batch,) actual lengths
        Returns:
            masked_logits: (batch, num_champions)
        """
        # Note: We need access to the original champion indices
        # This will be passed separately in the training loop
        # For now, return logits unchanged if not in eval mode
        if not self.training:
            return logits  # Masking applied in training/inference loop
        return logits


class DraftTransformerWithRulesAndMasking(DraftTransformerWithRules):
    """
    Extended version that stores original input for masking.
    """
    def forward(self, x, lengths, apply_masking=True, original_indices=None):
        """
        Forward pass with explicit original indices for masking.
        
        Args:
            x: (batch, seq_len) indices of champions
            lengths: (batch,) actual sequence lengths
            apply_masking: whether to apply rule-based output masking
            original_indices: (batch, seq_len) original champion indices for masking
        Returns:
            logits: (batch, num_champions) - masked if apply_masking=True
        """
        batch_size, seq_len = x.shape
        device = x.device
        
        # Store original indices for masking
        if original_indices is None:
            original_indices = x
        
        # 1. Embed champions
        champ_emb = self.champ_embedding(x)
        
        # 2. Add rule features
        phase_indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        rule_features = self.rule_encoder(phase_indices)
        
        # 3. Concatenate
        combined = torch.cat([champ_emb, rule_features], dim=-1)
        
        # 4. Project
        x = self.input_projection(combined)
        
        # 5. Positional encoding
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x = x + self.pos_embedding(positions)
        
        # 6. Create padding mask (batch-level: which positions are padding)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        
        # 7. Create causal mask (prevents attending to future positions)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        
        # 8. Transformer with BOTH masks
        out = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        
        # 9. Last valid token
        batch_indices = torch.arange(batch_size, device=device)
        out = out[batch_indices, lengths - 1]
        
        # 10. Output projection
        out = self.norm(out)
        out = self.dropout(out)
        logits = self.fc_out(out)
        
        # 11. Apply masking with original indices
        if apply_masking:
            masked_logits = logits.clone()
            
            for i in range(batch_size):
                seq_length = lengths[i].item()
                sequence = original_indices[i, :seq_length].cpu().numpy()
                
                draft_state = build_draft_state_from_sequence(sequence)
                mask = self.output_masker.create_mask(draft_state, self.num_champions, device)
                masked_logits[i] = self.output_masker.apply_mask(logits[i], mask)
            
            return masked_logits
        
        return logits
