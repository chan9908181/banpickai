"""
Draft Rules Encoder and Masking Logic
Ensures the model never predicts invalid champions by explicitly encoding
draft rules and masking invalid outputs.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Set, Tuple, List


class DraftState:
    """Tracks the current state of the draft."""
    def __init__(self, num_champions: int = 171):
        self.num_champions = num_champions
        self.banned_champions: Set[int] = set()
        self.picked_champions: Set[int] = set()
        self.blue_picks: List[int] = []
        self.red_picks: List[int] = []
        self.blue_bans: List[int] = []
        self.red_bans: List[int] = []
        
    def add_action(self, champion_id: int, action_type: str, team: str):
        """Add a champion action to the draft state."""
        if action_type == "BAN":
            self.banned_champions.add(champion_id)
            if team == "BLUE":
                self.blue_bans.append(champion_id)
            else:
                self.red_bans.append(champion_id)
        elif action_type == "PICK":
            self.picked_champions.add(champion_id)
            if team == "BLUE":
                self.blue_picks.append(champion_id)
            else:
                self.red_picks.append(champion_id)
    
    def get_invalid_champions(self) -> Set[int]:
        """Return set of champions that cannot be selected."""
        return self.banned_champions | self.picked_champions
    
    def reset(self):
        """Reset the draft state."""
        self.banned_champions.clear()
        self.picked_champions.clear()
        self.blue_picks.clear()
        self.red_picks.clear()
        self.blue_bans.clear()
        self.red_bans.clear()


class DraftOrderEncoder:
    """
    Encodes the standard LCK/LPL draft order:
    Ban1(B) -> Ban1(R) -> Ban2(B) -> Ban2(R) -> Ban3(B) -> Ban3(R) ->
    Pick1(B) -> Pick1(R) -> Pick2(R) -> Pick2(B) -> Pick3(B) -> Pick3(R) ->
    Ban4(R) -> Ban4(B) -> Ban5(R) -> Ban5(B) ->
    Pick4(R) -> Pick4(B) -> Pick5(B) -> Pick5(R)
    """
    DRAFT_ORDER = [
        ("BAN", "BLUE"),   # 0
        ("BAN", "RED"),    # 1
        ("BAN", "BLUE"),   # 2
        ("BAN", "RED"),    # 3
        ("BAN", "BLUE"),   # 4
        ("BAN", "RED"),    # 5
        ("PICK", "BLUE"),  # 6
        ("PICK", "RED"),   # 7
        ("PICK", "RED"),   # 8
        ("PICK", "BLUE"),  # 9
        ("PICK", "BLUE"),  # 10
        ("PICK", "RED"),   # 11
        ("BAN", "RED"),    # 12
        ("BAN", "BLUE"),   # 13
        ("BAN", "RED"),    # 14
        ("BAN", "BLUE"),   # 15
        ("PICK", "RED"),   # 16
        ("PICK", "BLUE"),  # 17
        ("PICK", "BLUE"),  # 18
        ("PICK", "RED"),   # 19
    ]
    
    @classmethod
    def get_action_info(cls, phase_idx: int) -> Tuple[str, str]:
        """Get action type and team for a given phase index (0-19)."""
        if phase_idx < 0 or phase_idx >= 20:
            raise ValueError(f"Phase index must be 0-19, got {phase_idx}")
        return cls.DRAFT_ORDER[phase_idx]
    
    @classmethod
    def get_phase_encoding(cls, phase_idx: int) -> Dict[str, int]:
        """Get categorical encodings for a phase."""
        action_type, team = cls.get_action_info(phase_idx)
        return {
            "action_type": 0 if action_type == "BAN" else 1,  # BAN=0, PICK=1
            "team": 0 if team == "BLUE" else 1,  # BLUE=0, RED=1
            "phase_idx": phase_idx,
            "turn_parity": phase_idx % 2  # Alternating turns
        }


class OutputMasker:
    """Applies rule-based masking to model outputs."""
    
    @staticmethod
    def create_mask(draft_state: DraftState, num_champions: int, device: torch.device) -> torch.Tensor:
        """
        Create a boolean mask for invalid champions.
        Returns: tensor of shape (num_champions,) where True = invalid
        """
        mask = torch.zeros(num_champions, dtype=torch.bool, device=device)
        invalid_ids = draft_state.get_invalid_champions()
        
        if len(invalid_ids) > 0:
            invalid_indices = torch.tensor(list(invalid_ids), dtype=torch.long, device=device)
            mask[invalid_indices] = True
        
        return mask
    
    @staticmethod
    def apply_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Apply mask to logits by setting invalid positions to -inf.
        Args:
            logits: (batch, num_champions) or (num_champions,)
            mask: (batch, num_champions) or (num_champions,) boolean mask
        Returns:
            masked_logits: same shape as logits
        """
        masked_logits = logits.clone()
        masked_logits[mask] = float('-inf')
        return masked_logits


class DraftRuleEncoder(nn.Module):
    """
    Encodes draft rules as additional input features.
    """
    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        self.action_type_emb = nn.Embedding(2, embedding_dim)  # BAN, PICK
        self.team_emb = nn.Embedding(2, embedding_dim)  # BLUE, RED
        self.phase_emb = nn.Embedding(20, embedding_dim)  # 20 draft phases
        self.turn_parity_emb = nn.Embedding(2, embedding_dim)  # Even, Odd
        
    def forward(self, phase_indices: torch.Tensor) -> torch.Tensor:
        """
        Encode rule features for each position in sequence.
        Args:
            phase_indices: (batch, seq_len) tensor of phase indices
        Returns:
            rule_features: (batch, seq_len, 4*embedding_dim)
        """
        batch_size, seq_len = phase_indices.shape
        device = phase_indices.device
        
        # Get rule encodings for each phase
        action_types = []
        teams = []
        turn_parities = []
        
        for phase_idx in range(seq_len):
            encoding = DraftOrderEncoder.get_phase_encoding(phase_idx)
            action_types.append(encoding["action_type"])
            teams.append(encoding["team"])
            turn_parities.append(encoding["turn_parity"])
        
        action_types = torch.tensor(action_types, device=device).unsqueeze(0).expand(batch_size, -1)
        teams = torch.tensor(teams, device=device).unsqueeze(0).expand(batch_size, -1)
        turn_parities = torch.tensor(turn_parities, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Embed each feature
        action_emb = self.action_type_emb(action_types)  # (batch, seq_len, emb_dim)
        team_emb = self.team_emb(teams)
        phase_emb = self.phase_emb(phase_indices)
        parity_emb = self.turn_parity_emb(turn_parities)
        
        # Concatenate all rule features
        rule_features = torch.cat([action_emb, team_emb, phase_emb, parity_emb], dim=-1)
        return rule_features


def build_draft_state_from_sequence(sequence: np.ndarray) -> DraftState:
    """
    Build a DraftState from a sequence of champion selections.
    Args:
        sequence: (seq_len, num_champions) one-hot or (seq_len,) indices
    Returns:
        DraftState tracking all bans/picks so far
    """
    if sequence.ndim == 2:
        # One-hot encoded
        champion_ids = np.argmax(sequence, axis=1)
    else:
        # Already indices
        champion_ids = sequence
    
    num_champions = 171  # Assuming 171 champions
    draft_state = DraftState(num_champions)
    
    for phase_idx, champ_id in enumerate(champion_ids):
        if phase_idx >= 20:  # Max 20 phases
            break
        action_type, team = DraftOrderEncoder.get_action_info(phase_idx)
        draft_state.add_action(int(champ_id), action_type, team)
    
    return draft_state
