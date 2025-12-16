
import torch

class DraftDataset(torch.utils.data.Dataset):
    """
    Dataset for progressive draft sequences.
    sequences: list of arrays with shape (t, num_champions)
    targets:   list of arrays with shape (num_champions,)
    """

    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets

    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = torch.tensor(self.sequences[idx], dtype=torch.float32)
        tgt = torch.tensor(self.targets[idx], dtype=torch.float32)
        return seq, tgt
    

def pad_and_collate(batch):
    """
    Pads variable-length sequences so they can form a batch.
    batch = list of (sequence_tensor, target_tensor)
    """

    sequences = [item[0] for item in batch]
    targets   = torch.stack([item[1] for item in batch])

    # pad to longest seq in batch
    padded = torch.nn.utils.rnn.pad_sequence(
        sequences, 
        batch_first=True,  # output shape: (batch, max_len, 171)
        padding_value=0.0
    )

    # compute lengths (for transformer mask or RNN)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    return padded, targets, lengths
    

def get_draft_dataloader(sequences, targets, batch_size=32, shuffle=True):
    dataset = DraftDataset(sequences, targets)  # Pass both parameters
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                    shuffle=shuffle, collate_fn=pad_and_collate)