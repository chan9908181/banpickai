from torch.utils.data import DataLoader
from .draft_dataset import DraftDataset, pad_and_collate

def get_draft_dataloader(sequences, targets, batch_size=32, shuffle=True):
    dataset = DraftDataset(sequences, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_and_collate)
