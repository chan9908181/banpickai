import torch
import torch.nn as nn
from src.models.draft_transformer import DraftTransformer

model = DraftTransformer(num_champions=171)



def train_step(model, x, y, lengths, optimizer=None, criterion=nn.CrossEntropyLoss()):
    if optimizer is None:
        raise ValueError("Optimizer must be provided")
    
    model.train()
    optimizer.zero_grad()

    # --- FIX: Convert Input (x) from One-Hot to Indices ---
    # The dataloader gives (Batch, Seq, 171). The Embedding layer needs (Batch, Seq).
    if x.dim() == 3:
        x_indices = torch.argmax(x, dim=2).long()
        was_one_hot = True
    else:
        x_indices = x.long()
        was_one_hot = False

    # ------------------------------------------------------
    # ================= SANITY CHECK START =================
    # Print only for the very first batch of the run to avoid console spam
    # (We check if gradients are empty, which usually implies the first step)
    if optimizer.state == {}: 
        print("\n🔍 --- SANITY CHECK (First Batch) ---")
        print(f"1. Original Input Shape: {x.shape}")
        print(f"2. Detected Format: {'One-Hot' if was_one_hot else 'Indices'}")
        print(f"3. Converted Input Shape: {x_indices.shape}")
        print(f"4. Converted Input Type: {x_indices.dtype} (Should be torch.int64/long)")
        print(f"5. Sample Sequence (First 10 tokens of Batch 0):")
        print(f"   {x_indices[0, :10].tolist()}")
        print(f"6. Max Index Value: {x_indices.max().item()} (Should be < num_champions)")
        print("----------------------------------------\n")
    # ================= SANITY CHECK END ===================

    # Pass INDICES to the model
    predictions = model(x_indices, lengths)

    # Compute loss
    if y.dim() == 2:
        y_indices = torch.argmax(y, dim=1)
        loss = criterion(predictions, y_indices)
    else:
        loss = criterion(predictions, y)
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss, predictions.detach()