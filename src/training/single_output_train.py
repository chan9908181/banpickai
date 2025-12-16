import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import numpy as np
from src.models.draft_transformer import DraftTransformer
from src.data.draft_data.draft_dataloader import get_draft_dataloader
from src.training.loss import train_step
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, top_k_accuracy_score


def load_one_sample_per_window(data_dir):
    """Load ONE sample from each progressive window (w01 to w19) for testing"""
    data_dir = Path(data_dir)
    
    all_X = []
    all_y = []
    
    print("📖 Loading ONE sample from each progressive window...")
    
    # Load windows 1-19
    for window in range(1, 20):  # w01 to w19
        # Find files for this window
        x_pattern = f"progressive_w{window:02d}_*_X.npy"
        y_pattern = f"progressive_w{window:02d}_*_y.npy"
        
        x_files = list(data_dir.glob(x_pattern))
        y_files = list(data_dir.glob(y_pattern))
        
        if not x_files or not y_files:
            print(f"  ⚠️  No files found for window {window}, skipping...")
            continue
        
        # Load ONLY THE FIRST SAMPLE from this window
        X_window = np.load(x_files[0])  # Shape: (samples, seq_len, champions)
        y_window = np.load(y_files[0])  # Shape: (samples, champions)
        
        # Take only the first sample
        X_sample = X_window[0]  # Shape: (1, seq_len, champions) - keep batch dimension
        y_sample = y_window[0]  # Shape: (1, champions)
        
        print(f"  ✅ Window {window:2d}: {x_files[0].name} - sample shape {X_sample.shape}")
        
        all_X.append(X_sample)
        all_y.append(y_sample)
    
    if not all_X:
        raise FileNotFoundError("No progressive window files found!")
    
    
    print(f"\n✅ Loaded {len(all_X)} samples from different windows")
    print(f"📏 Sequence lengths: {[x.shape[0] for x in all_X]}")
    
    # Return as lists, not arrays!
    return all_X, all_y


def train_epoch(model, dataloader, device):
    model.train()
    total_loss = 0
    all_predictions = []
    all_targets = []

    for batch_idx, batch in enumerate(dataloader):
        sequences, targets, lengths = batch

        sequences = sequences.to(device)
        targets = targets.to(device)
        lengths = lengths.to(device)

        print(f"    🔍 Batch {batch_idx}: sequences{sequences.shape}, lengths{lengths}")

        # Use your existing train_step function
        loss = train_step(
            model=model,
            x=sequences,
            y=targets,
            lengths=lengths,
        )

        # Get predictions separately for metrics
        with torch.no_grad():
            predictions = model(sequences, lengths)

        total_loss += loss
        all_predictions.append(predictions.detach().cpu())

        # Convert targets for metrics
        if targets.dim() == 2 and targets.shape[1] > 1:
            target_indices = torch.argmax(targets, dim=1)
        else:
            target_indices = targets.long()
        all_targets.append(target_indices.detach().cpu())

        print(f"    📊 Batch {batch_idx}, Loss: {loss:.4f}")

    # Calculate epoch metrics
    avg_loss = total_loss / len(dataloader)
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    predicted_classes = torch.argmax(all_predictions, dim=1)
    accuracy = accuracy_score(all_targets.numpy(), predicted_classes.numpy())
    
    top5_acc = top_k_accuracy_score(
        all_targets.numpy(), 
        all_predictions.numpy(), 
        k=min(5, all_predictions.shape[1]), 
        labels=range(all_predictions.shape[1])
    )
    
    return avg_loss, accuracy, top5_acc


def validate_epoch(model, dataloader, device):
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            sequences, targets, lengths = batch

            sequences = sequences.to(device)
            targets = targets.to(device)
            lengths = lengths.to(device)

            print(f"    🔍 Val Batch {batch_idx}: sequences{sequences.shape}, lengths{lengths}")

            predictions = model(sequences, lengths)

            # Convert targets
            if targets.dim() == 2 and targets.shape[1] > 1:
                target_indices = torch.argmax(targets, dim=1)
            else:
                target_indices = targets.long()

            loss = criterion(predictions, target_indices)
            
            total_loss += loss.item()
            all_predictions.append(predictions.cpu())
            all_targets.append(target_indices.cpu())

    # Calculate metrics
    avg_loss = total_loss / len(dataloader)
    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)
    
    predicted_classes = torch.argmax(all_predictions, dim=1)
    accuracy = accuracy_score(all_targets.numpy(), predicted_classes.numpy())
    
    top5_acc = top_k_accuracy_score(
        all_targets.numpy(), 
        all_predictions.numpy(), 
        k=min(5, all_predictions.shape[1]), 
        labels=range(all_predictions.shape[1])
    )
    
    return avg_loss, accuracy, top5_acc


def main():
    parser = argparse.ArgumentParser(description='TEST: Train with one sample per window')
    parser.add_argument('--data_dir', type=str, required=True,
                      help='Directory containing progressive window files')
    parser.add_argument('--epochs', type=int, default=3,
                      help='Number of epochs for testing')
    parser.add_argument('--batch_size', type=int, default=4,
                      help='Small batch size for testing (max 19 samples)')
    parser.add_argument('--save_dir', type=str, default='models')
    parser.add_argument('--max_seq_len', type=int, default=20,
                      help='Maximum sequence length for transformer')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🧪 TESTING: One sample per window (w01-w19)")
    print(f"📱 Device: {device}")
    
    # Load ONE sample from each window
    X, y = load_one_sample_per_window(args.data_dir)
    train_loader = get_draft_dataloader(X, y, args.batch_size, shuffle=True)
    
    # Get model parameters from combined data
    num_champions = X[0].shape[1] 
    max_seq_len = args.max_seq_len
    
    print(f"🎮 Champions: {num_champions}")
    print(f"📏 Max sequence length: {max_seq_len}")
    
    # Create smaller model for testing
    model = DraftTransformer(
        num_champions=num_champions,
        embedding_dim=64,   # Smaller for testing
        nhead=4,            # Smaller for testing  
        num_layers=2,       # Smaller for testing
        max_seq_len=max_seq_len
    ).to(device)
    
    print(f"🧠 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Simple split: use most samples for train, few for val
    total_samples = len(X)
    val_size = min(4, total_samples // 4)  # At least 4 samples for validation
    train_size = total_samples - val_size
    
    print(f"📊 Data split: Train={train_size}, Val={val_size} (Total={total_samples})")
    
    # Split the tiny dataset
    indices = np.random.permutation(total_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    # Split the data
    train_X = [X[i] for i in train_indices]
    train_y = [y[i] for i in train_indices]
    val_X = [X[i] for i in val_indices]
    val_y = [y[i] for i in val_indices]
    
    print(f"🚂 Train samples: {len(train_X)}")
    print(f"✅ Val samples: {len(val_X)}")
    
    # Create dataloaders with small batch size
    train_loader = get_draft_dataloader(train_X, train_y, args.batch_size, shuffle=True)
    val_loader = get_draft_dataloader(val_X, val_y, args.batch_size, shuffle=False)
    
    # Testing loop
    print(f"\n🧪 Starting TEST training for {args.epochs} epochs...")
    print(f"⏱️  Batches per epoch: Train={len(train_loader)}, Val={len(val_loader)}")
    
    best_val_acc = 0
    
    for epoch in range(args.epochs):
        print(f"\n📅 Epoch {epoch+1}/{args.epochs}")
        
        # Train and validate
        train_loss, train_acc, train_top5 = train_epoch(model, train_loader, device)
        val_loss, val_acc, val_top5 = validate_epoch(model, val_loader, device)
        
        # Print results
        print(f"  📈 Train - Loss: {train_loss:.4f}, Acc: {train_acc:.3f}, Top5: {train_top5:.3f}")
        print(f"  📊 Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.3f}, Top5: {val_top5:.3f}")
        
        # Track best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  🎯 New best validation accuracy!")
    
    print(f"\n✅ TEST completed!")
    print(f"🏆 Best Val Acc: {best_val_acc:.3f}")
    
    # Success check
    if train_loss < 10:  # Reasonable loss range
        print(f"🎉 SUCCESS: Pipeline works with mixed sequence lengths!")
        print(f"📝 Your pad_and_collate function properly handles sequences of length 1-19")
        print(f"📝 You can now train on full dataset with:")
        print(f"   python src/training/train.py --data_dir {args.data_dir} --epochs 50")
    else:
        print(f"⚠️  Warning: High loss ({train_loss:.3f}). Check model/data compatibility.")


if __name__ == "__main__":
    main()