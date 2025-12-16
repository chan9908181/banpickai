"""
Training script with explicit rule encoding and output masking
"""
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
from src.models.draft_transformer_with_rules import DraftTransformerWithRulesAndMasking
from src.data.draft_data.draft_dataloader import get_draft_dataloader
from src.utils.draft_rules import OutputMasker, build_draft_state_from_sequence
import argparse
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from torch.optim.lr_scheduler import ReduceLROnPlateau


def load_progressive_window(data_dir, window):
    """Load X, y, match_ids for a single progressive window."""
    data_dir = Path(data_dir)
    x_file = list(data_dir.glob(f"progressive_w{window:02d}_*_X.npy"))[0]
    y_file = list(data_dir.glob(f"progressive_w{window:02d}_*_y.npy"))[0]
    match_ids_file = list(data_dir.glob(f"progressive_w{window:02d}_*_match_ids.json"))[0]
    X = np.load(x_file)
    y = np.load(y_file)
    with open(match_ids_file, "r") as f:
        match_ids = json.load(f)
    return X, y, match_ids


def split_matches(match_ids, val_split=0.15, test_split=0.15, seed=42):
    """Split unique match IDs into train/val/test sets."""
    unique_matches = sorted(set(match_ids))
    np.random.seed(seed)
    np.random.shuffle(unique_matches)
    num_matches = len(unique_matches)
    test_size = int(num_matches * test_split)
    val_size = int(num_matches * val_split)
    train_size = num_matches - test_size - val_size
    train_matches = unique_matches[:train_size]
    val_matches = unique_matches[train_size:train_size+val_size]
    test_matches = unique_matches[train_size+val_size:]
    return train_matches, val_matches, test_matches


def select_by_match(X, y, match_ids, match_set):
    """Select samples whose match_id is in match_set."""
    indices = [i for i, m in enumerate(match_ids) if m in match_set]
    X_sel = X[indices]
    y_sel = y[indices]
    return X_sel, y_sel


def train_step_with_masking(model, x, y, lengths, optimizer, apply_mask_during_training=True):
    """
    Training step with rule-based output masking applied BEFORE loss computation.
    """
    model.train()
    optimizer.zero_grad()
    
    # Convert one-hot to indices if needed
    if x.dim() == 3:
        x_indices = torch.argmax(x, dim=2).long()
    else:
        x_indices = x.long()
    
    # Get target indices
    if y.dim() == 2 and y.shape[1] > 1:
        target_indices = torch.argmax(y, dim=1)
    else:
        target_indices = y.long()
    
    # Forward pass with masking
    logits = model(x_indices, lengths, apply_masking=apply_mask_during_training, original_indices=x_indices)
    
    # Compute loss
    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, target_indices)
    
    # Backward pass
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    return loss, logits.detach()


def train_epoch_with_rules(model, dataloader, device, optimizer, scheduler=None):
    """Training epoch with rule-based masking."""
    model.train()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    for batch_idx, batch in enumerate(dataloader):
        sequences, targets, lengths = batch
        sequences = sequences.to(device)
        targets = targets.to(device)
        lengths = lengths.to(device)
        
        loss, predictions = train_step_with_masking(
            model, sequences, targets, lengths, optimizer, apply_mask_during_training=True
        )
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        all_predictions.append(predictions.cpu())
        
        if targets.dim() == 2 and targets.shape[1] > 1:
            target_indices = torch.argmax(targets, dim=1)
        else:
            target_indices = targets.long()
        all_targets.append(target_indices.cpu())
        
        if batch_idx % 100 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"    Batch {batch_idx}/{len(dataloader)}, Loss: {loss:.4f}, LR: {current_lr:.6f}")
    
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
    """Validation epoch with masking."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in dataloader:
            sequences, targets, lengths = batch
            sequences = sequences.to(device)
            targets = targets.to(device)
            lengths = lengths.to(device)
            
            # Convert input to indices
            if sequences.dim() == 3:
                seq_indices = torch.argmax(sequences, dim=2).long()
            else:
                seq_indices = sequences.long()
            
            # Forward with masking
            predictions = model(seq_indices, lengths, apply_masking=True, original_indices=seq_indices)
            
            if targets.dim() == 2 and targets.shape[1] > 1:
                target_indices = torch.argmax(targets, dim=1)
            else:
                target_indices = targets.long()
            
            loss = criterion(predictions, target_indices)
            total_loss += loss.item()
            all_predictions.append(predictions.cpu())
            all_targets.append(target_indices.cpu())
    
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


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss + self.min_delta:
            self.counter += 1
            print(f"  ⚠️  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def main():
    parser = argparse.ArgumentParser(description='Train Draft Transformer with Rule Encoding')
    parser.add_argument('--data_dir', type=str, default='data/progressive_windows_draft_order',
                        help='Directory containing progressive window files')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--test_split', type=float, default=0.15)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--max_seq_len', type=int, default=20)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*70}")
    print(f"🎯 Training Draft Transformer WITH RULE ENCODING & OUTPUT MASKING")
    print(f"{'='*70}")
    print(f"📱 Device: {device}")
    
    # Load and split data
    X1, y1, match_ids1 = load_progressive_window(args.data_dir, 1)
    train_matches, val_matches, test_matches = split_matches(
        match_ids1, val_split=args.val_split, test_split=args.test_split
    )
    
    print(f"\n📊 Data Split:")
    print(f"   Total matches: {len(set(match_ids1))}")
    print(f"   Train matches: {len(train_matches)}")
    print(f"   Val matches: {len(val_matches)}")
    print(f"   Test matches: {len(test_matches)}")
    
    # Load all windows
    all_train_X, all_train_y = [], []
    all_val_X, all_val_y = [], []
    all_test_X, all_test_y = [], []
    
    print(f"\n📦 Loading progressive windows...")
    for window in range(1, 20):
        X, y, match_ids = load_progressive_window(args.data_dir, window)
        train_X, train_y = select_by_match(X, y, match_ids, train_matches)
        val_X, val_y = select_by_match(X, y, match_ids, val_matches)
        test_X, test_y = select_by_match(X, y, match_ids, test_matches)
        
        all_train_X.append(train_X)
        all_train_y.append(train_y)
        all_val_X.append(val_X)
        all_val_y.append(val_y)
        all_test_X.append(test_X)
        all_test_y.append(test_y)
        print(f"  Window {window:2d}: Train={len(train_X):>5}, Val={len(val_X):>5}, Test={len(test_X):>5}")
    
    # Flatten lists
    train_X = [seq for arr in all_train_X for seq in arr]
    train_y = [label for arr in all_train_y for label in arr]
    val_X = [seq for arr in all_val_X for seq in arr]
    val_y = [label for arr in all_val_y for label in arr]
    test_X = [seq for arr in all_test_X for seq in arr]
    test_y = [label for arr in all_test_y for label in arr]
    
    print(f"\n📈 Total Samples:")
    print(f"   🚂 Train: {len(train_X):,}")
    print(f"   ✅ Val:   {len(val_X):,}")
    print(f"   🧪 Test:  {len(test_X):,}")
    
    num_champions = train_X[0].shape[-1]
    print(f"\n⚙️  Configuration:")
    print(f"   🎮 Champions: {num_champions}")
    print(f"   📏 Max sequence length: {args.max_seq_len}")
    
    # Create model WITH RULE ENCODING
    print(f"\n🏗️  Building model...")
    model = DraftTransformerWithRulesAndMasking(
        num_champions=num_champions,
        embedding_dim=512,
        rule_emb_dim=64,  # Dimension for rule features
        nhead=8,
        num_layers=8,
        max_seq_len=args.max_seq_len,
        dropout=0.05
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4, betas=(0.9, 0.98))
    
    print(f"   🧠 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   ✅ Rule encoding: ENABLED (action_type, team, phase, parity)")
    print(f"   ✅ Output masking: ENABLED (invalid champions get -inf logits)")
    
    # Create dataloaders
    train_loader = get_draft_dataloader(train_X, train_y, args.batch_size, shuffle=True)
    val_loader = get_draft_dataloader(val_X, val_y, args.batch_size, shuffle=False)
    test_loader = get_draft_dataloader(test_X, test_y, args.batch_size, shuffle=False)
    
    # Warmup scheduler
    num_warmup_steps = len(train_loader) * 2
    num_training_steps = len(train_loader) * args.epochs
    
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)))
    
    warmup_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training loop
    print(f"\n{'='*70}")
    print(f"🚀 Starting training for {args.epochs} epochs...")
    print(f"{'='*70}")
    print(f"⏱️  Batches per epoch: ~{len(train_loader)}")
    print(f"🔥 Warmup: {num_warmup_steps} steps ({num_warmup_steps//len(train_loader)} epochs)")
    
    best_val_acc = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    early_stopping = EarlyStopping(patience=10, min_delta=0.005)
    
    for epoch in range(args.epochs):
        print(f"\n📅 Epoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc, train_top5 = train_epoch_with_rules(
            model, train_loader, device, optimizer, warmup_scheduler
        )
        val_loss, val_acc, val_top5 = validate_epoch(model, val_loader, device)
        
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n🛑 Early stopping triggered at epoch {epoch+1}")
            break
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"  📈 Train - Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}%, Top5: {train_top5*100:.2f}%")
        print(f"  📊 Val   - Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%, Top5: {val_top5*100:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_acc': val_acc,
                'num_champions': num_champions,
                'max_seq_len': args.max_seq_len,
                'history': history
            }, save_dir / 'rules_best.pth')
            print(f"  💾 New best model saved! Val Acc: {val_acc*100:.2f}%")
    
    # Final test
    print(f"\n{'='*70}")
    print(f"🧪 Evaluating on test set...")
    print(f"{'='*70}")
    test_loss, test_acc, test_top5 = validate_epoch(model, test_loader, device)
    
    print(f"\n📊 Final Test Results:")
    print(f"   Loss:     {test_loss:.4f}")
    print(f"   Accuracy: {test_acc*100:.2f}%")
    print(f"   Top-5:    {test_top5*100:.2f}%")
    
    # Save plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training with Rule Encoding')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot([a*100 for a in history['train_acc']], label='Train Acc', linewidth=2)
    plt.plot([a*100 for a in history['val_acc']], label='Val Acc', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy Progress')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'rules_training.png', dpi=150)
    print(f"\n📊 Training curves saved to: {save_dir / 'rules_training.png'}")
    
    print(f"\n{'='*70}")
    print(f"✅ Training completed!")
    print(f"{'='*70}")
    print(f"🏆 Best Val Acc:   {best_val_acc*100:.2f}%")
    print(f"🎯 Final Test Acc: {test_acc*100:.2f}%")
    print(f"🎯 Final Test Top5: {test_top5*100:.2f}%")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
