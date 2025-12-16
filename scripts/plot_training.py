"""
Live Training Monitor - Plot loss and accuracy curves during/after training
"""
import json
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

def plot_training_history(checkpoint_path='checkpoints/grouped_best.pth'):
    """Load and plot training history from checkpoint"""
    import torch
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    history = checkpoint.get('history', {})
    
    if not history:
        print("❌ No training history found in checkpoint")
        return
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot 1: Loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    ax2.plot(epochs, [acc * 100 for acc in history['train_acc']], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, [acc * 100 for acc in history['val_acc']], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # Add best epoch marker
    best_epoch = checkpoint.get('epoch', 0) + 1
    best_val_acc = checkpoint.get('val_acc', 0) * 100
    ax2.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, label=f'Best (Epoch {best_epoch})')
    ax2.text(best_epoch, best_val_acc, f'  {best_val_acc:.1f}%', 
             fontsize=10, color='green', fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    save_path = Path('checkpoints/training_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Plot saved to: {save_path}")
    
    plt.show()
    
    # Print summary statistics
    print("\n📊 Training Summary:")
    print(f"   Total Epochs: {len(epochs)}")
    print(f"   Best Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"   Final Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"   Final Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"   Final Train Acc: {history['train_acc'][-1]*100:.2f}%")
    print(f"   Final Val Acc: {history['val_acc'][-1]*100:.2f}%")
    
    # Calculate improvement
    if len(epochs) > 1:
        loss_improvement = history['train_loss'][0] - history['train_loss'][-1]
        acc_improvement = (history['train_acc'][-1] - history['train_acc'][0]) * 100
        print(f"\n📈 Improvement:")
        print(f"   Loss: {loss_improvement:+.4f}")
        print(f"   Accuracy: {acc_improvement:+.2f}%")

if __name__ == "__main__":
    import sys
    
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/grouped_best.pth'
    
    if not Path(checkpoint_path).exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("   Run training first or provide correct checkpoint path")
        sys.exit(1)
    
    plot_training_history(checkpoint_path)
