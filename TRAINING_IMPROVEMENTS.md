# Transformer Training Improvements

## Problem
After 30 epochs of training, the model showed no learning:
- Loss: ~4.28 (close to random baseline of log(171) = 5.14)
- Accuracy: ~4.6% (worse than random 1/171 = 0.58%)
- Metrics completely flat across all epochs

## Applied Improvements

### 1. **Increased Learning Rate with Warmup** ✅
- **Old**: lr = 0.0001 (default Adam)
- **New**: lr = 0.003 with 2-epoch warmup
- **Why**: Higher learning rate helps escape local minima. Warmup prevents early instability.
- **Implementation**: LambdaLR scheduler that linearly increases LR for first 2 epochs, then decays

### 2. **Increased Model Capacity** ✅
- **Old**: embedding_dim=64, num_layers=6
- **New**: embedding_dim=512, num_layers=8
- **Why**: Complex draft patterns may need more parameters. ~585K → ~15M parameters
- **Trade-off**: More memory usage but better pattern learning

### 3. **Reduced Dropout** ✅
- **Old**: dropout=0.1
- **New**: dropout=0.05
- **Why**: Lower dropout allows model to learn more freely in early stages
- **Note**: With 131K training samples, heavy regularization may hinder learning

### 4. **Reduced Weight Decay** ✅
- **Old**: weight_decay=0.01
- **New**: weight_decay=1e-4 (0.0001)
- **Why**: Less aggressive regularization during initial learning phase

### 5. **Gradient Clipping** ✅
- **Value**: max_norm=1.0
- **Why**: Prevents exploding gradients in deep transformers
- **Location**: Applied in both train_step() and train_epoch()

### 6. **Improved Optimizer Configuration** ✅
- **Optimizer**: AdamW (better than Adam for weight decay)
- **Betas**: (0.9, 0.98) - more aggressive momentum
- **Why**: Better convergence properties for transformers

### 7. **Learning Rate Monitoring** ✅
- Added LR display in training logs every 100 batches
- Helps verify warmup and plateau scheduler behavior

### 8. **Early Stopping Adjustment** ✅
- **Old**: patience=7, min_delta=0.01
- **New**: patience=10, min_delta=0.005
- **Why**: Give model more time to learn with less strict improvement threshold

## Expected Results

With these changes, you should see:
1. **Epochs 1-2**: Loss should drop significantly during warmup (5.0 → 3.5)
2. **Epochs 3-10**: Steady accuracy improvement (5% → 15%+)
3. **Epochs 10-30**: Convergence to competitive accuracy (20-30%+)

If the model still doesn't learn:
- Check for **label leakage** (target champion already in input)
- Verify **data quality** (are patterns learnable?)
- Try **simpler baseline** (MLP on flattened sequence)

## Training Command

```bash
python src/training/train.py --epochs 50 --batch_size 32 --max_seq_len 20 --save_dir checkpoints/
```

## Monitoring Tips

Watch for:
- ✅ Loss decreasing each epoch
- ✅ LR gradually increasing during warmup (first ~8K steps)
- ✅ Accuracy improving beyond 10% by epoch 5
- ⚠️ If loss stays flat after epoch 3, stop and investigate data

## Key Files Modified

- `src/training/train.py`: All hyperparameter changes, warmup scheduler
- `src/training/loss.py`: Gradient clipping (already present)
- `src/models/draft_transformer.py`: Model unchanged (batch_first=True already correct)
