# BanPickAI - Deep Learning Ban/Pick System

A Deep Learning system for predicting optimal ban and pick strategies in competitive games.

## Project Structure

```
BanPickAI/
├── data/
│   ├── raw/                    # Raw game data
│   ├── processed/              # Cleaned and preprocessed data
│   └── splits/                 # Train/validation/test splits
├── src/
│   ├── data/                   # Data processing modules
│   ├── models/                 # Model architectures
│   ├── training/               # Training scripts
│   ├── inference/              # Prediction and inference
│   └── utils/                  # Utility functions
├── notebooks/                  # Jupyter notebooks for exploration
├── configs/                    # Configuration files
├── scripts/                    # Training and evaluation scripts
├── tests/                      # Unit tests
└── outputs/                    # Model outputs and results
```

## Features

- Data collection and preprocessing pipeline
- Multiple model architectures for ban/pick prediction
- Training and evaluation framework
- Real-time inference system
- Comprehensive logging and monitoring

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Prepare your data in the `data/raw/` directory
3. Run data preprocessing: `python scripts/preprocess_data.py`
4. Train a model: `python scripts/train_model.py`
5. Make predictions: `python scripts/predict.py`

## Data Format

The system expects game data with the following structure:
- Game ID
- Team compositions
- Ban/pick sequences
- Game outcomes
- Match metadata (duration, patch version, etc.)