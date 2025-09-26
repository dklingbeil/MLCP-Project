# MLCP Sound Event Detection Project

A sound event detection system for urban environmental audio analysis using deep learning.

## Overview

This project implements a bidirectional GRU-based classifier for detecting 10 types of urban sound events:
- Speech, Dog Bark, Rooster Crow, Shout
- Lawn Mower, Chainsaw, Jackhammer, Power Drill  
- Horn Honk, Siren

The system processes 1.2-second audio segments and optimizes for a custom cost matrix that heavily penalizes false negatives.

## Key Features

- **BiGRU Architecture**: Bidirectional GRU with temporal modeling
- **Cost-Aware Training**: Custom loss function based on evaluation cost matrix
- **Adaptive Thresholding**: Class-specific decision thresholds optimized per sound type
- **Frame-to-Segment Aggregation**: Converts frame-level predictions to segment-level outputs

## Results

- **Baseline Cost**: 108 (naive all-zeros predictor)
- **Final Model Cost**: ~38-40 on test set
- **Improvement**: ~65% cost reduction

## Project Structure

```
├── run_model.py          # Main training and evaluation script
├── challenge.ipynb       # Jupyter notebook with experiments
├── compute_cost.py       # Cost evaluation utilities
├── data/                 # Training dataset
├── customer_data/        # Customer test set
└── checkpoints/          # Trained model weights
```

## Usage

1. **Train Model**:
```bash
python run_model.py
```

2. **Generate Predictions**:
Load checkpoint and run inference on test data (see notebook for examples)

## Team General
- Sumeyya Karaibrahimova
- Sujeong Kim  
- David Klingbeil
- Dennis Mardaus

## Technical Details

- **Input**: Audio embeddings (pre-extracted features)
- **Architecture**: BiGRU (1024 hidden units, 2 layers) + linear classifier
- **Training**: PyTorch Lightning with early stopping
- **Evaluation**: Custom cost function with class-specific FN/FP penalties