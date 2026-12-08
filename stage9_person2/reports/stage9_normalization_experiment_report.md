# Stage 9 – Normalization Experiment Report

## 1. Objective

The objective of this experiment was to investigate whether changing the input normalization method improves the validation performance of the existing multimodal flood prediction model.

Two normalization methods were compared:

1. Original Assam Z-score normalization.
2. Min-Max normalization.

The original frozen Assam model checkpoint was used as the starting point for both experiments.

## 2. Experimental Setup

### Dataset

- Training dataset: 180 synthetic events from 2021–2023.
- Validation dataset: 60 synthetic events from 2024.
- Reserved test dataset: 60 synthetic events from 2025.
- Input modalities: SAR VV, DEM and rainfall.
- Grid dimensions: 10 × 10 pixels.

The 2025 test dataset was not used during training or validation.

### Model and Training Configuration

| Parameter | Configuration |
|---|---|
| Initial model | Frozen Assam checkpoint |
| Checkpoint epoch | 4 |
| Initial validation Dice | 0.8592 |
| Batch size | 4 |
| Maximum epochs | 20 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | 0.5 BCE + 0.5 Dice |
| Early stopping patience | 5 |
| Random seed | 42 |
| Prediction threshold | 0.50 |
| Device | CPU |

Both experiments started from the same original frozen checkpoint.

## 3. Normalization Methods

### 3.1 Original Assam Z-score

The original normalization statistics were retained:

| Modality | Mean | Standard deviation |
|---|---:|---:|
| SAR VV | -14.4372 | 4.9180 |
| DEM | 70.4036 | 7.1290 |
| Rainfall | 11.5263 | 7.8514 |

The normalization formula was:

`Normalized value = (Raw value - Mean) / Standard deviation`

### 3.2 Min-Max Normalization

The alternative method scaled input values using training-set minimum and maximum statistics.

The normalization formula was:

`Normalized value = (Raw value - Minimum) / (Maximum - Minimum)`

Training-set statistics were reused for validation data to avoid calculating normalization parameters from the validation distribution.

### 3.3 Training-set Z-score Verification

A separate verification confirmed that recalculating Z-score statistics from the training split produced practically identical results to the original Assam statistics.

Therefore, a separate training run for this method was not considered an independent normalization experiment.

## 4. Experimental Results

The best validation results were:

| Metric | Original Assam Z-score | Min-Max |
|---|---:|---:|
| Best epoch | 1 | 2 |
| Validation Dice | **0.8601** | 0.8563 |
| Precision | 0.8348 | 0.8351 |
| Recall | 0.8869 | 0.8786 |

The Precision and Recall values are reported at each method's best-Dice epoch.

### Validation Dice Comparison

- Original Assam Z-score: 0.860069
- Min-Max: 0.856314
- Absolute difference: approximately 0.003756

The original Assam Z-score method achieved the higher validation Dice score.

## 5. Observations

1. Original Assam Z-score normalization achieved a validation Dice score of 0.8601 at epoch 1.
2. Min-Max normalization achieved a validation Dice score of 0.8563 at epoch 2.
3. Min-Max normalization did not improve the validation Dice score.
4. The original Z-score method also achieved slightly higher recall at its best-Dice epoch.
5. Both experiments completed successfully with early stopping.
6. The results suggest that retaining the original normalization method is preferable for the current model and dataset.

## 6. Conclusion

The normalization experiment indicates that the original Assam Z-score normalization performed better than Min-Max normalization in the conducted validation experiments.

The original normalization achieved a validation Dice score of 0.8601, compared with 0.8563 for Min-Max normalization.

Therefore, the original Assam Z-score normalization is retained as the preferred approach based on the current experimental evidence.

The observed difference is relatively small and should be interpreted as a preliminary result rather than proof of statistically significant improvement.

## 7. Limitations

- The experiments used a single random seed.
- Multiple-seed statistical analysis was not performed.
- Evaluation was conducted using the synthetic Assam validation dataset.
- The 2025 held-out test dataset was intentionally not accessed.
- These experiments do not establish real-world flood prediction accuracy or cross-location generalization.

## 8. Output Files

The following files were generated:

### Checkpoints

- `experimental_checkpoints/normalization_original_assam.pth`
- `experimental_checkpoints/normalization_minmax.pth`

### Training Histories

- `reports/normalization_original_assam_history.csv`
- `reports/normalization_minmax_history.csv`

### Results

- `reports/normalization_experiment_results.csv`

## 9. Final Status

**Normalization experiments completed successfully.**

The original Assam Z-score normalization remains the preferred normalization method based on the current validation results.

The original frozen model checkpoint and the reserved 2025 test dataset were preserved.
