
# Stage 9 – Loss Function Experiment Report

## 1. Objective

To investigate whether alternative loss functions improve the fine-tuning performance of the frozen Assam multimodal flood prediction model.

## 2. Experimental Setup

- Training dataset: 180 synthetic events (2021–2023)
- Validation dataset: 60 synthetic events (2024)
- Reserved test dataset: 60 synthetic events (2025)
- Batch size: 4
- Optimizer: Adam
- Learning rate: 0.0001
- Maximum epochs: 20
- Early stopping patience: 5
- Device: CPU
- Random seed: 42

Each experiment was initialized from the same original frozen checkpoint.

## 3. Results

| Experiment | Best Epoch | Dice | Precision | Recall | IoU |
|---|---:|---:|---:|---:|---:|
| Combined BCE + Dice | 1 | 0.8601 | 0.8348 | 0.8869 | 0.7545 |
| Weighted BCE | 1 | 0.8578 | 0.8660 | 0.8497 | 0.7510 |
| Dice | 2 | 0.8616 | 0.8340 | 0.8911 | 0.7569 |
| Combined Weighted BCE + Dice | 2 | 0.8605 | 0.8587 | 0.8622 | 0.7551 |

## 4. Observations

- Dice loss achieved the highest validation Dice and IoU.
- Dice loss also achieved the highest validation Recall.
- Weighted BCE achieved the highest validation Precision.
- Combined Weighted BCE + Dice provided a more balanced Precision and Recall.
- The differences between experiments were relatively small.

## 5. Conclusion

Dice loss was the leading experiment based on validation Dice and IoU, achieving a validation Dice of 0.8616.

However, no loss function dominated every metric. The results are preliminary and based on one random seed.

## 6. Limitations

- Experiments used synthetic Assam training and validation data.
- The reserved 2025 test set was not used.
- No independent real-world flood ground truth was used.
- Kosi Bihar cross-location improvement has not been established by these experiments.
- Results require further evaluation before claiming generalisation improvement.

## 7. Generated Files

- experimental_checkpoints/combined_bce_dice_best.pth
- experimental_checkpoints/weighted_bce_best.pth
- experimental_checkpoints/dice_best.pth
- experimental_checkpoints/combined_weighted_bce_dice_best.pth
- reports/experiment_results.csv
- reports/combined_bce_dice_history.csv
- reports/weighted_bce_history.csv
- reports/dice_history.csv
- reports/combined_weighted_bce_dice_history.csv
