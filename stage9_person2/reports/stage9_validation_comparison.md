
# Stage 9 – Original vs Fine-Tuned Model Comparison

## Objective

Compare the original frozen multimodal flood prediction model against four fine-tuned models using the 2024 validation dataset.

## Experimental Conditions

- Validation events: 60
- Validation year: 2024
- Threshold: 0.50
- Device: CPU
- Original checkpoint preserved.
- 2025 test dataset not used.

## Results

| Model | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| Original frozen | 0.8414 | 0.8777 | 0.8592 | 0.7531 |
| Combined BCE + Dice | 0.8348 | 0.8869 | 0.8601 | 0.7545 |
| Weighted BCE | 0.8660 | 0.8497 | 0.8578 | 0.7510 |
| Dice loss | 0.8340 | 0.8911 | 0.8616 | 0.7569 |
| Combined Weighted BCE + Dice | 0.8587 | 0.8622 | 0.8605 | 0.7551 |

## Main Findings

Dice loss achieved the highest validation Dice (0.8616) and IoU (0.7569).

Compared with the original frozen model, Dice loss improved:
- Dice by approximately 0.0024.
- Recall by approximately 0.0134.
- IoU by approximately 0.0038.

Precision decreased by approximately 0.0074.

Weighted BCE achieved the highest Precision (0.8660).

## Conclusion

Dice loss is the leading candidate based on validation Dice and IoU. However, its improvement is modest and comes with a Precision trade-off.

The results are preliminary and based on one random seed.

## Limitations

- Evaluation uses synthetic Assam validation data.
- The 2025 test set remains reserved.
- No independent real-world flood reference was used.
- Kosi Bihar cross-location improvement has not yet been demonstrated.

## Output

validation_model_comparison.csv

