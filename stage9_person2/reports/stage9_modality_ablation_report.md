
# Stage 9 – Modality Ablation Report

## 1. Objective

To investigate the contribution of SAR, DEM and rainfall features to flood prediction performance.

## 2. Method

Inference-time feature masking was applied to the original frozen multimodal model.

When a modality was removed, its 32-channel encoder feature map was replaced with zeros before feature fusion.

The original decoder architecture and checkpoint were retained.

## 3. Experimental Setup

- Validation events: 60
- Validation year: 2024
- Threshold: 0.50
- Device: CPU
- Original frozen checkpoint used for all configurations.
- 2025 test dataset not used.

## 4. Results

| Configuration | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| Full model | 0.8414 | 0.8777 | 0.8592 | 0.7531 |
| SAR + DEM | 0.8259 | 0.8709 | 0.8478 | 0.7358 |
| SAR + Rainfall | 0.8403 | 0.8676 | 0.8538 | 0.7448 |
| DEM + Rainfall | 0.8787 | 0.7891 | 0.8315 | 0.7116 |

## 5. Findings

- The full three-modality model achieved the highest Dice and IoU.
- Removing rainfall reduced Dice to 0.8478.
- Removing DEM reduced Dice to 0.8538.
- Removing SAR reduced Dice to 0.8315.
- DEM + Rainfall achieved the highest Precision but lower Recall.

## 6. Conclusion

The results suggest that all three modalities contribute useful information to the original model.

The full model achieved the strongest overall validation performance.

SAR appears particularly important for maintaining Recall in these experiments.

## 7. Limitations

- This was inference-time feature masking, not modality-specific retraining.
- Results are based on synthetic Assam validation data.
- Only one random seed was used.
- No independent real-world flood reference was used.
- Kosi Bihar transfer improvement has not been established.

## 8. Output

modality_ablation_results.csv
