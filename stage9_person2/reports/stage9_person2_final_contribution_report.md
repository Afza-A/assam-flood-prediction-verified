# STAGE 9 â€“ PERSON 2 FINAL CONTRIBUTION REPORT
## Model Improvement and Training Experiments
**Project:** A Multimodal AI Framework for Future Flood Extent Prediction  
**Group:** 26PB19  
**Contribution:** Person 2 â€“ Model Improvement and Training Experiments

---

## 1. Introduction

The objective of Stage 9 was to investigate model improvement strategies, conduct controlled training experiments, evaluate alternative configurations, and document their effects on flood prediction performance.

The work covered threshold sensitivity analysis using the Kosi Bihar cross-location prediction outputs and model training experiments using the synthetic Assam dataset.

All experiments were conducted separately from the original project workflow. The original frozen model checkpoint was preserved.

## 2. Work Completed

The following activities were completed:

1. Threshold sensitivity analysis on Kosi prediction outputs.
2. Loss function comparison.
3. Model validation comparison.
4. Modality ablation experiments.
5. Normalization experiments.
6. Training checkpoint and experiment history management.
7. Experimental reporting and documentation.

## 3. Kosi Bihar Threshold Sensitivity Analysis

### 3.1 Objective

The objective was to investigate how changing the prediction threshold affects flood detection on the Kosi cross-location prediction outputs.

### 3.2 Methodology

- Loaded the saved Kosi predicted probability array.
- Loaded the corresponding raw reference mask.
- Evaluated thresholds from 0.10 to 0.90 in increments of 0.05.
- Calculated recall using the 312 known positive reference pixels.
- Recorded the number of detected known positive pixels and predicted flooded pixels.

### 3.3 Selected Results

| Threshold | Recall | Detected positive pixels | Predicted flooded pixels |
|---:|---:|---:|---:|
| 0.10 | 0.8590 | 268 | 96,089 |
| 0.20 | 0.7917 | 247 | 89,034 |
| 0.30 | 0.7340 | 229 | 82,159 |
| 0.40 | 0.6827 | 213 | 74,749 |
| 0.50 | 0.6378 | 199 | 65,701 |
| 0.60 | 0.5577 | 174 | 52,612 |
| 0.70 | 0.4583 | 143 | 36,748 |
| 0.80 | 0.3654 | 114 | 19,681 |
| 0.90 | 0.1923 | 60 | 3,386 |

### 3.4 Observations

- Increasing the threshold reduced the predicted flooded area.
- Recall on known positive pixels also decreased as the threshold increased.
- Lower thresholds detected more known flooded pixels but produced much larger predicted flooded areas.

### 3.5 Important Data Limitation

The Kosi reference mask contained:

- Known flood pixels: 312
- Known non-flood pixels: 0
- Invalid pixels: 108,588

Therefore, conventional Precision, false-positive count, Dice and IoU cannot be reliably calculated from this reference mask.

The analysis was restricted to known-positive recall and predicted flooded area. The Kosi mask was not used for supervised model training.

## 4. Loss Function Experiments â€“ Synthetic Assam Dataset

### 4.1 Objective

Different loss functions were compared to investigate their effect on flood segmentation performance.

### 4.2 Experimental Setup

- Training events: 180 (2021â€“2023)
- Validation events: 60 (2024)
- Reserved test events: 60 (2025)
- Batch size: 4
- Learning rate: 0.0001
- Optimizer: Adam
- Maximum epochs: 20
- Early stopping patience: 5
- Random seed: 42
- Prediction threshold: 0.50

Each experiment started from the original frozen checkpoint.

### 4.3 Results

| Loss configuration | Validation Dice | Precision | Recall | IoU |
|---|---:|---:|---:|---:|
| Combined BCE + Dice | 0.8601 | 0.8348 | 0.8869 | 0.7545 |
| Weighted BCE | 0.8578 | 0.8660 | 0.8497 | 0.7510 |
| Dice Loss | **0.8616** | 0.8340 | 0.8911 | **0.7569** |
| Combined Weighted BCE + Dice | 0.8605 | 0.8587 | 0.8622 | 0.7551 |

### 4.4 Observations

- Dice Loss achieved the highest validation Dice and IoU.
- Weighted BCE achieved the highest precision.
- Combined BCE and Dice provided a balanced alternative.
- The differences were relatively small.

No single loss configuration was conclusively superior across all metrics.

## 5. Validation Model Comparison

The original frozen model and fine-tuned checkpoints were evaluated on the same 2024 validation dataset at threshold 0.50.

| Model | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| Original frozen model | 0.8414 | 0.8777 | 0.8592 | 0.7531 |
| Combined BCE + Dice | 0.8348 | 0.8869 | 0.8601 | 0.7545 |
| Weighted BCE | 0.8660 | 0.8497 | 0.8578 | 0.7510 |
| Dice Loss | 0.8340 | 0.8911 | **0.8616** | **0.7569** |
| Combined Weighted BCE + Dice | 0.8587 | 0.8622 | 0.8605 | 0.7551 |

The Dice Loss experiment achieved an absolute validation Dice improvement of approximately 0.0024 over the original frozen model.

However, its precision was lower than the original model's precision. The improvement was modest and based on a single seed.

## 6. Modality Ablation Experiments

### 6.1 Objective

The purpose was to investigate the contribution of different input modalities to the model's validation performance.

### 6.2 Methodology

The original frozen model was evaluated with different modality feature combinations.

Removed modality feature maps were zeroed before the decoder. The decoder and remaining model weights were unchanged.

This was an inference-time feature-masking experiment, not independent retraining of each modality combination.

### 6.3 Results

| Modality configuration | Precision | Recall | Dice | IoU |
|---|---:|---:|---:|---:|
| SAR + DEM + Rainfall | 0.8414 | 0.8777 | **0.8592** | **0.7531** |
| SAR + DEM | 0.8259 | 0.8709 | 0.8478 | 0.7358 |
| SAR + Rainfall | 0.8403 | 0.8676 | 0.8538 | 0.7448 |
| DEM + Rainfall | **0.8787** | 0.7891 | 0.8315 | 0.7116 |

### 6.4 Observations

- The complete multimodal configuration achieved the highest Dice and IoU.
- DEM + Rainfall achieved the highest precision but lower recall.
- Removing SAR produced a noticeable reduction in Dice.
- The complete three-modality configuration provided the best overall balance in this experiment.

## 7. Normalization Experiments

### 7.1 Objective

The objective was to investigate whether an alternative normalization method could improve model validation performance.

### 7.2 Methods

Two normalization approaches were compared:

1. Original Assam Z-score normalization.
2. Min-Max normalization.

The recalculated training-set Z-score statistics were also verified and found to be practically identical to the original statistics. Therefore, a separate training run was not treated as an independent experiment.

### 7.3 Results

| Normalization method | Best epoch | Validation Dice |
|---|---:|---:|
| Original Assam Z-score | 1 | **0.8601** |
| Min-Max | 2 | 0.8563 |

### 7.4 Observations

- Original Assam Z-score normalization achieved higher validation Dice.
- Min-Max normalization did not improve performance.
- The original normalization method remains the preferred approach based on these experiments.

## 8. Experiment Management and Output Files

All Stage 9 work was maintained in a separate folder outside the original project directory.

Important files include:

### Threshold Analysis
- `threshold_sensitivity.py`
- `threshold_sensitivity_results.csv`

### Loss Experiments
- `train_improved_model.py`
- `evaluate_loss_experiments.py`
- `reports/experiment_results.csv`
- `reports/validation_model_comparison.csv`
- `reports/stage9_loss_experiment_report.md`
- `reports/stage9_validation_comparison.md`

### Modality Experiments
- `modality_ablation.py`
- `reports/stage9_modality_ablation_report.md`

### Normalization Experiments
- `normalization_experiments.py`
- `normalization_dataset.py`
- `normalization_training_experiment.py`
- `reports/training_normalization_stats.json`
- `reports/normalization_experiment_results.csv`
- `reports/normalization_original_assam_history.csv`
- `reports/normalization_minmax_history.csv`
- `reports/stage9_normalization_experiment_report.md`

### Checkpoints
- `experimental_checkpoints/`
- Separate checkpoints for loss and normalization experiments.

## 9. Overall Findings

The experiments produced the following findings:

1. Threshold selection significantly affected the predicted Kosi flooded area and recall on known positive reference pixels.
2. Dice Loss achieved the highest validation Dice among the tested loss configurations.
3. The complete three-modality configuration achieved the highest Dice and IoU in the inference-time modality ablation.
4. Original Assam Z-score normalization performed better than Min-Max normalization.
5. The observed improvements were relatively small and require further investigation across multiple random seeds.

## 10. Limitations

- The Kosi reference mask did not contain valid non-flood pixels, limiting the available evaluation metrics.
- The loss, modality and normalization experiments were conducted using the synthetic Assam dataset.
- The experiments used a single random seed.
- The 2025 held-out test set was not used for model selection or training.
- The experiments do not establish real-world flood prediction accuracy.
- Cross-location generalization was not completed as part of this individual experimental work.
- The modality ablation results represent inference-time feature masking rather than retrained modality-specific models.

## 11. 2024 Validation Threshold Sensitivity

A threshold sensitivity experiment was conducted using the 2024 Assam validation dataset.

### Methodology
- Used 60 validation events from 2024.
- Loaded the original frozen model checkpoint.
- Evaluated probability thresholds from 0.10 to 0.95 at increments of 0.05.
- Calculated pooled pixel Dice for each threshold.
- Did not use the reserved 2025 test dataset.

### Results
- Best threshold: 0.50
- Best validation Dice: 0.8591816
- Number of thresholds evaluated: 18

The results showed that Dice increased up to threshold 0.50 and decreased at higher thresholds.

Results and visualization:
- `threshold_sensitivity_2024/threshold_sensitivity_2024.csv`
- `threshold_sensitivity_2024/threshold_sensitivity_2024.png`

The experiment reports Dice only; precision, recall and false-positive counts were not included in this threshold CSV.
## 12. Final Conclusion

Stage 9 Person 2 work successfully completed threshold sensitivity analysis, loss function experiments, validation model comparisons, modality ablation and normalization experiments.

Among the tested configurations, Dice Loss achieved the highest validation Dice of 0.8616, while the full three-modality configuration achieved the highest Dice of 0.8592 in the modality ablation experiment. Original Assam Z-score normalization achieved a validation Dice of 0.8601, outperforming Min-Max normalization.

These results provide experimental evidence about the effects of different training and model configurations. However, they remain preliminary and are limited to synthetic Assam validation data and the available Kosi proxy mask.

The original frozen model checkpoint and the reserved 2025 test dataset were preserved throughout the experiments.

**Final Status: Stage 9 â€“ Person 2 experimental work completed and documented.**
