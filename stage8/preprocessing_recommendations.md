# Preprocessing Recommendations

Based on the Stage 8 dataset analysis and preprocessing checks, the following recommendations are proposed:

## 1. Preserve the Frozen Baseline Normalization
The existing Assam training normalization statistics should remain unchanged for the frozen baseline model. This ensures that the original model evaluation remains reproducible.

## 2. Investigate Cross-Location Distribution Differences
The Kosi dataset shows substantial differences from the Assam dataset:
- SAR values have a higher mean and lower standard deviation.
- DEM values have a lower mean and lower standard deviation.
- Rainfall has a lower mean, with many zero-valued observations.

These differences may contribute to poor cross-location generalisation.

## 3. Conduct Controlled Normalization Experiments
Person 2 can investigate alternative normalization methods using training data only. The results should be compared against the frozen baseline without modifying the original model or its normalization statistics.

## 4. Handle NoData Values Correctly
The Kosi reference mask contains NoData pixels. These must not be treated as confirmed non-flood observations. A separate validity mask should be maintained, and evaluation should use only valid reference observations.

## 5. Improve Reference Data Quality
The current Kosi reference mask contains valid flood observations but no valid non-flood observations. A more complete reference dataset containing both flood and non-flood labels is required for reliable conventional binary flood-extent evaluation.

## 6. Verify Rainfall Band Dates
The rainfall raster contains 10 bands representing the pre-flood input sequence. However, exact calendar dates could not be confirmed from the raster metadata alone. The original data source or download records should be checked to verify the date associated with each band.

## 7. Investigate Zero Rainfall Values
Zero rainfall values should be preserved if they represent genuine rainfall measurements. Entirely zero-valued bands should be checked against the original data source to rule out export or data-availability issues.

## 8. Maintain Reproducibility
All preprocessing steps, normalization statistics, input dimensions, raster alignment checks and experiment configurations should be documented. The existing Stage 7 processed arrays should remain unchanged.

## 9. Use Controlled Evaluation
Any preprocessing or normalization improvements should be evaluated through clearly separated training, validation and test procedures. Final test labels must not be used for threshold selection or model tuning.

## Conclusion
The dataset analysis indicates that cross-location distribution differences and limitations in the Kosi reference mask are important issues to investigate. Addressing these issues through controlled preprocessing experiments and improved reference data can support more reliable cross-location evaluation.