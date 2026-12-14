# Person 1 — Kosi Data Verification and False-Positive Analysis

## 1. Objective
The objective of this work was to verify the Kosi reference mask, investigate false-positive predictions and prepare spatial visualizations for cross-location flood prediction evaluation.

## 2. Reference Mask Verification

The original Kosi reference mask was examined.

- Raster dimensions: 333 × 333
- Total pixels: 110,889
- Valid pixels: 313
- Invalid / NoData pixels: 110,576
- Valid flood pixels: 313
- Valid non-flood pixels: 0

After cropping to 330 × 330:
- Valid pixels: 312
- Valid flood pixels: 312
- Valid non-flood pixels: 0
- Invalid / NoData pixels: 108,588

One valid flood pixel was outside the crop at row 331, column 162.

The existing processed mask matched the cropped original raster.

**Finding:** The original reference mask does not contain confirmed non-flood observations. NoData pixels must not be interpreted as non-flood labels.

## 3. Corrected Three-Class Reference Mask

The corrected reference mask was used for the exploratory false-positive analysis.

Classes:
- 1: Potential flood
- 0: Potential non-flood
- 255: Unknown / NoData

The 330 × 330 evaluation crop contained:
- Potential flood candidates: 40
- Potential non-flood candidates: 990
- NoData pixels: 107,870

These are SAR/JRC-derived candidate labels, not independent field-verified ground truth.

## 4. False-Positive Analysis

At a prediction threshold of 0.5:
- False-positive candidates: 673

The false-positive coordinate CSV was generated and saved.

## 5. Spatial Analysis

The false-positive map showed:
- Uneven spatial distribution.
- Visible clusters near the right edge.
- Smaller clusters around columns 75–90 and 115–130.
- Isolated candidates in other parts of the study area.

The spatial pattern alone does not establish the physical causes of these predictions.

## 6. Visualizations Produced

1. Kosi false-positive spatial map.
2. Kosi reference mask and model prediction comparison.

## 7. Limitations

- The reference labels are derived from SAR and JRC information.
- The candidate labels are not independent field-verified observations.
- Some apparent false positives may reflect limitations in the reference labels.
- Additional geographic and independent reference data are needed to establish the causes of the observed patterns.

## 8. Conclusion

The original Kosi mask was verified, its NoData limitations were documented, and a separate three-class candidate reference mask was used for exploratory analysis.

A total of 673 false-positive candidates were identified at threshold 0.5. Spatial visualizations were generated to support further investigation.

The results provide useful evidence for evaluating cross-location model behavior but do not establish definitive real-world Kosi flood accuracy.

## 9. Deliverables

- kosi_mask_validity_report.txt
- false_positive_spatial_observations.md
- false_positive_coordinates.csv
- kosi_false_positive_map.png
- kosi_reference_prediction_comparison.png
- generate_false_positive_coordinates.py
- plot_false_positive_map.py
- plot_kosi_reference_prediction_comparison.py