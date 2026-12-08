# Stage 8 – Person 1: Dataset Analysis and Preprocessing Report

## 1. Objective

The objective of Person 1's work is to examine the Assam training dataset and Bihar Kosi evaluation dataset, verify the quality and consistency of the model inputs, investigate preprocessing and normalization, and identify potential data-related contributors to poor cross-location generalisation.

## 2. Dataset Comparison

The Assam dataset contains synthetic SAR, DEM and rainfall records. The Kosi evaluation dataset contains real geospatial inputs for the June 2020 event.

The statistical comparison produced the following results:

| Modality | Assam Mean | Kosi Mean | Assam Std | Kosi Std |
|---|---:|---:|---:|---:|
| SAR | -14.9797 | -8.1367 | 5.1939 | 1.6963 |
| DEM | 70.4036 | 51.9660 | 7.1290 | 2.3266 |
| Rainfall | 13.3940 | 4.9638 | 13.2041 | 13.2029 |

Assam statistics were calculated from the source CSV records. Kosi statistics were calculated from the original raster data after cropping to 330 × 330 pixels and applying the raster validity mask where applicable.

These statistics should be interpreted with the differences in geographical regions, data sources, data populations and preprocessing representations in mind.

## 3. Kosi Array Quality Audit

The following processed arrays were inspected:

| Array | Shape |
|---|---|
| SAR | (1089, 1, 10, 10) |
| DEM | (1089, 1, 10, 10) |
| Rainfall | (1089, 100, 10, 1) |
| Reference mask | (1089, 1, 10, 10) |

All inspected arrays contained zero NaN and infinite values.

The rainfall dimensions are consistent with the rainfall encoder's expected input format.

## 4. Flood Mask Distribution and Validity

The original Kosi reference mask was inspected using its raster validity mask.

- Original raster dimensions: 333 × 333.
- Original valid flood pixels: 313.
- Original NoData pixels: 110,576.
- Valid non-flood pixels: 0.
- Cropped raster dimensions: 330 × 330.
- Valid flood pixels after cropping: 312.
- NoData pixels after cropping: 108,588.
- One additional flood pixel at row 331, column 162 falls outside the selected crop.

The existing `kosi_mask_raw_330.npy` was compared with the cropped original raster. The comparison passed exactly, confirming that the processed mask preserves the cropped raster values.

**Important data-quality limitation:** The zero-valued pixels represent NoData rather than confirmed non-flood observations. Therefore, the 108,588 NoData pixels must not be treated as negative labels during model evaluation.

The apparent flood proportion of 0.2865% (312 out of 108,900 pixels) must not be interpreted as the true flood prevalence because the remaining pixels are unlabelled.

The current reference mask is insufficient for conventional binary flood/non-flood evaluation because it contains no valid non-flood observations. A separate validity mask is required to distinguish labelled from unlabelled areas. Further evaluation should be restricted to valid reference observations, and this limitation must be disclosed in the project report.

## 5. Spatial Alignment and Preprocessing Verification

The existing Stage 7 verification records establish that:

- The input rasters passed the spatial alignment check.
- The raster grid uses EPSG:32645.
- The input rasters have compatible spatial dimensions and transforms.
- The original 333 × 333 raster inputs were cropped to 330 × 330.
- The cropped inputs were divided into 1,089 non-overlapping 10 × 10 patches.
- A separate preprocessing verification reproduced the stored SAR, DEM and rainfall arrays exactly, with maximum absolute difference 0.0.

The verification confirms that the processed inputs match the source rasters under the documented preprocessing procedure.

## 6. Rainfall Sequence

The Kosi rainfall input consists of ten pre-flood rainfall bands intended to represent June 1–10, 2020.

The processed rainfall shape is `(1089, 100, 10, 1)`, preserving the ten-step temporal dimension.

The preprocessing verification reproduced the stored rainfall array exactly and confirmed the ten-band sequence used by the preprocessing pipeline.

However, exact calendar dates could not be independently confirmed from the raster metadata alone. The original data source or download records should be checked to verify the date associated with each band.

Some daily bands contain zero rainfall values. These should not be treated as missing observations without additional evidence. Under the frozen normalization statistics, zero rainfall maps to approximately -1.4681.

## 7. Normalization and Cross-Location Distribution Analysis

A normalization comparison was performed between the synthetic Assam datasets and the original Kosi pre-flood rasters. The Kosi rasters were cropped to 330 × 330 pixels to match the Stage 7 preprocessing region.

The frozen Assam training normalization statistics were applied without modification.

| Modality | Assam Mean | Kosi Mean | Kosi Normalized Mean | Kosi Normalized Std |
|---|---:|---:|---:|---:|
| SAR | -14.9797 | -8.1367 | 1.2811 | 0.3449 |
| DEM | 70.4036 | 51.9660 | -2.5863 | 0.3264 |
| Rainfall | 13.3940 | 4.9638 | -0.8358 | 1.6816 |

The frozen Assam normalization statistics were:

| Modality | Frozen Mean | Frozen Std |
|---|---:|---:|
| SAR | -14.4372 | 4.9180 |
| DEM | 70.4036 | 7.1290 |
| Rainfall | 11.5263 | 7.8514 |

The results indicate substantial distribution differences between the two geographical regions.

- **SAR:** Kosi has a higher mean and lower standard deviation than Assam. Applying the frozen statistics produces a normalized Kosi mean of approximately 1.2811.
- **DEM:** Kosi elevation values are considerably lower than the Assam training distribution, producing a normalized mean of approximately -2.5863.
- **Rainfall:** Kosi has a lower mean and a median of zero. Applying the frozen statistics produces a normalized mean of approximately -0.8358.

These differences provide evidence of cross-location input distribution shift and may contribute to reduced model generalisation. However, this analysis does not establish that normalization differences are the sole cause of poor Kosi performance.

The frozen Assam normalization statistics were preserved. No modification of the original frozen model or Stage 7 processed arrays was performed.

**Limitation:** The complete Assam CSV distributions are descriptive dataset statistics and are not necessarily identical to the exact samples used to calculate the frozen training normalization parameters.

## 8. Potential Data-Related Limitations

1. **Domain shift:** Synthetic Assam inputs and real Kosi satellite observations may have different statistical and physical characteristics.
2. **Elevation distribution:** Kosi elevation values are lower than the frozen Assam DEM training mean.
3. **Rainfall resolution:** Resampling coarse CHIRPS rainfall to a 30 m grid does not create genuine 30 m rainfall information.
4. **Reference-mask limitation:** The Kosi mask is a SAR/JRC-derived proxy, not independently surveyed ground truth. It contains valid flood observations but no valid non-flood observations.
5. **NoData handling:** Unlabelled pixels must be excluded from reference-based evaluation rather than treated as negative labels.
6. **Patch context:** Non-overlapping 10 × 10 patches do not provide neighbouring-patch context during inference.
7. **Rainfall metadata:** Exact calendar dates for individual rainfall bands could not be independently confirmed from raster metadata alone.

These are potential contributors or methodological limitations. Their individual effects have not been established by this audit.

## 9. Recommendations for Person 2

- Investigate class-imbalance-aware loss functions, while accounting for the limitations of the available reference mask.
- Examine the effect of normalization and domain shift using controlled experiments.
- Perform modality-specific experiments to assess SAR, DEM and rainfall contributions.
- Investigate spatial continuity and patch-boundary effects.
- Keep the frozen baseline checkpoint and threshold unchanged for fair comparisons.
- Do not tune thresholds using the Kosi reference labels and then report the same data as independent test evaluation.
- Use a complete reference dataset with valid flood and non-flood observations for conventional binary evaluation.

## 10. Conclusion

The Kosi input arrays passed the recorded numerical, dimensional, spatial-alignment and preprocessing-reproduction checks.

The major findings are the differences between synthetic training and real evaluation inputs, the limitations of the Kosi reference mask, and the potential effects of rainfall resolution and spatial patching.

The reference-mask investigation established that the current Kosi mask contains only valid flood observations and NoData pixels, with no valid non-flood observations. This is an important limitation for interpreting the Stage 7 evaluation results.

The normalization comparison also identified substantial distribution differences between Assam and Kosi across SAR, DEM and rainfall inputs.

These findings provide a data-quality basis for Person 2's controlled model-improvement experiments. They do not establish a single cause of the poor Kosi direct-transfer performance.