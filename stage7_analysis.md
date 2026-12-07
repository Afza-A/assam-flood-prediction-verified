Stage 7: Cross-Location Generalisation Analysis (Bihar Kosi Basin, June 2020)

1. Experimental Protocol (Approach A — Direct Transfer)

* Model: Frozen MultimodalFloodModel (frozen_model/best_flood_model.pth, Epoch 4), with zero retraining and zero fine-tuning.
* Threshold: Original frozen probability threshold 0.5.
* Input adaptation: Kosi GeoTIFF rasters (333 × 333, 30 m export resolution, EPSG:32645) were normalized using the original Assam training statistics in normalization_stats.json. Inputs were cropped to 330 × 330 and divided into 33 × 33 = 1,089 non-overlapping 10 × 10 patches (108,900 evaluated pixels).
* Inputs: Pre-flood Sentinel-1 SAR VV (June 1–10, 2020): [1089, 1, 10, 10]; static SRTM DEM: [1089, 1, 10, 10]; pre-flood daily rainfall (June 1–10, 2020, 10 bands): [1089, 100, 10, 1].
* Verification: Raster alignment passed. A separate preprocessing verification reproduced the existing SAR, DEM and rainfall arrays exactly (maximum absolute difference 0.0). The patch-based reference mask reconstructed the saved 330 × 330 mask exactly.

2. Quantitative Results

Evaluation	Data type	Approach	Threshold	Precision	Recall	Dice	IoU	Accuracy
Assam 2025	Synthetic	Frozen model reference	0.5	—	—	0.8762	0.7796	—
Bihar Kosi (June 2020)	Real-data transfer	Approach A — Direct Transfer	0.5	0.0030	0.6378	0.0060	0.0030	0.3975

Bihar confusion matrix (108,900 evaluated pixels): TP 199; FP 65,502; FN 113; TN 43,086.

The reference mask contains 312 positive pixels (199 + 113), approximately 0.29% of the evaluated pixels.

3. Diagnostic Analysis

Q1. Did the model generalise successfully to Bihar?

The direct-transfer result indicates poor overall spatial generalisation from the Assam synthetic evaluation setting to the Bihar Kosi real-data setting. The model detected 199 of the 312 positive reference pixels, giving recall of 0.6378. However, it also produced 65,502 false-positive pixels. Consequently, precision was 0.0030, Dice was 0.0060, and IoU was 0.0030.

The recall result shows that some reference-positive pixels were detected, but it does not establish that the model learned transferable physical cues. The very low precision, Dice and IoU show that the predicted flood extent did not agree well with the reference mask. This result demonstrates a substantial cross-location performance drop; it should not be described as successful generalisation.

Q2. What may explain the false positives?

The current experiment evaluates all three modalities together. It does not isolate SAR, DEM or rainfall contributions on Bihar data. Therefore, the available results do not prove that DEM or SAR individually caused the false positives.

Potential contributors for separate investigation include:

* DEM distribution shift: Frozen Assam normalization uses DEM mean 70.4036 m and standard deviation 7.1290 m. The Kosi raster elevation range reported in the project analysis is 43–63 m. This difference can shift normalized DEM values relative to the training distribution.
* SAR domain shift: Real Sentinel-1 VV imagery can contain speckle and surface effects that differ from synthetic SAR inputs.
* Rainfall resolution: CHIRPS has native spatial resolution of approximately 5.5 km; exporting it to a 30 m grid does not create new fine-scale rainfall information.

These are plausible explanations, not proven causes. Modality ablation or controlled input-replacement experiments would be required to attribute the false positives to a particular modality.

Q3. Were the input distributions different?

The available project measurements indicate differences between the synthetic Assam training data and the real Kosi inputs:

1. Elevation: Kosi elevation was reported as 43–63 m, compared with the Assam training DEM mean of 70.4036 m.
2. Rainfall: Kosi pre-flood rainfall was reported as 0.00–50.42 mm/day; Assam training rainfall statistics were mean 11.5263 mm/day and standard deviation 7.8514 mm/day.
3. SAR: Kosi pre-flood VV values were reported as approximately -22.42 to +5.46 dB. Real SAR measurements may contain variability not represented in synthetic inputs.
4. Class prevalence: The Kosi reference mask has 312 positive pixels among 108,900 evaluated pixels (approximately 0.29%), indicating severe class imbalance.

These observations are consistent with domain shift, although the precise contribution of each difference has not been isolated.

Q4. Could spatial resolution affect the predictions?

Yes. The evaluation uses 30 m exported rasters and non-overlapping 10 × 10 patches. Each patch covers approximately 300 m × 300 m.

* Coarse rainfall source: CHIRPS native resolution is approximately 5.5 km. Resampling it to 30 m aligns the raster grids but does not add genuine 30 m rainfall detail.
* Patch context: Independent, non-overlapping patch inference does not provide neighbouring-patch context to the model. This may affect spatial continuity near patch boundaries.

These are methodological limitations; their individual effects were not quantified in this experiment.

Q5. How reliable is the reference mask?

The Bihar reference is a SAR/JRC-derived flood-reference proxy, not independent ground-surveyed ground truth. It was generated using peak-flood Sentinel-1 VV backscatter (< -16.0 dB during June 11–20) and a permanent-water exclusion based on JRC Global Surface Water occurrence (> 80%).

This proxy provides a reproducible reference for the experiment, but it has limitations. A single SAR threshold can miss flooded vegetation and may classify smooth wet soil or sandbars as water. Therefore, the reported metrics measure agreement with this derived proxy, not definitive accuracy against independently verified flood boundaries.

4. Conclusion

The frozen Assam model was evaluated on the Bihar Kosi June 2020 inputs without retraining, fine-tuning, changing normalization statistics, or changing the threshold. The direct-transfer evaluation completed successfully, but measured segmentation performance was poor: Dice 0.0060 and IoU 0.0030, with a large number of false positives.

The preprocessing and alignment checks passed, so the result is not explained by a detected raster-grid mismatch or a discrepancy between the verified source rasters and saved input arrays. However, the experiment does not establish the exact cause of the performance drop. Distribution differences, coarse rainfall information, real-versus-synthetic SAR characteristics, class imbalance and reference-mask limitations are relevant factors for further investigation.

The Bihar result must remain reported as Approach A — Direct Transfer using frozen threshold 0.5. Any threshold-sensitivity experiment or Bihar-adapted/fine-tuned model must be reported separately as a different experiment. The current results must not be replaced by tuned results.

5. Reproducibility and Output Files

* Frozen checkpoint: frozen_model/best_flood_model.pth
* Frozen threshold: frozen_model/best_threshold.json (0.5)
* Training normalization statistics: frozen_model/normalization_stats.json
* Input arrays: stage7/processed/
* Evaluation script: stage7/stage7_evaluation.py
* Metrics table: stage7/stage7_metrics.csv
* Prediction visualisation and arrays: stage7/stage7_prediction_maps/

No model retraining or fine-tuning was performed for Approach A.