# Stage 6 — Real-Data Feasibility and Preliminary Analysis Report

**Project:** A Multimodal AI Framework for Future Flood Extent Prediction  
**Study area:** Nagaon, Assam, India  
**Event date examined:** 3 July 2021  
**Stage owner:** Person 2 — Real-data / hybrid-dataset work

## 1. Objective
This stage assessed whether real Earth-observation and rainfall data could be acquired, inspected and spatially checked for a preliminary real-data assessment. It does not replace the project's synthetic training data and does not establish validated real-world model performance.

## 2. Data acquired and inspected

### Sentinel-1 SAR
Two Sentinel-1A GRD acquisitions were used:
- 21 June 2021, 11:57:04 UTC — ascending, IW, VV/VH.
- 3 July 2021, 11:57:05 UTC — ascending, IW, VV/VH.

Catalogue metadata identifies C-band GRD data with nominal 10 m pixel spacing and stated resolution of 20 m range / 22 m azimuth. Both paired GeoTIFFs are 100 × 100, EPSG:4326, with VV, VH and validity-mask bands; each has 10,000 valid pixels. The 23 June separate raster had no valid VV pixels in its inspected band, and the 28 June separate raster had partial coverage; neither was used in the two-date paired comparison.

### Rainfall
The IMD-derived CSV covers 24 June–3 July 2021, with 10 daily records and no missing rainfall values. Values range from approximately 0.42 to 60.50 mm/day; mean is approximately 11.55 mm/day. The grid point (92.75°E, 26.25°N) is approximately 12.21 km from the SAR footprint centre. It is a potential regional temporal input only, not pixel-level rainfall over the SAR footprint.

### SRTM DEM
The USGS SRTM 1 Arc-Second Global tile `n26_e092_1arc_v3.tif` was acquired. Its source resolution is approximately 30 m and CRS is EPSG:4326. It was resampled to the Sentinel-1 reference grid and saved as `stage6/processed/nagaon_srtm_aligned.tif`. The aligned DEM has 10,000 valid pixels and an exact dimensions/CRS/transform match with the Sentinel-1 grid. Resampling does not create terrain detail finer than the source DEM.

### JRC Global Surface Water
JRC Global Surface Water v1.4 was exported and aligned to the Sentinel-1 grid as `real_data/jrc/processed/nagaon_jrc_aligned.tif`. Bands are `occurrence`, `seasonality`, `recurrence`, and `max_extent`. The `max_extent` band has 135 pixels with value 1 out of 10,000. Occurrence and recurrence have finite values in 135 pixels; seasonality has finite values in 6 pixels. `max_extent` means water was detected at least once during the historical observation record; it is not a date-specific July 2021 flood map and should not be treated as a permanent-water mask without further evidence.

## 3. Preliminary SAR change-detection candidate
An exploratory two-date VV/VH rule was applied to the 21 June and 3 July images. It selected pixels satisfying event-date dark-backscatter conditions and a decrease in at least one polarisation relative to the earlier image. JRC `max_extent` pixels were then excluded as a conservative historical-water exclusion.

Results:
- Common valid SAR pixels: 10,000
- Initial SAR candidates: 31
- JRC historical maximum-extent water pixels: 135
- Remaining candidate pixels after exclusion: 23

Outputs:
- `stage6/processed/nagaon_flood_candidate_20210703.tif`
- `stage6/processed/nagaon_flood_candidate_20210703.png`

The candidate pixels appear spatially isolated rather than forming coherent flood patches. Thresholds are exploratory and not calibrated or independently validated. This is a **preliminary SAR-derived change-candidate mask**, not a confirmed flood-extent reference mask.

## 4. Independent reference and validation status
An independent, georeferenced Nagaon flood-reference mask for 3 July 2021 was not obtained. A local project-folder search did not find the NRSC 3 July 2021 reference map. The project's `2021_reference_mask.png` is a synthetic-model output, not real-world ground truth.

Therefore:
- No real-world precision, recall, Dice, IoU or accuracy is reported.
- The 23 candidate pixels must not be described as confirmed flooded pixels.
- No real-data hybrid model training or valid real-world model evaluation is claimed as completed.

## 5. Quality checks completed
- Paired Sentinel-1 rasters: same 100 × 100 grid and 10,000 valid pixels each.
- Aligned SRTM DEM: exact grid match; 10,000 valid pixels.
- Aligned JRC raster: 100 × 100, EPSG:4326; NaN-aware band inspection completed.
- Rainfall CSV: 10 daily records, no missing values; approximately 12.21 km spatial offset from SAR footprint centre documented.

## 6. Limitations
1. Only two SAR dates were used. One earlier acquisition does not establish a complete pre-flood baseline or prove 21 June was flood-free.
2. The threshold method is exploratory and can be affected by land cover, soil moisture, vegetation, incidence geometry, speckle and processing differences.
3. Candidate pixels are scattered and do not currently show a convincing connected flood pattern.
4. JRC maximum extent is historical, not event-specific.
5. Rainfall is a regional grid-point observation, not a spatially matched pixel-level rainfall field.
6. SRTM has approximately 30 m native resolution; resampling does not add finer terrain information.
7. No independent georeferenced flood reference mask was obtained, so quantitative real-world validation is unavailable.

## 7. Stage 6 conclusion
Stage 6 achieved real-data acquisition, preliminary quality inspection, raster alignment and exploratory SAR change-candidate generation for the Nagaon 3 July 2021 case.

Stage 6 did **not** produce a validated real flood-reference mask, a scientifically verified hybrid training dataset, or real-world model accuracy results. Report this stage as a real-data feasibility and preliminary analysis study. Further work requires an independently sourced, date-matched, georeferenced flood extent reference followed by careful co-registration and validation.

## 8. Key local files
- `real_data/sentinel1/nagaon/consistent_pair/s1_nagaon_20210621_vv_vh.tif`
- `real_data/sentinel1/nagaon/consistent_pair/s1_nagaon_20210703_vv_vh.tif`
- `real_data/rainfall/nagaon_rainfall_20210624_20210703.csv`
- `stage6/real_data/dem/n26_e092_1arc_v3.tif`
- `stage6/processed/nagaon_srtm_aligned.tif`
- `real_data/jrc/processed/nagaon_jrc_aligned.tif`
- `stage6/processed/nagaon_flood_candidate_20210703.tif`
- `stage6/processed/nagaon_flood_candidate_20210703.png`

*These results describe the inspected real-data files and exploratory processing. They do not constitute independent ground truth or validated real-world model performance.*
