
# STAGE 6 COMPLETION SUMMARY
## Real-Data Acquisition and Hybrid Dataset Feasibility

### Project
A Multimodal AI Framework for Future Flood Extent Prediction

### Study Area
Nagaon, Assam, India

### 1. Objective

The objective of Stage 6 was to acquire and inspect real-world satellite, rainfall and elevation datasets, assess their spatial and temporal compatibility, and investigate the feasibility of preparing a real/synthetic hybrid dataset.

### 2. Real Data Acquired

#### 2.1 Sentinel-1 SAR

Source: Sentinel-1 SAR VV data.

Available acquisition dates:
- 21 June 2021
- 23 June 2021
- 28 June 2021
- 3 July 2021

Raster properties:
- Dimensions: 100 × 100 pixels.
- CRS: EPSG:4326.
- Geographic footprint: 92.675–92.685°E and 26.335–26.345°N.

Data quality:
- 21 June: 10,000 valid pixels.
- 23 June: 0 valid pixels.
- 28 June: 3,397 valid pixels.
- 3 July: 10,000 valid pixels.

The 3 July scene was selected as the reference raster for DEM alignment.

#### 2.2 IMD Rainfall

Source: IMD RF25 daily rainfall dataset.

Observation period: 24 June–3 July 2021.

Properties:
- 10 daily rainfall records.
- Rainfall units: millimetres.
- Grid spacing: 0.25 degrees.
- Nearest grid point: 92.75°E, 26.25°N.
- Missing values in extracted CSV: 0.

Rainfall statistics:
- Minimum: 0.4215 mm.
- Maximum: 60.4983 mm.
- Mean: 11.5524 mm.

The nearest rainfall grid point is approximately 12.21 km from the SAR image centre.

Therefore, pixel-level spatial correspondence between rainfall and SAR has not been established.

#### 2.3 SRTM DEM

Source: USGS SRTM 1 Arc-Second Global.

Original properties:
- Dimensions: 3601 × 3601.
- CRS: EPSG:4326.
- Approximate native resolution: 30 metres.
- Data type: int16.
- NoData value: -32767.

The DEM overlaps the selected SAR footprint.

### 3. DEM Preprocessing and Alignment

The original SRTM DEM was resampled using bilinear interpolation onto the 3 July 2021 Sentinel-1 reference grid.

Output file:

stage6/processed/nagaon_srtm_aligned.tif

Output properties:
- Dimensions: 100 × 100.
- CRS: EPSG:4326.
- Valid pixels: 10,000.
- Invalid pixels: 0.

Elevation statistics:
- Minimum: 61.8864 m.
- Maximum: 79.8600 m.
- Mean: 69.1479 m.

Independent verification confirmed:
- Identical raster dimensions.
- Identical CRS.
- Identical affine transform.
- Complete valid-pixel coverage.

Resampling does not increase the original approximately 30 m terrain detail.

### 4. Spatial and Temporal Compatibility

SAR and SRTM:
- Geographic overlap confirmed.
- CRS compatibility confirmed.
- Raster grid alignment confirmed.
- Valid overlapping pixels: 10,000.

Rainfall and SAR:
- Temporal overlap exists for the 3 July SAR acquisition.
- The nearest IMD rainfall grid point is approximately 12.21 km away.
- Direct pixel-level spatial correspondence has not been established.

Further assessment is required before rainfall is incorporated into a spatially resolved hybrid model.

### 5. Flood-Reference Data Investigation

Historical NRSC/ISRO flood-inundation products for Assam in 2021 were identified through official archives.

However, a downloadable and independently verified flood-reference mask covering the selected Nagaon study footprint has not been obtained.

Consequently:
- No real flood-extent accuracy evaluation has been performed.
- No real-world model performance is claimed.
- Synthetic reference masks are not treated as real flood observations.

### 6. Software and Documentation Deliverables

The following Stage 6 files have been prepared:

- scripts/inspect_nagaon_data.py
- scripts/stage6_alignment_check.py
- scripts/check_imd_sar_proximity.py
- scripts/inspect_srtm_dem.py
- scripts/stage6_preprocessing.py
- scripts/verify_aligned_dem.py
- scripts/stage6_final_validation.py
- stage6_data_sources.md
- stage6_data_quality_report.md
- stage6_data_availability.csv
- stage6_alignment_report.md

Processed raster:
- processed/nagaon_srtm_aligned.tif

### 7. Final Validation

The final data-readiness validation confirmed:
- All expected input files were found.
- Documentation files were found.
- SAR and aligned DEM have an exact grid match.
- The rainfall CSV contains 10 records.
- No missing rainfall values were found.

### 8. Remaining Work

The following activities remain pending:

1. Establish the spatial suitability of the IMD rainfall input.
2. Obtain an independent real flood-reference mask covering the Nagaon study footprint.
3. Determine whether a scientifically defensible hybrid dataset can be constructed.
4. Perform real-data model evaluation only if valid independent reference data becomes available.

### 9. Conclusion

Stage 6 successfully completed the acquisition and initial quality assessment of real Sentinel-1 SAR, IMD rainfall and USGS SRTM elevation data for the Nagaon study area.

The SRTM DEM was successfully aligned with the Sentinel-1 reference grid and independently verified.

Although the data acquisition and SAR–DEM preprocessing objectives were achieved, rainfall spatial correspondence and independent flood-reference availability remain unresolved.

Therefore, hybrid model training and real flood-extent accuracy evaluation are not claimed as completed.

The work provides a documented foundation for future real-data integration while preserving the integrity of the original synthetic-data experiments.
