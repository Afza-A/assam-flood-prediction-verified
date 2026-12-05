
# Stage 6: Spatial Alignment Assessment

## 1. Study Area

Study area: Nagaon, Assam, India.

Reference raster: Sentinel-1 SAR VV acquired on 3 July 2021.

SAR footprint:
- Longitude: 92.675 to 92.685
- Latitude: 26.335 to 26.345
- CRS: EPSG:4326
- Dimensions: 100 x 100 pixels

## 2. SAR and SRTM DEM Alignment

The real USGS SRTM 1 Arc-Second Global DEM was resampled onto the 3 July 2021 Sentinel-1 reference grid using bilinear interpolation.

Independent verification confirmed:

- SAR dimensions: 100 x 100.
- DEM dimensions: 100 x 100.
- Both CRS: EPSG:4326.
- Both affine transforms: identical.
- Valid aligned DEM pixels: 10,000.
- Invalid aligned DEM pixels: 0.

Aligned elevation statistics:
- Minimum: 61.886 m.
- Maximum: 79.860 m.
- Mean: 69.148 m.

The SAR and aligned DEM therefore share the same raster grid.

The original SRTM terrain resolution is approximately 30 m. Resampling does not create additional terrain detail.

## 3. IMD Rainfall Spatial Assessment

The nearest IMD grid point to the SAR centre is:

- Longitude: 92.75.
- Latitude: 26.25.

SAR image centre:
- Longitude: 92.68.
- Latitude: 26.34.

Approximate distance: 12.21 km.

IMD grid spacing:
- Longitude: 0.25 degrees.
- Latitude: 0.25 degrees.

The rainfall point is outside the SAR footprint.

The rainfall series may represent regional rainfall conditions, but direct pixel-level spatial correspondence has not been established.

## 4. Temporal Compatibility

Available SAR dates:
- 21 June 2021.
- 23 June 2021.
- 28 June 2021.
- 3 July 2021.

Available rainfall dates:
- 24 June to 3 July 2021.

The 3 July SAR acquisition falls within the extracted rainfall period.

The 21 June and 23 June scenes precede the rainfall period.

## 5. SAR Data Quality

- 21 June: 10,000 valid pixels.
- 23 June: 0 valid pixels.
- 28 June: 3,397 valid pixels.
- 3 July: 10,000 valid pixels.

The 3 July scene is selected as the current reference raster for DEM alignment.

## 6. Alignment Decision

SAR and real SRTM DEM:
- Spatial coverage: verified.
- CRS compatibility: verified.
- Raster dimensions: verified.
- Affine transform: verified.
- Valid pixel overlap: 10,000 pixels.

IMD rainfall:
- Temporal overlap with 3 July SAR: available.
- Regional grid information: available.
- Exact spatial correspondence: not established.

Therefore, SAR and SRTM alignment is complete, while rainfall integration requires an explicit regional-input assumption and further justification.

## 7. Flood Reference Availability

An independently verified, spatially aligned real flood-reference mask for the Nagaon footprint has not been obtained.

Consequently:
- No real flood-extent accuracy is reported.
- No hybrid model evaluation is claimed.
- Synthetic flood labels are not treated as real-world reference data.

## 8. Conclusion

Real Sentinel-1 SAR, IMD rainfall and USGS SRTM data have been acquired and inspected.

The real SRTM DEM has been successfully aligned with the Sentinel-1 reference grid.

Further work is required to establish rainfall spatial suitability and obtain an independent real flood-reference mask before hybrid flood evaluation can be conducted.


## Rainfall Spatial Suitability Assessment

An assessment was conducted using the extracted IMD rainfall CSV.

- Number of daily observations: 10.
- Observation period: 24 June–3 July 2021.
- Missing rainfall values: 0.
- IMD grid location: 92.75°E, 26.25°N.
- Sentinel-1 image centre: 92.68°E, 26.34°N.
- Approximate separation: 12.21 km.

The IMD grid point is outside the selected Sentinel-1 footprint.

Therefore, the rainfall observations cannot be treated as pixel-level rainfall measurements for the 100 × 100 SAR image.

Potential use as a regional temporal input requires further methodological justification and model compatibility checks.

No rainfall data was spatially interpolated or modified during this assessment.
