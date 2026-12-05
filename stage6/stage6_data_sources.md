
# Stage 6: Real-Data and Hybrid Dataset Assessment

## 1. Study Area

Study area: Nagaon region, Assam, India.

The Stage 6 assessment uses the available Nagaon Sentinel-1 SAR and IMD rainfall files.

## 2. Sentinel-1 SAR Data

Source: Sentinel-1 SAR GeoTIFF files.

Available acquisition dates:
- 21 June 2021
- 23 June 2021
- 28 June 2021
- 3 July 2021

Image properties:
- Polarization: VV and VH are listed in the acquisition catalogue.
- Raster dimensions: 100 x 100 pixels.
- CRS: EPSG:4326.
- Geographic bounds: 92.675–92.685°E and 26.335–26.345°N.
- Raster contains two bands; Band 1 stores VV values and Band 2 is used as a validity mask for the 3 July product.

Quality assessment:
- 21 June: 10,000 valid pixels.
- 23 June: 0 valid pixels.
- 28 June: 3,397 valid pixels.
- 3 July: 10,000 valid pixels.

The 23 June image is unusable based on the current validity check. The 28 June image contains substantial invalid coverage.

The 3 July image is the current preferred candidate for further processing.

## 3. IMD Rainfall Data

Source file: RF25_ind2021_rfp25.nc.

Format: NetCDF3 Classic.

Variables:
- LONGITUDE
- LATITUDE
- TIME
- RAINFALL

Temporal coverage: 1 January to 31 December 2021.

Grid dimensions:
- 135 longitude points.
- 129 latitude points.
- 365 daily time steps.

Grid spacing:
- 0.25 degrees longitude.
- 0.25 degrees latitude.

Rainfall units: mm.

Extracted rainfall period: 24 June to 3 July 2021.

Number of daily records: 10.

Missing values in the extracted CSV: 0.

Maximum daily rainfall: approximately 60.50 mm on 30 June 2021.

## 4. Spatial Relationship

Sentinel-1 image centre:
- Longitude: 92.680°E.
- Latitude: 26.340°N.

Nearest IMD rainfall grid point:
- Longitude: 92.750°E.
- Latitude: 26.250°N.

Approximate distance: 12.21 km.

The rainfall point is outside the Sentinel-1 image footprint.

The IMD grid is relatively coarse compared with the SAR raster. Rainfall may be considered as a regional input only after documenting this spatial limitation.

## 5. DEM Status

The currently inspected Nagaon elevation grid is from synthetic_assam_dem.csv.

It contains 100 Nagaon grid cells, with synthetic elevation values ranging from 58.817 m to 84.333 m.

A real SRTM DEM has not yet been verified.

## 6. Flood Reference Data

An independent real flood-reference mask has not yet been verified.

Therefore, no real flood-extent accuracy or real-world model performance is claimed at this stage.

## 7. Current Assessment

Real Sentinel-1 SAR and IMD rainfall files have been acquired and inspected.

Initial raster quality and spatial checks have been completed.

Further work is required to verify a real DEM, assess spatial alignment, identify an independent flood-reference dataset, and determine whether a defensible hybrid dataset can be constructed.

No hybrid model evaluation has been completed.


## 8. Real SRTM DEM Acquisition and Alignment

Source: USGS SRTM 1 Arc-Second Global.

Downloaded file: n26_e092_v3.tif (local filename: n26_e092_1arc_v3.tif).

Original DEM properties:
- Dimensions: 3601 x 3601.
- CRS: EPSG:4326.
- Resolution: approximately 30 m.
- Data type: int16.
- NoData value: -32767.
- Valid pixels: 12,926,383.

SAR footprint elevation statistics:
- Minimum: 61 m.
- Maximum: 80 m.
- Mean: approximately 69.20 m.
- Valid DEM pixels in inspected footprint: 1,296.

The real SRTM DEM was resampled using bilinear interpolation onto the 3 July 2021 Sentinel-1 reference grid.

Aligned output:
- File: nagaon_srtm_aligned.tif.
- Dimensions: 100 x 100.
- CRS: EPSG:4326.
- Valid pixels: 10,000.
- Invalid pixels: 0.
- Minimum elevation: 61.89 m.
- Maximum elevation: 79.86 m.
- Mean elevation: 69.15 m.

Independent verification confirmed that the aligned DEM and Sentinel-1 raster have identical dimensions, CRS, and affine transform.

Note: Resampling the approximately 30 m SRTM DEM to the SAR grid does not increase its native terrain detail.
