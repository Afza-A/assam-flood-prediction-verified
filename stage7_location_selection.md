# Stage 7: Cross-Location Generalisation — Location Selection

## Selected Evaluation Region
- **Location:** Kosi River Basin (Supaul–Saharsa Alluvial Reach), Bihar, India
- **Spatial Domain:** 10 km × 10 km grid centered at `86.78°E, 26.05°N` (`EPSG:32645`, WGS 84 / UTM Zone 45N)
- **Raster Dimensions:** `333 × 333` pixels at `30 m` spatial resolution (tiled into `33 × 33 = 1,089` non-overlapping `10 × 10` patches covering `330 × 330` pixels to match the frozen model's patch input contract)
- **Flood Event Window:** June 2020 Early-Monsoon Surge (`2020-06-01` to `2020-06-30`), segmented into Pre-Flood (`June 1–10`), Peak-Flood (`June 11–20`), and Post-Flood (`June 21–30`)

## Rationale for Selection
1. **Hydro-Geomorphic Comparability to Assam:** Like the Brahmaputra floodplain in Assam, the Kosi River in North Bihar is a snow- and monsoon-fed, heavily sediment-laden braided alluvial river system prone to rapid seasonal inundation and bank overflow.
2. **True Geographical & Domain Transfer:** Located ~650 km west of the Assam training domain with lower baseline floodplain elevation (`43–63 m` vs. Assam synthetic mean `70.40 m`) and distinct real-sensor noise characteristics, testing genuine out-of-distribution spatial transfer rather than temporal interpolation.
3. **Complete Multi-Modal Data Availability:** Verified cloud-free coverage across all four required modalities in Google Earth Engine: Copernicus Sentinel-1 IW VV SAR (`COPERNICUS/S1_GRD`), CHIRPS Daily Precipitation (`UCSB-CHG/CHIRPS/DAILY`), NASA SRTM 30m DEM (`USGS/SRTMGL1_003`), and JRC Global Surface Water (`JRC/GSW1_4/GlobalSurfaceWater`) for permanent-water masking.
