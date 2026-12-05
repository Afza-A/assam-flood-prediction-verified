
from pathlib import Path
import rasterio
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "Real SAR": ROOT / "real_data" / "sentinel1" / "nagaon"
               / "s1_nagaon_20210703_vv.tif",

    "Original SRTM DEM": ROOT / "stage6" / "real_data" / "dem"
                         / "n26_e092_1arc_v3.tif",

    "Aligned SRTM DEM": ROOT / "stage6" / "processed"
                        / "nagaon_srtm_aligned.tif",

    "Rainfall CSV": ROOT / "real_data" / "rainfall"
                    / "nagaon_rainfall_20210624_20210703.csv",

    "Data sources report": ROOT / "stage6" / "stage6_data_sources.md",

    "Data quality report": ROOT / "stage6" / "stage6_data_quality_report.md",

    "Data availability CSV": ROOT / "stage6"
                             / "stage6_data_availability.csv",

    "Alignment report": ROOT / "stage6"
                         / "stage6_alignment_report.md",
}

print("=" * 60)
print("STAGE 6 - FINAL DATA READINESS CHECK")
print("=" * 60)

for name, path in FILES.items():
    print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")

sar_path = FILES["Real SAR"]
dem_path = FILES["Aligned SRTM DEM"]
rain_path = FILES["Rainfall CSV"]

if sar_path.exists() and dem_path.exists():
    with rasterio.open(sar_path) as sar, rasterio.open(dem_path) as dem:
        same_grid = (
            sar.width == dem.width
            and sar.height == dem.height
            and sar.crs == dem.crs
            and sar.transform == dem.transform
        )

        print("\nSAR-DEM exact grid match:", same_grid)

if rain_path.exists():
    rainfall = pd.read_csv(rain_path)
    print("\nRainfall records:", len(rainfall))
    print("Missing rainfall values:",
          int(rainfall["Rainfall_mm"].isna().sum()))

print("\nIMPORTANT:")
print("This check does not establish rainfall pixel alignment.")
print("It does not create a hybrid dataset or evaluate a flood model.")
print("Independent real flood-reference data is still required.")

print("\nValidation check completed.")
