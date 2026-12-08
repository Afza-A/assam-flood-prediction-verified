
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

# ============================================================
# STAGE 8 - PERSON 1: INPUT DATA QUALITY AUDIT
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent
STAGE7 = PROJECT / "stage7"
PROCESSED = STAGE7 / "processed"
OUTPUT = Path(__file__).resolve().parent

report = []

def log(message=""):
    print(message)
    report.append(str(message))


log("=" * 65)
log("STAGE 8 - PERSON 1 INPUT DATA AUDIT")
log("=" * 65)

# ------------------------------------------------------------
# 1. INSPECT KOSI NUMPY ARRAYS
# ------------------------------------------------------------

array_files = [
    "kosi_sar_patches.npy",
    "kosi_dem_patches.npy",
    "kosi_rain_patches.npy",
    "kosi_mask_patches.npy",
    "kosi_sar_raw_330.npy",
    "kosi_mask_raw_330.npy"
]

log("\n1. KOSI NUMPY ARRAY INSPECTION")

for filename in array_files:
    path = PROCESSED / filename

    log(f"\n--- {filename} ---")

    if not path.exists():
        log("WARNING: File not found.")
        continue

    arr = np.load(path, mmap_mode="r")

    log(f"Shape: {arr.shape}")
    log(f"Data type: {arr.dtype}")
    log(f"NaN count: {np.isnan(arr).sum()}")
    log(f"Inf count: {np.isinf(arr).sum()}")
    log(f"Minimum: {np.nanmin(arr):.6f}")
    log(f"Maximum: {np.nanmax(arr):.6f}")
    log(f"Mean: {np.nanmean(arr):.6f}")
    log(f"Std: {np.nanstd(arr):.6f}")

# ------------------------------------------------------------
# 2. AUTOMATICALLY FIND ORIGINAL GEOTIFF FILES
# ------------------------------------------------------------

log("\n\n2. KOSI ORIGINAL GEOTIFF INSPECTION")

tif_files = []

for folder in [STAGE7, PROJECT]:
    if folder.exists():
        tif_files.extend(folder.rglob("*.tif"))
        tif_files.extend(folder.rglob("*.tiff"))

# Keep only files inside stage7 and remove duplicates
tif_files = sorted(set(
    p.resolve() for p in tif_files
    if STAGE7.resolve() in p.resolve().parents
))

if not tif_files:
    log("ERROR: No GeoTIFF files found inside stage7.")
else:
    log(f"Total GeoTIFF files found: {len(tif_files)}")

raster_metadata = []

for path in tif_files:
    log(f"\n--- {path.name} ---")

    try:
        with rasterio.open(path) as src:
            log(f"Dimensions: {src.width} x {src.height}")
            log(f"Bands: {src.count}")
            log(f"CRS: {src.crs}")
            log(f"Resolution: {src.res}")
            log(f"NoData: {src.nodata}")
            log(f"Transform: {src.transform}")

            raster_metadata.append({
                "File": path.name,
                "Path": str(path),
                "Width": src.width,
                "Height": src.height,
                "Bands": src.count,
                "CRS": str(src.crs),
                "Resolution": str(src.res),
                "Transform": str(src.transform),
                "NoData": src.nodata
            })

            for band in range(1, src.count + 1):
                data = src.read(band, masked=True)
                valid = data.compressed()

                if valid.size == 0:
                    log(f"Band {band}: No valid pixels")
                    continue

                log(
                    f"Band {band}: "
                    f"Min={valid.min():.6f}, "
                    f"Max={valid.max():.6f}, "
                    f"Mean={valid.mean():.6f}, "
                    f"Std={valid.std():.6f}, "
                    f"Masked={np.ma.getmaskarray(data).sum()}"
                )

    except Exception as e:
        log(f"ERROR reading raster: {e}")

# ------------------------------------------------------------
# 3. RASTER ALIGNMENT CHECK
# ------------------------------------------------------------

log("\n\n3. RASTER ALIGNMENT CHECK")

if len(raster_metadata) < 2:
    log("Not enough rasters to compare.")
else:
    reference = raster_metadata[0]
    all_aligned = True

    for item in raster_metadata[1:]:
        same = (
            item["Width"] == reference["Width"]
            and item["Height"] == reference["Height"]
            and item["CRS"] == reference["CRS"]
            and item["Transform"] == reference["Transform"]
        )

        log(
            f"{item['File']}: "
            f"{'MATCHES reference grid' if same else 'DIFFERS from reference grid'}"
        )

        if not same:
            all_aligned = False

    if all_aligned:
        log("All inspected rasters share the same grid.")
    else:
        log(
            "Some rasters differ from the reference grid. "
            "This is a diagnostic warning, not automatically an error. "
            "Check intended spatial coverage and preprocessing."
        )

# ------------------------------------------------------------
# 4. ASSAM CSV QUALITY CHECK
# ------------------------------------------------------------

log("\n\n4. ASSAM CSV INSPECTION")

csv_files = [
    "synthetic_assam_dem.csv",
    "synthetic_assam_sar_dataset_10x10.csv",
    "synthetic_assam_rainfall_june.csv",
    "synthetic_assam_flood_reference.csv"
]

for filename in csv_files:
    path = PROJECT / filename

    log(f"\n--- {filename} ---")

    if not path.exists():
        log("WARNING: File not found.")
        continue

    try:
        df = pd.read_csv(path)

        log(f"Rows: {len(df)}")
        log(f"Columns: {list(df.columns)}")
        log(f"Missing cells: {df.isna().sum().sum()}")
        log(f"Duplicate rows: {df.duplicated().sum()}")

        numeric = df.select_dtypes(include=np.number)

        if not numeric.empty:
            log("Numeric column statistics:")
            log(numeric.describe().to_string())

    except Exception as e:
        log(f"ERROR reading CSV: {e}")

# ------------------------------------------------------------
# 5. RAINFALL FILE AND BAND ORDER
# ------------------------------------------------------------

log("\n\n5. RAINFALL FILES AND BAND COUNTS")

rainfall_files = [
    p for p in tif_files
    if "rainfall" in p.name.lower()
]

if rainfall_files:
    for path in rainfall_files:
        try:
            with rasterio.open(path) as src:
                log(f"{path.name}: {src.count} bands")
        except Exception as e:
            log(f"{path.name}: ERROR - {e}")
else:
    log("No rainfall GeoTIFF files identified.")

log(
    "\nNOTE: Band dates and chronological order must be "
    "verified against source metadata or acquisition records. "
    "Band counts and filenames alone cannot prove exact dates."
)

# ------------------------------------------------------------
# 6. SAVE REPORT
# ------------------------------------------------------------

report_path = OUTPUT / "input_data_audit.txt"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

log("\n" + "=" * 65)
log("INPUT DATA AUDIT FINISHED")
log(f"Report saved to: {report_path}")
log("=" * 65)
