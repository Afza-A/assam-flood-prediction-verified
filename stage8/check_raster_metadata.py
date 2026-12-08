
from pathlib import Path
import rasterio
import numpy as np

# ============================================================
# STAGE 8 - PERSON 1
# RASTER MASK AND RAINFALL METADATA INVESTIGATION
# ============================================================

PROJECT = Path(__file__).resolve().parent.parent
STAGE7 = PROJECT / "stage7"

# Automatically locate the original raster files
tif_files = list(STAGE7.rglob("*.tif")) + list(STAGE7.rglob("*.tiff"))

mask_files = [p for p in tif_files if "reference_mask" in p.name.lower()]
rain_files = [p for p in tif_files if "rainfall" in p.name.lower()]

report = []

def log(message=""):
    print(message)
    report.append(str(message))


log("=" * 65)
log("STAGE 8 - MASK AND RAINFALL INVESTIGATION")
log("=" * 65)

# ------------------------------------------------------------
# 1. REFERENCE MASK INVESTIGATION
# ------------------------------------------------------------

log("\n1. REFERENCE FLOOD MASK INVESTIGATION")

if not mask_files:
    log("ERROR: Reference mask not found.")
else:
    for path in mask_files:
        log(f"\nFile: {path.name}")

        with rasterio.open(path) as src:
            data = src.read(1)
            mask = src.read_masks(1)

            log(f"Dimensions: {src.width} x {src.height}")
            log(f"Declared NoData: {src.nodata}")
            log(f"Data type: {src.dtypes[0]}")

            unique, counts = np.unique(data, return_counts=True)

            log("\nRaw pixel value counts:")

            for value, count in zip(unique, counts):
                log(f"Value {value}: {count} pixels")

            log("\nRaster validity mask:")
            log(f"Valid pixels: {np.count_nonzero(mask)}")
            log(f"Invalid/NoData pixels: {np.count_nonzero(mask == 0)}")

            log("\nZero and one interpretation:")
            log(f"Zero-valued pixels: {np.count_nonzero(data == 0)}")
            log(f"One-valued pixels: {np.count_nonzero(data == 1)}")

            zero_valid = np.count_nonzero((data == 0) & (mask > 0))
            zero_invalid = np.count_nonzero((data == 0) & (mask == 0))

            log(f"Zero pixels marked valid: {zero_valid}")
            log(f"Zero pixels marked NoData: {zero_invalid}")

            log(
                "\nIMPORTANT: The declared NoData value and the actual "
                "pixel validity mask must be considered when interpreting "
                "the flood labels."
            )

# ------------------------------------------------------------
# 2. PROCESSED MASK COMPARISON
# ------------------------------------------------------------

log("\n\n2. PROCESSED MASK INVESTIGATION")

processed = STAGE7 / "processed"
processed_mask = processed / "kosi_mask_raw_330.npy"

if processed_mask.exists():
    arr = np.load(processed_mask)

    unique, counts = np.unique(arr, return_counts=True)

    log(f"Processed mask shape: {arr.shape}")

    for value, count in zip(unique, counts):
        log(f"Value {value}: {count} pixels")

    log(f"Flood pixel count (value 1): {np.count_nonzero(arr == 1)}")
    log(f"Non-flood pixel count (value 0): {np.count_nonzero(arr == 0)}")
else:
    log("Processed raw mask not found.")

# ------------------------------------------------------------
# 3. RAINFALL RASTER METADATA
# ------------------------------------------------------------

log("\n\n3. RAINFALL RASTER METADATA INVESTIGATION")

if not rain_files:
    log("ERROR: Rainfall rasters not found.")
else:
    for path in sorted(rain_files):
        log(f"\n--- {path.name} ---")

        with rasterio.open(path) as src:
            log(f"Number of bands: {src.count}")
            log(f"Dimensions: {src.width} x {src.height}")
            log(f"CRS: {src.crs}")
            log(f"NoData: {src.nodata}")

            log("\nDataset metadata:")
            log(str(src.tags()))

            for band in range(1, src.count + 1):
                log(f"\nBand {band} metadata:")
                log(str(src.tags(band)))

                data = src.read(band, masked=True)
                valid = data.compressed()

                if valid.size == 0:
                    log("No valid pixels.")
                    continue

                zero_count = np.count_nonzero(valid == 0)

                log(f"Minimum: {valid.min():.6f}")
                log(f"Maximum: {valid.max():.6f}")
                log(f"Mean: {valid.mean():.6f}")
                log(f"Standard deviation: {valid.std():.6f}")
                log(f"Zero-valued valid pixels: {zero_count}")
                log(f"Total valid pixels: {valid.size}")

                if np.all(valid == 0):
                    log("WARNING: ENTIRE BAND IS ZERO.")
                else:
                    log("Band contains non-zero observations.")

# ------------------------------------------------------------
# 4. FINAL NOTES
# ------------------------------------------------------------

log("\n\n4. INVESTIGATION SUMMARY")

log(
    "The mask investigation distinguishes zero-valued pixels "
    "from pixels actually marked invalid by the raster."
)

log(
    "The rainfall investigation checks metadata and valid pixel "
    "values. Exact dates and chronological order still require "
    "source acquisition records if they are not stored in metadata."
)

log("\n" + "=" * 65)
log("INVESTIGATION COMPLETED")
log("=" * 65)

output = PROJECT / "stage8" / "raster_metadata_investigation.txt"

output.write_text("\n".join(report), encoding="utf-8")

log(f"\nReport saved to: {output}")
