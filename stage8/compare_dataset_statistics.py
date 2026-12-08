
from pathlib import Path
import json
import numpy as np
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
STAGE7_DIR = PROJECT_DIR / "stage7" / "processed"
FROZEN_DIR = PROJECT_DIR / "frozen_model"
OUTPUT_DIR = Path(__file__).resolve().parent

OUTPUT_DIR.mkdir(exist_ok=True)


def find_file(pattern):
    matches = list(PROJECT_DIR.glob(pattern))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {pattern} in {PROJECT_DIR}"
        )

    return matches[0]


def calculate_stats(values):
    values = np.asarray(values, dtype=np.float64).ravel()

    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return {
            "count": 0,
            "minimum": np.nan,
            "maximum": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "nan_count": int(np.isnan(values).sum()),
            "inf_count": int(np.isinf(values).sum())
        }

    return {
        "count": int(finite.size),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "nan_count": int(np.isnan(values).sum()),
        "inf_count": int(np.isinf(values).sum())
    }


results = []


def add_result(dataset, modality, representation, values):
    stats = calculate_stats(values)

    results.append({
        "Dataset": dataset,
        "Modality": modality,
        "Representation": representation,
        **stats
    })


# --------------------------------------------------
# 1. LOAD FROZEN ASSAM NORMALIZATION STATISTICS
# --------------------------------------------------

stats_path = FROZEN_DIR / "normalization_stats.json"

with open(stats_path, "r") as file:
    normalization = json.load(file)

print("\nFrozen Assam normalization statistics loaded.")


# --------------------------------------------------
# 2. LOAD ASSAM TRAINING DATA
# --------------------------------------------------

dem_file = find_file("synthetic_assam_dem*.csv")
sar_file = find_file("synthetic_assam_sar_dataset_10x10*.csv")
rain_file = find_file("synthetic_assam_rainfall_june*.csv")

assam_dem = pd.read_csv(dem_file)
assam_sar = pd.read_csv(sar_file)
assam_rain = pd.read_csv(rain_file)

print("\nAssam datasets loaded:")
print("DEM:", dem_file.name)
print("SAR:", sar_file.name)
print("Rainfall:", rain_file.name)

add_result(
    "Assam Training",
    "DEM",
    "Original CSV values",
    assam_dem["Elevation_m"].to_numpy()
)

add_result(
    "Assam Training",
    "SAR",
    "Original CSV values",
    assam_sar["SAR_VV_dB"].to_numpy()
)

add_result(
    "Assam Training",
    "Rainfall",
    "Original CSV values",
    assam_rain["Rainfall_mm"].to_numpy()
)


# --------------------------------------------------
# 3. LOAD KOSI PROCESSED ARRAYS
# --------------------------------------------------

kosi_sar = np.load(STAGE7_DIR / "kosi_sar_patches.npy")
kosi_dem = np.load(STAGE7_DIR / "kosi_dem_patches.npy")
kosi_rain = np.load(STAGE7_DIR / "kosi_rain_patches.npy")
kosi_mask = np.load(STAGE7_DIR / "kosi_mask_patches.npy")

print("\nKosi arrays loaded successfully.")


# --------------------------------------------------
# 4. KOSI PATCH STATISTICS
# --------------------------------------------------

add_result(
    "Kosi Evaluation",
    "SAR",
    "Stored processed values",
    kosi_sar
)

add_result(
    "Kosi Evaluation",
    "DEM",
    "Stored processed values",
    kosi_dem
)

add_result(
    "Kosi Evaluation",
    "Rainfall",
    "Stored processed values",
    kosi_rain
)


# --------------------------------------------------
# 5. PROVISIONAL INVERSE NORMALIZATION
# --------------------------------------------------

# This assumes the Kosi arrays were normalized using
# the frozen Assam training mean and standard deviation.
# We must verify this against the actual preprocessing code.

for modality, array in [
    ("SAR", kosi_sar),
    ("DEM", kosi_dem),
    ("Rainfall", kosi_rain)
]:

    mean = normalization[modality.lower()]["mean"]
    std = normalization[modality.lower()]["std"]

    reconstructed = array * std + mean

    add_result(
        "Kosi Evaluation",
        modality,
        "Provisional inverse-normalized values",
        reconstructed
    )


# --------------------------------------------------
# 6. FLOOD MASK STATISTICS
# --------------------------------------------------

mask_values = np.asarray(kosi_mask).ravel()
valid_mask = mask_values[np.isfinite(mask_values)]

flood_pixels = int(np.sum(valid_mask == 1))
non_flood_pixels = int(np.sum(valid_mask == 0))
total_pixels = flood_pixels + non_flood_pixels

flood_percentage = (
    flood_pixels / total_pixels * 100
    if total_pixels > 0 else 0
)

print("\nKOSI FLOOD MASK")
print("Flood pixels:", flood_pixels)
print("Non-flood pixels:", non_flood_pixels)
print("Flood prevalence:", round(flood_percentage, 4), "%")


# --------------------------------------------------
# 7. SAVE COMPARISON CSV
# --------------------------------------------------

comparison = pd.DataFrame(results)

output_file = OUTPUT_DIR / "dataset_comparison.csv"

comparison.to_csv(output_file, index=False)

print("\n======================================")
print("DATASET COMPARISON COMPLETED")
print("======================================")

print(comparison.to_string(index=False))

print("\nCSV saved at:")
print(output_file)

print("\nImportant:")
print(
    "Kosi inverse-normalized values are provisional. "
    "Verify the preprocessing code before using them "
    "as final raw-scale comparisons."
)
