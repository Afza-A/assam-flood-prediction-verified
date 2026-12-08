
import os
import sys
import json
from pathlib import Path

import numpy as np

# =========================================================
# 1. PATHS
# =========================================================

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

REPORT_DIR = STAGE9_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

ORIGINAL_STATS_FILE = PROJECT_DIR / "normalization_stats.json"

# =========================================================
# 2. LOAD TRAINING DATASET
# =========================================================

os.chdir(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))

from pre_flood_dataset import AssamFloodDataset

train_dataset = AssamFloodDataset("train")

# =========================================================
# 3. LOAD ORIGINAL NORMALIZATION STATISTICS
# =========================================================

with open(ORIGINAL_STATS_FILE, "r") as file:
    original_stats = json.load(file)


# =========================================================
# 4. COLLECT RAW TRAINING VALUES
# =========================================================

sar_values = []
rainfall_values = []

for index in range(len(train_dataset)):

    sample = train_dataset[index]

    # Reverse original normalization.
    sar_raw = (
        sample["sar"].numpy()
        * original_stats["sar"]["std"]
        + original_stats["sar"]["mean"]
    )

    rainfall_raw = (
        sample["rainfall"].numpy()
        * original_stats["rainfall"]["std"]
        + original_stats["rainfall"]["mean"]
    )

    sar_values.append(sar_raw.reshape(-1))
    rainfall_values.append(rainfall_raw.reshape(-1))


sar_values = np.concatenate(sar_values)
rainfall_values = np.concatenate(rainfall_values)

# DEM is static: use unique district grids only.
dem_values = []

for district, grid in train_dataset.dem_grids.items():

    dem_raw = (
        grid.reshape(-1)
    )

    dem_values.append(dem_raw)

dem_values = np.concatenate(dem_values)


# =========================================================
# 5. CALCULATE TRAINING-ONLY STATISTICS
# =========================================================

def calculate_stats(values):

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values))
    }


training_stats = {
    "sar": calculate_stats(sar_values),
    "dem": calculate_stats(dem_values),
    "rainfall": calculate_stats(rainfall_values)
}


# =========================================================
# 6. CHECK STATISTICS
# =========================================================

for name, stats in training_stats.items():

    if not np.isfinite(list(stats.values())).all():
        raise ValueError(f"Invalid statistics: {name}")

    if stats["std"] <= 0:
        raise ValueError(f"Invalid standard deviation: {name}")

    if stats["max"] <= stats["min"]:
        raise ValueError(f"Invalid range: {name}")


# =========================================================
# 7. SAVE RESULTS
# =========================================================

output_file = REPORT_DIR / "training_normalization_stats.json"

with open(output_file, "w") as file:

    json.dump(training_stats, file, indent=4)


print("\nTRAINING-ONLY NORMALIZATION STATISTICS")

for name, stats in training_stats.items():

    print(f"\n{name.upper()}")
    print("Mean:", stats["mean"])
    print("Std:", stats["std"])
    print("Min:", stats["min"])
    print("Max:", stats["max"])


print("\nStatistics saved:", output_file)
print("\nOriginal normalization file was not modified.")


