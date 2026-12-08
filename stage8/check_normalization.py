
import os
import glob
import numpy as np
import pandas as pd
import rasterio

# ==========================================================
# PATHS
# ==========================================================

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE7 = os.path.join(PROJECT, "stage7")
STAGE8 = os.path.dirname(os.path.abspath(__file__))

CROP = 330

# Frozen Assam training normalization statistics
FROZEN = {
    "SAR": (-14.437231777777779, 4.918027288213476),
    "DEM": (70.40362333333333, 7.1289711423263755),
    "Rainfall": (11.526277866666668, 7.8513758800106075),
}

# Assam CSV column names
COLUMNS = {
    "SAR": "SAR_VV_dB",
    "DEM": "Elevation_m",
    "Rainfall": "Rainfall_mm",
}

# ==========================================================
# FIND FILES
# ==========================================================

def find_file(pattern, description):

    matches = glob.glob(
        os.path.join(PROJECT, "**", pattern),
        recursive=True
    )

    matches = [
        p for p in matches
        if ".venv" not in p
        and "venv" not in p
        and "site-packages" not in p
        and "node_modules" not in p
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"{description}: expected 1 file, found {len(matches)}\n"
            + "\n".join(matches)
        )

    return matches[0]


# ==========================================================
# STATISTICS FUNCTIONS
# ==========================================================

def clean_values(values):

    values = np.asarray(
        values,
        dtype=np.float64
    ).ravel()

    return values[np.isfinite(values)]


def calculate_statistics(values):

    values = clean_values(values)

    if values.size == 0:
        raise ValueError("No valid numeric values found.")

    return {
        "Count": int(values.size),
        "Mean": float(np.mean(values)),
        "Std": float(np.std(values)),
        "Min": float(np.min(values)),
        "Max": float(np.max(values)),
        "Median": float(np.median(values))
    }


# ==========================================================
# READ ASSAM CSV
# ==========================================================

def read_csv_values(path, column):

    df = pd.read_csv(path)

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in {path}.\n"
            f"Available columns: {list(df.columns)}"
        )

    values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    return clean_values(values)


# ==========================================================
# READ KOSI RASTERS
# ==========================================================

def read_raster_values(path):

    with rasterio.open(path) as src:

        # Read raster with its NoData mask
        data = src.read(masked=True)

    # Match the exact 330 x 330 region used by Stage 7
    data = data[..., :CROP, :CROP]

    return clean_values(data.compressed())


# ==========================================================
# MAIN ANALYSIS
# ==========================================================

print("\nSTAGE 8 NORMALIZATION ANALYSIS")
print("=" * 70)

# Locate Assam CSV files
assam_files = {

    "SAR": find_file(
        "synthetic_assam_sar_dataset_10x10.csv",
        "Assam SAR CSV"
    ),

    "DEM": find_file(
        "synthetic_assam_dem.csv",
        "Assam DEM CSV"
    ),

    "Rainfall": find_file(
        "synthetic_assam_rainfall_june.csv",
        "Assam rainfall CSV"
    )
}


# Locate Kosi original rasters
kosi_files = {

    "SAR": find_file(
        "SAR_Pre-flood*.tif",
        "Kosi pre-flood SAR"
    ),

    "DEM": find_file(
        "DEM_bihar*.tif",
        "Kosi DEM"
    ),

    "Rainfall": find_file(
        "Rainfall*1-10*.tif",
        "Kosi rainfall days 1-10"
    )
}


comparison_rows = []


for modality in ["SAR", "DEM", "Rainfall"]:

    print("\n" + "=" * 70)
    print("MODALITY:", modality)
    print("=" * 70)

    # Read Assam values
    assam_values = read_csv_values(
        assam_files[modality],
        COLUMNS[modality]
    )

    # Read Kosi values from cropped region
    kosi_values = read_raster_values(
        kosi_files[modality]
    )

    # Calculate original distributions
    assam_stats = calculate_statistics(
        assam_values
    )

    kosi_stats = calculate_statistics(
        kosi_values
    )

    # Frozen Assam normalization
    frozen_mean, frozen_std = FROZEN[modality]

    kosi_normalized = (
        kosi_values - frozen_mean
    ) / frozen_std

    normalized_stats = calculate_statistics(
        kosi_normalized
    )

    # Print Assam statistics
    print("\nASSAM CSV STATISTICS")

    for key, value in assam_stats.items():
        print(f"{key}: {value}")

    # Print Kosi statistics
    print("\nKOSI 330 x 330 RASTER STATISTICS")

    for key, value in kosi_stats.items():
        print(f"{key}: {value}")

    # Print frozen normalization
    print("\nFROZEN ASSAM NORMALIZATION")

    print("Mean:", frozen_mean)
    print("Standard deviation:", frozen_std)

    # Print normalized Kosi statistics
    print("\nKOSI AFTER FROZEN ASSAM NORMALIZATION")

    for key, value in normalized_stats.items():
        print(f"{key}: {value}")

    # Store comparison results
    comparison_rows.append({

        "Modality": modality,

        "Assam_Count": assam_stats["Count"],
        "Assam_Mean": assam_stats["Mean"],
        "Assam_Std": assam_stats["Std"],
        "Assam_Min": assam_stats["Min"],
        "Assam_Max": assam_stats["Max"],
        "Assam_Median": assam_stats["Median"],

        "Kosi_Count": kosi_stats["Count"],
        "Kosi_Mean": kosi_stats["Mean"],
        "Kosi_Std": kosi_stats["Std"],
        "Kosi_Min": kosi_stats["Min"],
        "Kosi_Max": kosi_stats["Max"],
        "Kosi_Median": kosi_stats["Median"],

        "Frozen_Mean": frozen_mean,
        "Frozen_Std": frozen_std,

        "Kosi_Normalized_Mean": normalized_stats["Mean"],
        "Kosi_Normalized_Std": normalized_stats["Std"],
        "Kosi_Normalized_Min": normalized_stats["Min"],
        "Kosi_Normalized_Max": normalized_stats["Max"],
        "Kosi_Normalized_Median": normalized_stats["Median"]
    })


# ==========================================================
# SAVE CSV
# ==========================================================

output_csv = os.path.join(
    STAGE8,
    "normalization_comparison.csv"
)

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    output_csv,
    index=False
)


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("NORMALIZATION ANALYSIS COMPLETED")
print("=" * 70)

print("\nKosi values analysed:")
print("SAR: 108,900 spatial pixels")
print("DEM: 108,900 spatial pixels")
print("Rainfall: 1,089,000 values (10 bands)")

print("\nComparison file saved:")
print(output_csv)

print("\nFrozen Assam normalization statistics were preserved.")
print("Original Stage 7 arrays were not modified.")

print("\nFINAL RESULT: SUCCESS")
print("=" * 70)
