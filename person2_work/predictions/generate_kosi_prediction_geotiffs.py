
from pathlib import Path
import json
import numpy as np
import rasterio
from rasterio.transform import array_bounds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "person2_work" / "predictions"
OUT.mkdir(parents=True, exist_ok=True)

# Existing predictions: no model inference or retraining.
probability = np.load(
    ROOT / "kosi_predicted_probabilities.npy"
).astype(np.float32)

binary = np.load(
    ROOT / "kosi_predicted_binary_mask.npy"
).astype(np.uint8)

# Verify prediction arrays.
if probability.shape != (330, 330):
    raise ValueError(f"Unexpected probability shape: {probability.shape}")

if binary.shape != (330, 330):
    raise ValueError(f"Unexpected binary shape: {binary.shape}")

if not np.isfinite(probability).all():
    raise ValueError("Probability array contains NaN or Inf.")

expected_binary = (probability >= 0.5).astype(np.uint8)

if not np.array_equal(binary, expected_binary):
    raise ValueError("Binary mask does not match threshold 0.5.")

if not np.isin(binary, [0, 1]).all():
    raise ValueError("Binary mask contains values other than 0 and 1.")

# Use the original SAR raster as the spatial reference.
reference_path = ROOT / "SAR_Pre-flood_bihar_Kosi region.tif"
dem_path = ROOT / "DEM_bihar_Kosi region.tif"

with rasterio.open(reference_path) as sar:
    with rasterio.open(dem_path) as dem:

        if sar.crs != dem.crs:
            raise ValueError("SAR and DEM CRS differ.")

        if sar.transform != dem.transform:
            raise ValueError("SAR and DEM transforms differ.")

        if sar.shape != (333, 333):
            raise ValueError("Unexpected SAR dimensions.")

        if dem.shape != (333, 333):
            raise ValueError("Unexpected DEM dimensions.")

        transform = sar.transform
        crs = sar.crs

# The arrays represent the top-left 330 x 330 crop.
height, width = probability.shape
bounds = array_bounds(height, width, transform)

profile = {
    "driver": "GTiff",
    "height": height,
    "width": width,
    "count": 1,
    "crs": crs,
    "transform": transform,
    "compress": "deflate",
    "tiled": True,
}

outputs = [
    {
        "name": "kosi_flood_probability.tif",
        "data": probability,
        "dtype": "float32",
        "description": "Predicted flood probability",
        "tags": {
            "product": "Flood probability",
            "threshold": "0.5",
            "model": "Frozen Assam multimodal model",
        },
    },
    {
        "name": "kosi_flood_prediction_binary.tif",
        "data": binary,
        "dtype": "uint8",
        "description": "Binary flood prediction",
        "tags": {
            "product": "Binary flood prediction",
            "threshold": "0.5",
            "class_0": "Not predicted as flood",
            "class_1": "Predicted as flood",
            "model": "Frozen Assam multimodal model",
        },
    },
]

for item in outputs:
    path = OUT / item["name"]

    output_profile = profile.copy()
    output_profile["dtype"] = item["dtype"]

    with rasterio.open(path, "w", **output_profile) as dst:
        dst.write(item["data"], 1)
        dst.set_band_description(1, item["description"])
        dst.update_tags(**item["tags"])

    # Reopen and verify the written GeoTIFF.
    with rasterio.open(path) as check:
        saved = check.read(1)

        if check.shape != (330, 330):
            raise ValueError(f"Incorrect output dimensions: {path}")

        if check.crs != crs or check.transform != transform:
            raise ValueError(f"Georeferencing mismatch: {path}")

        if not np.array_equal(saved, item["data"]):
            raise ValueError(f"Output values differ: {path}")

    print("\nCreated and verified:", path.name)
    print("Shape:", (height, width))
    print("CRS:", crs)
    print("Bounds:", bounds)
    print("Data type:", item["dtype"])

# Create a separate metadata report.
metadata = {
    "study_area": "Kosi River Basin, Bihar, India",
    "event": "June 2020",
    "product": "Frozen-model direct-transfer prediction",
    "model_checkpoint": "frozen_model/best_flood_model.pth",
    "threshold": 0.5,
    "source_reference_raster": reference_path.name,
    "crop": "Top-left 330 x 330 pixels from 333 x 333 source grid",
    "width": width,
    "height": height,
    "crs": str(crs),
    "transform": list(transform),
    "bounds": list(bounds),
    "resolution": [transform.a, abs(transform.e)],
    "probability": {
        "minimum": float(probability.min()),
        "maximum": float(probability.max()),
        "mean": float(probability.mean()),
    },
    "binary_prediction": {
        "flood_pixels": int(binary.sum()),
        "non_flood_pixels": int(binary.size - binary.sum()),
        "flood_percentage": float(binary.mean() * 100),
    },
    "ground_truth_note": (
        "Predictions are not independently verified flood boundaries."
    ),
}

metadata_path = OUT / "kosi_prediction_metadata.json"

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4, allow_nan=False)

print("\nMetadata created:", metadata_path.name)
print("\nAll prediction GeoTIFFs verified successfully.")
