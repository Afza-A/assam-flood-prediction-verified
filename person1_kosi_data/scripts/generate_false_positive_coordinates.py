
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path

# Project root
PROJECT = Path(__file__).resolve().parents[2]

# Input files
probability_path = (
    PROJECT / "assam-flood-prediction-verified" /
    "stage7" / "stage7_prediction_maps" /
    "kosi_predicted_probabilities.npy"
)

reference_path = (
    PROJECT / "assam-flood-prediction-verified" /
    "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
)

# Output file
output_path = (
    PROJECT / "person1_kosi_data" /
    "outputs" / "false_positive_coordinates.csv"
)

# Load prediction probabilities
probabilities = np.load(probability_path)

# Remove singleton dimensions if present
probabilities = np.squeeze(probabilities)

# Load corrected reference mask
with rasterio.open(reference_path) as src:
    reference = src.read(1)[:330, :330]

# Check dimensions
if probabilities.shape != reference.shape:
    raise ValueError(
        f"Shape mismatch: predictions {probabilities.shape}, "
        f"reference {reference.shape}"
    )

# Identify candidate false positives at threshold 0.5
rows, columns = np.where(
    (reference == 0) & (probabilities >= 0.5)
)

# Save coordinates and probabilities
df = pd.DataFrame({
    "row": rows,
    "column": columns,
    "probability": probabilities[rows, columns]
})

df.to_csv(output_path, index=False)

print("FALSE-POSITIVE ANALYSIS")
print("=======================")
print("False-positive candidates:", len(df))
print("Saved file:", output_path)
print("\nFirst 10 results:")
print(df.head(10).to_string(index=False))
