
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path
from matplotlib.colors import ListedColormap

PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "assam-flood-prediction-verified"

probability_path = (
    BASE / "stage7" / "stage7_prediction_maps" /
    "kosi_predicted_probabilities.npy"
)

reference_path = (
    BASE / "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
)

output_path = (
    PROJECT / "person1_kosi_data" / "figures" /
    "kosi_reference_prediction_comparison.png"
)

probabilities = np.squeeze(np.load(probability_path))

with rasterio.open(reference_path) as src:
    reference = src.read(1)[:330, :330]

predicted = probabilities >= 0.5

# 0 = reference non-flood
# 1 = reference flood
# 255 = unknown / NoData
reference_display = np.ma.masked_where(
    reference == 255, reference
)

# Create three side-by-side maps
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

axes[0].imshow(
    reference_display,
    cmap=ListedColormap(["lightgray", "blue"]),
    vmin=0, vmax=1
)
axes[0].set_title("Kosi Reference Mask")

axes[1].imshow(probabilities, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title("Model Flood Probability")

axes[2].imshow(
    predicted,
    cmap=ListedColormap(["lightgray", "red"]),
    vmin=0, vmax=1
)
axes[2].set_title("Model Prediction (Threshold 0.5)")

for ax in axes:
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Comparison map saved successfully:")
print(output_path)

