
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path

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
    "kosi_false_positive_map.png"
)

probabilities = np.squeeze(np.load(probability_path))

with rasterio.open(reference_path) as src:
    reference = src.read(1)[:330, :330]

false_positives = (reference == 0) & (probabilities >= 0.5)

plt.figure(figsize=(10, 8))
plt.imshow(false_positives, interpolation="nearest")
plt.title("Kosi False-Positive Candidates (Threshold 0.5)")
plt.xlabel("Column")
plt.ylabel("Row")
plt.colorbar(label="False-positive candidate")
plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.close()

print("False-positive map saved successfully:")
print(output_path)
print("Number of pixels:", int(false_positives.sum()))
