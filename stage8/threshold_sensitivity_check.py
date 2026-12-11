
import numpy as np
import rasterio

# Load saved probability map
probabilities = np.load(
    r"stage7\stage7_prediction_maps\kosi_predicted_probabilities.npy"
)

# Load three-class reference mask
with rasterio.open(
    r"Kosi_June2020_Reference_Mask_3Class_fixed.tif"
) as src:
    reference = src.read(1)[:330, :330]

# Exclude unknown pixels
valid = reference != 255
actual = reference[valid]
probs = probabilities[valid]

print("\nTHRESHOLD SENSITIVITY ANALYSIS")
print("=" * 75)
print("Threshold | TP | FP | FN | Precision | Recall | Dice | IoU")
print("-" * 75)

for threshold in [0.50, 0.55, 0.60, 0.65, 0.70,
                  0.75, 0.80, 0.85, 0.90, 0.95]:

    predicted = probs >= threshold

    tp = np.sum((actual == 1) & predicted)
    fp = np.sum((actual == 0) & predicted)
    fn = np.sum((actual == 1) & (~predicted))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0

    print(
        f"{threshold:8.2f} | {tp:2d} | {fp:3d} | {fn:2d} | "
        f"{precision:.4f} | {recall:.4f} | {dice:.4f} | {iou:.4f}"
    )

print("=" * 75)
print("Original frozen threshold: 0.50")
print("Original model and prediction files were not modified.")
