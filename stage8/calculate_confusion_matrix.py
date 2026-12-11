
import os
import glob
import numpy as np
import rasterio
import pandas as pd

# ==========================================================
# STAGE 8 - CONFUSION MATRIX INVESTIGATION
# ==========================================================

CROP = 330

# Use the same threshold as the frozen model evaluation.
# Change this if your project uses a different saved threshold.
THRESHOLD = 0.5

OUTPUT_DIR = "stage8"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def find_reference_mask():
    matches = glob.glob(
        "**/Reference_Mask_bihar_Kosi region.tif",
        recursive=True
    )

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one reference mask, found {len(matches)}:\n"
            + "\n".join(matches)
        )

    return matches[0]


def convert_prediction_shape(pred):
    pred = np.asarray(pred)

    # Convert Stage 7 patch format into a 330 x 330 map.
    if pred.shape == (1089, 1, 10, 10):
        pred = pred[:, 0, :, :]
        pred = pred.reshape(33, 33, 10, 10)
        pred = pred.transpose(0, 2, 1, 3)
        pred = pred.reshape(330, 330)

    elif pred.shape == (1089, 100):
        pred = pred.reshape(1089, 10, 10)
        pred = pred.reshape(33, 33, 10, 10)
        pred = pred.transpose(0, 2, 1, 3)
        pred = pred.reshape(330, 330)

    elif pred.shape == (108900,):
        pred = pred.reshape(330, 330)

    if pred.shape != (330, 330):
        raise ValueError(
            f"Prediction shape must be 330x330. Got {pred.shape}"
        )

    return pred


print("=" * 65)
print("STAGE 8 - CONFUSION MATRIX INVESTIGATION")
print("=" * 65)

# ----------------------------------------------------------
# 1. Locate prediction file
# ----------------------------------------------------------

prediction_path = input(
    "\nEnter the path to your saved Kosi prediction .npy file: "
).strip().strip('"')

if not os.path.isfile(prediction_path):
    raise FileNotFoundError(
        f"Prediction file not found: {prediction_path}"
    )

prediction = np.load(prediction_path)
prediction = convert_prediction_shape(prediction)

# Convert probability predictions to binary predictions.
unique_values = np.unique(prediction)

if np.all(np.isin(unique_values, [0, 1])):
    predicted_mask = prediction.astype(np.uint8)
else:
    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains NaN or infinite values.")

    if prediction.min() < 0 or prediction.max() > 1:
        raise ValueError(
            "Predictions are not probabilities. "
            "Apply sigmoid to model logits before thresholding."
        )

    predicted_mask = (
        prediction >= THRESHOLD
    ).astype(np.uint8)

# ----------------------------------------------------------
# 2. Load original reference mask and validity information
# ----------------------------------------------------------

mask_path = find_reference_mask()

with rasterio.open(mask_path) as src:
    actual_mask = src.read(1)[:CROP, :CROP]
    validity_mask = src.read_masks(1)[:CROP, :CROP] > 0

# ----------------------------------------------------------
# 3. Identify valid reference observations
# ----------------------------------------------------------

valid = validity_mask

actual = actual_mask[valid].astype(np.uint8)
predicted = predicted_mask[valid].astype(np.uint8)

if not np.all(np.isin(actual, [0, 1])):
    raise ValueError("Unexpected reference mask labels.")

if not np.all(np.isin(predicted, [0, 1])):
    raise ValueError("Predictions must be binary.")

# ----------------------------------------------------------
# 4. Calculate available confusion matrix values
# ----------------------------------------------------------

TP = int(np.sum((actual == 1) & (predicted == 1)))
FN = int(np.sum((actual == 1) & (predicted == 0)))

TN = None
FP = None

actual_flood = int(np.sum(actual == 1))
actual_non_flood = int(np.sum(actual == 0))

print("\nCONFUSION MATRIX RESULTS")
print("-" * 45)

print("Valid reference pixels:", len(actual))
print("Actual flood pixels:", actual_flood)
print("Actual non-flood pixels:", actual_non_flood)

print("\nTP (True Positive):", TP)
print("FN (False Negative):", FN)

if actual_non_flood > 0:
    TN = int(np.sum((actual == 0) & (predicted == 0)))
    FP = int(np.sum((actual == 0) & (predicted == 1)))

    print("TN (True Negative):", TN)
    print("FP (False Positive):", FP)
else:
    print("TN (True Negative): NOT ESTIMABLE")
    print("FP (False Positive): NOT ESTIMABLE")
    print("\nReason: No valid non-flood reference labels exist.")

# ----------------------------------------------------------
# 5. Save results
# ----------------------------------------------------------

results = pd.DataFrame([{
    "Valid_Pixels": len(actual),
    "Actual_Flood": actual_flood,
    "Actual_Non_Flood": actual_non_flood,
    "TP": TP,
    "FN": FN,
    "TN": TN,
    "FP": FP,
    "Threshold": THRESHOLD
}])

output_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix_results.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

print("\n" + "=" * 65)
print("CONFUSION MATRIX INVESTIGATION COMPLETED")
print("=" * 65)
