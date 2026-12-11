
import os
import numpy as np
import rasterio
import pandas as pd

# ==========================================================
# STAGE 8 - THREE-CLASS REFERENCE CONFUSION MATRIX
# ==========================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MASK_PATH = os.path.join(
    ROOT, "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
)

PRED_PATH = os.path.join(
    ROOT, "stage7", "stage7_prediction_maps",
    "kosi_predicted_binary_mask.npy"
)

OUTPUT_DIR = os.path.join(ROOT, "stage8")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CROP = 330
NODATA = 255


# ----------------------------------------------------------
# 1. LOAD PREDICTIONS
# ----------------------------------------------------------

prediction = np.load(PRED_PATH)

if prediction.shape == (1089, 1, 10, 10):
    prediction = prediction[:, 0]
    prediction = prediction.reshape(33, 33, 10, 10)
    prediction = prediction.transpose(0, 2, 1, 3)
    prediction = prediction.reshape(330, 330)

elif prediction.shape == (1089, 100):
    prediction = prediction.reshape(1089, 10, 10)
    prediction = prediction.reshape(33, 33, 10, 10)
    prediction = prediction.transpose(0, 2, 1, 3)
    prediction = prediction.reshape(330, 330)

elif prediction.shape == (108900,):
    prediction = prediction.reshape(330, 330)

if prediction.shape != (330, 330):
    raise ValueError(
        f"Unexpected prediction shape: {prediction.shape}"
    )

if not np.all(np.isin(np.unique(prediction), [0, 1])):
    raise ValueError(
        "Prediction file must contain binary values 0 and 1."
    )

prediction = prediction.astype(np.uint8)


# ----------------------------------------------------------
# 2. LOAD CORRECTED REFERENCE MASK
# ----------------------------------------------------------

with rasterio.open(MASK_PATH) as src:

    if src.crs.to_string() != "EPSG:32645":
        raise ValueError("Unexpected reference CRS.")

    if src.width < CROP or src.height < CROP:
        raise ValueError("Reference raster is smaller than 330x330.")

    actual = src.read(1)[:CROP, :CROP]

    if src.nodata != NODATA:
        raise ValueError(
            f"Expected NoData 255, found {src.nodata}"
        )


# ----------------------------------------------------------
# 3. EXCLUDE UNKNOWN PIXELS
# ----------------------------------------------------------

valid = actual != NODATA

actual_valid = actual[valid]
predicted_valid = prediction[valid]

if not np.all(np.isin(np.unique(actual_valid), [0, 1])):
    raise ValueError("Unexpected reference labels.")

if len(actual_valid) != len(predicted_valid):
    raise ValueError("Reference and prediction pixel counts differ.")


# ----------------------------------------------------------
# 4. CALCULATE CONFUSION MATRIX
# ----------------------------------------------------------

TP = int(np.sum((actual_valid == 1) & (predicted_valid == 1)))
TN = int(np.sum((actual_valid == 0) & (predicted_valid == 0)))
FP = int(np.sum((actual_valid == 0) & (predicted_valid == 1)))
FN = int(np.sum((actual_valid == 1) & (predicted_valid == 0)))

total = len(actual_valid)

accuracy = (TP + TN) / total if total else None

precision = (
    TP / (TP + FP) if (TP + FP) else None
)

recall = (
    TP / (TP + FN) if (TP + FN) else None
)

specificity = (
    TN / (TN + FP) if (TN + FP) else None
)

dice = (
    2 * TP / (2 * TP + FP + FN)
    if (2 * TP + FP + FN) else None
)

iou = (
    TP / (TP + FP + FN)
    if (TP + FP + FN) else None
)


# ----------------------------------------------------------
# 5. DISPLAY RESULTS
# ----------------------------------------------------------

print("\nTHREE-CLASS REFERENCE EVALUATION")
print("=" * 55)

print("Valid reference pixels:", total)
print("Reference flood candidates:", int(np.sum(actual_valid == 1)))
print("Reference non-flood candidates:", int(np.sum(actual_valid == 0)))
print("Excluded NoData pixels:", int(np.sum(actual == NODATA)))

print("\nCONFUSION MATRIX")
print("-" * 40)

print("TP:", TP)
print("TN:", TN)
print("FP:", FP)
print("FN:", FN)

print("\nMETRICS")
print("-" * 40)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Specificity:", specificity)
print("Dice:", dice)
print("IoU:", iou)


# ----------------------------------------------------------
# 6. SAVE RESULTS
# ----------------------------------------------------------

results = pd.DataFrame([{
    "Valid_Pixels": total,
    "Reference_Flood_Candidates": int(np.sum(actual_valid == 1)),
    "Reference_NonFlood_Candidates": int(np.sum(actual_valid == 0)),
    "Excluded_NoData": int(np.sum(actual == NODATA)),
    "TP": TP,
    "TN": TN,
    "FP": FP,
    "FN": FN,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "Specificity": specificity,
    "Dice": dice,
    "IoU": iou,
    "Reference_Type": "SAR_JRC_derived_candidate_labels"
}])

output_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix_3class_results.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("=" * 55)
