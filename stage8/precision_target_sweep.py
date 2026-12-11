from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

root = Path(__file__).resolve().parent.parent

prob = np.load(
    root / "stage7" / "stage7_prediction_maps"
    / "kosi_predicted_probabilities.npy"
).astype(np.float64)

with rasterio.open(
    root / "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
) as src:
    mask = src.read(1)[:330, :330]

valid = mask != 255
actual = mask[valid] == 1
scores = prob[valid]

rows = []

for threshold in np.unique(scores):
    predicted = scores >= threshold

    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    rows.append({
        "threshold": threshold,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision,
        "recall": recall,
        "F1": f1
    })

df = pd.DataFrame(rows)
out = Path(__file__).resolve().parent / "precision_target_sweep.csv"
df.to_csv(out, index=False)

best = df.loc[df["precision"].idxmax()]
eligible = df[df["precision"] >= 0.80]

print("\n===== KOSI PRECISION TARGET EXPERIMENT =====")
print("Valid pixels:", len(scores))
print("Flood candidates:", int(actual.sum()))
print("Non-flood candidates:", int((~actual).sum()))

print("\nHIGHEST PRECISION")
print(best.to_string())

print("\n80% PRECISION TARGET")
if len(eligible):
    best_recall = eligible.loc[eligible["recall"].idxmax()]
    print("TARGET ACHIEVED by threshold adjustment.")
    print(best_recall.to_string())
else:
    print("No tested threshold achieved 80% precision.")
    print("Threshold adjustment alone did not reach the target.")

print("\nBEST F1 THRESHOLD")
print(df.loc[df["F1"].idxmax()].to_string())

print("\nSaved:", out)
print("Reference labels: SAR/JRC-derived candidates.")
