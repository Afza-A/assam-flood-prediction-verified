
from pathlib import Path
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent

# Load probability map
prob = np.load(
    ROOT / "stage7" / "stage7_prediction_maps"
    / "kosi_predicted_probabilities.npy"
).astype(np.float32)

# Load corrected three-class reference
with rasterio.open(
    ROOT / "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
) as src:
    mask = src.read(1)[:330, :330]

assert prob.shape == mask.shape
assert np.isfinite(prob).all()

# Exclude unknown pixels
valid = mask != 255

flood = valid & (mask == 1)
non_flood = valid & (mask == 0)

print("\n===== FALSE POSITIVE DIAGNOSTICS =====")
print("Total pixels:", prob.size)
print("Valid reference pixels:", valid.sum())
print("Flood candidates:", flood.sum())
print("Non-flood candidates:", non_flood.sum())
print("Excluded NoData:", (~valid).sum())


def report(name, values):
    print(f"\n{name}")

    if len(values) == 0:
        print("No valid pixels.")
        return

    print("Mean:", round(float(np.mean(values)), 4))
    print("Median:", round(float(np.median(values)), 4))
    print("Min:", round(float(np.min(values)), 4))
    print("Max:", round(float(np.max(values)), 4))
    print(
        "Percentiles:",
        np.round(np.percentile(
            values, [25, 50, 75, 90, 95, 99]
        ), 4)
    )


report("FLOOD CANDIDATE PROBABILITIES", prob[flood])
report("NON-FLOOD CANDIDATE PROBABILITIES", prob[non_flood])

print("\n===== THRESHOLD DISTRIBUTION =====")

for t in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:

    detected = prob >= t

    tp = np.sum(flood & detected)
    fp = np.sum(non_flood & detected)

    print(
        f"Threshold {t:.2f} | "
        f"TP={tp} | FP={fp} | "
        f"Flood rate among valid pixels="
        f"{np.mean(detected[valid]):.4f}"
    )

print("\nDiagnostics completed.")
print("Note: Reference labels are SAR/JRC-derived candidates.")
