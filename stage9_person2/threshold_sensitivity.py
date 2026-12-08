
from pathlib import Path
import csv
import numpy as np

# Locate original project relative to this Stage 9 folder
STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

DATA_DIR = PROJECT_DIR / "stage7_kosi_inputs"
OUTPUT_FILE = STAGE9_DIR / "threshold_sensitivity_results.csv"

PROB_FILE = DATA_DIR / "kosi_predicted_probabilities.npy"
MASK_FILE = DATA_DIR / "kosi_mask_raw_330.npy"

THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)


def main():
    print("STAGE 9 - THRESHOLD SENSITIVITY")
    print("--------------------------------")

    if not PROB_FILE.exists():
        raise FileNotFoundError(PROB_FILE)

    if not MASK_FILE.exists():
        raise FileNotFoundError(MASK_FILE)

    probabilities = np.load(PROB_FILE).astype(np.float32)
    reference = np.load(MASK_FILE).astype(np.float32)

    if probabilities.shape != reference.shape:
        raise ValueError("Prediction and reference shapes do not match.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction values detected.")

    if not np.isin(reference, [0, 1]).all():
        raise ValueError("Unexpected reference-mask values.")

    # Only known positive observations are valid.
    # Zero values include NoData and must not be treated as negatives.
    valid_flood = reference == 1

    total_valid = int(valid_flood.sum())

    if total_valid == 0:
        raise ValueError("No valid flood pixels found.")

    print("Prediction shape:", probabilities.shape)
    print("Valid flood pixels:", total_valid)
    print("Thresholds:", THRESHOLDS)

    results = []

    for threshold in THRESHOLDS:
        prediction = probabilities >= threshold

        detected = int(np.sum(prediction & valid_flood))
        missed = total_valid - detected

        recall = detected / total_valid
        predicted_count = int(prediction.sum())

        results.append({
            "threshold": float(threshold),
            "valid_flood_pixels": total_valid,
            "detected_flood_pixels": detected,
            "missed_flood_pixels": missed,
            "recall_on_valid_flood": round(recall, 6),
            "predicted_flood_pixels": predicted_count,
            "predicted_grid_fraction": round(
                predicted_count / probabilities.size, 6
            ),
            "precision": "NOT_EVALUABLE",
            "false_positives": "NOT_EVALUABLE",
            "dice": "NOT_EVALUABLE",
            "iou": "NOT_EVALUABLE"
        })

        print(
            f"Threshold={threshold:.2f} | "
            f"Recall={recall:.4f} | "
            f"Detected={detected}/{total_valid} | "
            f"Predicted={predicted_count}"
        )

    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nExperiment completed.")
    print("Results saved:", OUTPUT_FILE)
    print("Precision, FP, Dice and IoU were not calculated.")


if __name__ == "__main__":
    main()
