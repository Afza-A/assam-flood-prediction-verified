
import os
import sys
import csv
from pathlib import Path

import torch

import train_improved_model as training


# =========================================================
# 1. CONFIGURATION
# =========================================================

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = training.PROJECT_DIR
CHECKPOINT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

DEVICE = training.DEVICE
THRESHOLD = 0.50

# Use the same initialization for every modality experiment.
# The original frozen model is the common starting point.
EXPERIMENTS = {
    "full_model": (True, True, True),
    "sar_dem": (True, True, False),
    "sar_rainfall": (True, False, True),
    "dem_rainfall": (False, True, True)
}


# =========================================================
# 2. LOAD VALIDATION DATA
# =========================================================

def load_validation_data():

    os.chdir(PROJECT_DIR)
    sys.path.insert(0, str(PROJECT_DIR))

    from pre_flood_dataset import get_dataloaders

    _, val_loader, _ = get_dataloaders(batch_size=4)

    return val_loader


# =========================================================
# 3. LOAD ORIGINAL FROZEN MODEL
# =========================================================

def load_original_model():

    model = training.create_model()

    checkpoint_path = (
        training.MODEL_DIR / "best_flood_model.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return model.to(DEVICE)


# =========================================================
# 4. FORWARD PASS WITH FEATURE MASKING
# =========================================================

def masked_forward(model, sar, dem, rainfall, modality_flags):

    use_sar, use_dem, use_rainfall = modality_flags

    sar_features = model.sar_encoder(sar)
    dem_features = model.dem_encoder(dem)
    rainfall_features = model.rainfall_encoder(rainfall)

    if not use_sar:
        sar_features = torch.zeros_like(sar_features)

    if not use_dem:
        dem_features = torch.zeros_like(dem_features)

    if not use_rainfall:
        rainfall_features = torch.zeros_like(rainfall_features)

    fused_features = model.fusion(
        sar_features,
        dem_features,
        rainfall_features
    )

    logits = model.decoder(fused_features)

    return logits


# =========================================================
# 5. METRIC EVALUATION
# =========================================================

def evaluate_model(model, loader, modality_flags):

    model.eval()

    all_logits = []
    all_masks = []

    with torch.no_grad():

        for batch in loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            logits = masked_forward(
                model,
                sar,
                dem,
                rainfall,
                modality_flags
            )

            all_logits.append(logits.cpu())
            all_masks.append(mask.cpu())

    logits = torch.cat(all_logits, dim=0)
    masks = torch.cat(all_masks, dim=0)

    metrics = training.calculate_metrics(
        logits,
        masks,
        threshold=THRESHOLD
    )

    return metrics


# =========================================================
# 6. MAIN
# =========================================================

def main():

    print("STAGE 9 MODALITY ABLATION")
    print("Device:", DEVICE)
    print("Threshold:", THRESHOLD)

    val_loader = load_validation_data()

    print("Validation events:", len(val_loader.dataset))
    print("Test dataset will not be used.")

    results = []

    for name, flags in EXPERIMENTS.items():

        print("\nEvaluating:", name)

        model = load_original_model()

        metrics = evaluate_model(
            model,
            val_loader,
            flags
        )

        result = {
            "experiment": name,
            "sar_used": flags[0],
            "dem_used": flags[1],
            "rainfall_used": flags[2],
            "threshold": THRESHOLD,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "accuracy": metrics["accuracy"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tn": metrics["tn"]
        }

        results.append(result)

        print(
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Dice: {metrics['dice']:.4f} | "
            f"IoU: {metrics['iou']:.4f}"
        )

        del model

    REPORT_DIR.mkdir(exist_ok=True)

    output_file = REPORT_DIR / "modality_ablation_results.csv"

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nMODALITY ABLATION COMPLETED")
    print("Results saved:", output_file)


if __name__ == "__main__":
    main()
