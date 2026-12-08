
import os
import sys
import csv
from pathlib import Path

import torch

import train_improved_model as training


# =========================================================
# PATHS
# =========================================================

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = training.PROJECT_DIR
MODEL_DIR = training.MODEL_DIR

CHECKPOINT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

OUTPUT_FILE = REPORT_DIR / "validation_model_comparison.csv"

DEVICE = training.DEVICE
THRESHOLD = 0.50


# =========================================================
# LOAD DATA
# =========================================================

def load_validation_data():

    os.chdir(PROJECT_DIR)
    sys.path.insert(0, str(PROJECT_DIR))

    from pre_flood_dataset import get_dataloaders

    _, val_loader, _ = get_dataloaders(batch_size=4)

    return val_loader


# =========================================================
# LOAD MODEL CHECKPOINT
# =========================================================

def load_model(checkpoint_path):

    model = training.create_model()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    return model


# =========================================================
# EVALUATION
# =========================================================

def evaluate(model, val_loader):

    all_logits = []
    all_masks = []

    with torch.no_grad():

        for batch in val_loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            outputs = model(sar, dem, rainfall)

            all_logits.append(outputs["logits"].cpu())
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
# MAIN
# =========================================================

def main():

    print("STAGE 9 VALIDATION MODEL COMPARISON")
    print("Device:", DEVICE)
    print("Threshold:", THRESHOLD)

    val_loader = load_validation_data()

    print("Validation events:", len(val_loader.dataset))
    print("Reserved test data will not be used.")

    experiments = {
        "original_frozen": MODEL_DIR / "best_flood_model.pth",
        "combined_bce_dice": CHECKPOINT_DIR / "combined_bce_dice_best.pth",
        "weighted_bce": CHECKPOINT_DIR / "weighted_bce_best.pth",
        "dice": CHECKPOINT_DIR / "dice_best.pth",
        "combined_weighted_bce_dice": (
            CHECKPOINT_DIR / "combined_weighted_bce_dice_best.pth"
        )
    }

    results = []

    for name, checkpoint_path in experiments.items():

        print("\nEvaluating:", name)

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        model = load_model(checkpoint_path)

        metrics = evaluate(model, val_loader)

        result = {
            "model": name,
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

    with open(OUTPUT_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCOMPARISON COMPLETED")
    print("Results saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
