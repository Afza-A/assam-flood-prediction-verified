
import os
import sys
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

MODEL_DIR = PROJECT_DIR / "frozen_model"

CHECKPOINT_PATH = MODEL_DIR / "best_flood_model.pth"

OUTPUT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

SEED = 42
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 0.0001
PATIENCE = 5

POSITIVE_CLASS_WEIGHT = 0.7704
DICE_WEIGHT = 0.5
BCE_WEIGHT = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 2. REPRODUCIBILITY
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# 3. MODEL IMPORTS
# =========================================================

sys.path.insert(0, str(MODEL_DIR))

from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel


def create_model():
    return MultimodalFloodModel(
        SAREncoder(),
        DEMEncoder(),
        RainfallEncoder()
    )


def load_frozen_model():
    model = create_model()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict, strict=True)

    return model


# =========================================================
# 4. LOSS FUNCTIONS
# =========================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probabilities * targets).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum()
            + targets.sum()
            + self.smooth
        )

        return 1.0 - dice


class ExperimentLoss(nn.Module):

    def __init__(self, loss_name):

        super().__init__()

        self.loss_name = loss_name

        self.bce = nn.BCEWithLogitsLoss()

        self.weighted_bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                POSITIVE_CLASS_WEIGHT
            )
        )

        self.dice = DiceLoss()

    def forward(self, logits, targets):

        if self.loss_name == "bce":
            return self.bce(logits, targets)

        if self.loss_name == "weighted_bce":
            return self.weighted_bce(logits, targets)

        if self.loss_name == "dice":
            return self.dice(logits, targets)

        if self.loss_name == "combined_bce_dice":

            return (
                BCE_WEIGHT * self.bce(logits, targets)
                + DICE_WEIGHT * self.dice(logits, targets)
            )

        if self.loss_name == "combined_weighted_bce_dice":

            return (
                BCE_WEIGHT * self.weighted_bce(logits, targets)
                + DICE_WEIGHT * self.dice(logits, targets)
            )

        raise ValueError(
            f"Unknown loss: {self.loss_name}"
        )


# =========================================================
# 5. METRICS
# =========================================================

def calculate_metrics(logits, targets, threshold=0.5):

    predictions = (
        torch.sigmoid(logits) >= threshold
    ).float()

    targets = (targets >= 0.5).float()

    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    tp = ((predictions == 1) & (targets == 1)).sum().item()
    fp = ((predictions == 1) & (targets == 0)).sum().item()
    fn = ((predictions == 0) & (targets == 1)).sum().item()
    tn = ((predictions == 0) & (targets == 0)).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return {
        "precision": precision,
        "recall": recall,
        "dice": dice,
        "iou": iou,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# =========================================================
# 6. VALIDATION
# =========================================================

def evaluate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_logits = []
    all_masks = []

    with torch.no_grad():

        for batch in loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            outputs = model(sar, dem, rainfall)
            logits = outputs["logits"]

            loss = criterion(logits, mask)

            total_loss += loss.item()

            all_logits.append(logits.cpu())
            all_masks.append(mask.cpu())

    logits = torch.cat(all_logits, dim=0)
    masks = torch.cat(all_masks, dim=0)

    metrics = calculate_metrics(logits, masks)

    metrics["loss"] = total_loss / len(loader)

    return metrics


# =========================================================
# 7. TRAINING
# =========================================================

def train_experiment(loss_name, train_loader, val_loader):

    set_seed(SEED)

    print("\nStarting experiment:", loss_name)

    model = load_frozen_model().to(DEVICE)

    criterion = ExperimentLoss(loss_name).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_dice = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    checkpoint_file = (
        OUTPUT_DIR / f"{loss_name}_best.pth"
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        training_loss = 0.0

        for batch in train_loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            optimizer.zero_grad()

            outputs = model(sar, dem, rainfall)

            logits = outputs["logits"]

            loss = criterion(logits, mask)

            loss.backward()

            optimizer.step()

            training_loss += loss.item()

        training_loss /= len(train_loader)

        validation = evaluate_model(
            model,
            val_loader,
            criterion
        )

        val_dice = validation["dice"]

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {training_loss:.4f} | "
            f"Val Loss: {validation['loss']:.4f} | "
            f"Val Dice: {val_dice:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": training_loss,
            "val_loss": validation["loss"],
            "val_dice": val_dice,
            "val_precision": validation["precision"],
            "val_recall": validation["recall"],
            "val_iou": validation["iou"]
        })

        if val_dice > best_dice:

            best_dice = val_dice
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "loss_name": loss_name,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_dice": best_dice,
                    "seed": SEED
                },
                checkpoint_file
            )

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping triggered.")
            break

    history_file = (
        REPORT_DIR / f"{loss_name}_history.csv"
    )

    with open(history_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    print("\nExperiment completed:", loss_name)
    print("Best validation Dice:", round(best_dice, 4))
    print("Best epoch:", best_epoch)
    print("Checkpoint:", checkpoint_file)

    return {
        "experiment": loss_name,
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "checkpoint": str(checkpoint_file)
    }


# =========================================================
# 8. MAIN
# =========================================================

def main():

    print("STAGE 9 MODEL TRAINING")
    print("Device:", DEVICE)
    print("Project:", PROJECT_DIR)
    print("Output:", OUTPUT_DIR)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    os.chdir(PROJECT_DIR)

    from pre_flood_dataset import get_dataloaders

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=BATCH_SIZE
    )

    print("\nTraining events:", len(train_loader.dataset))
    print("Validation events:", len(val_loader.dataset))
    print("Test loader is intentionally not used.")

    experiment_names = [
        "combined_bce_dice",
        "weighted_bce",
        "dice",
        "combined_weighted_bce_dice"
    ]

    results = []

    for loss_name in experiment_names:

        result = train_experiment(
            loss_name,
            train_loader,
            val_loader
        )

        results.append(result)

    results_file = REPORT_DIR / "experiment_results.csv"

    with open(results_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nALL EXPERIMENTS COMPLETED")
    print("Results saved to:", results_file)


if __name__ == "__main__":
    main()
