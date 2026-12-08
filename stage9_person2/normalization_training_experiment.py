
import os
import sys
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

# --------------------------------------------------
# PATHS
# --------------------------------------------------

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

CHECKPOINT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

CHECKPOINT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(STAGE9_DIR))
sys.path.insert(0, str(PROJECT_DIR))

os.chdir(PROJECT_DIR)

from normalization_dataset import NormalizationDataset

from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 0.0001
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ORIGINAL_CHECKPOINT = (
    PROJECT_DIR / "frozen_model" / "best_flood_model.pth"
)

METHODS = [
    "original_assam",
    "minmax"
]

# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def create_model():

    sar_encoder = SAREncoder()
    dem_encoder = DEMEncoder()
    rainfall_encoder = RainfallEncoder()

    model = MultimodalFloodModel(
        sar_encoder,
        dem_encoder,
        rainfall_encoder
    )

    checkpoint = torch.load(
        ORIGINAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return model.to(DEVICE)


# --------------------------------------------------
# LOSS
# --------------------------------------------------

class DiceLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probabilities * targets).sum()

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            probabilities.sum() + targets.sum() + 1e-6
        )

        return 1.0 - dice


class CombinedLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):

        return (
            0.5 * self.bce(logits, targets)
            + 0.5 * self.dice(logits, targets)
        )


# --------------------------------------------------
# DATA
# --------------------------------------------------

def create_loaders(method):

    train_dataset = NormalizationDataset(
        split="train",
        method=method
    )

    val_dataset = NormalizationDataset(
        split="val",
        method=method
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(logits, targets):

    predictions = (
        torch.sigmoid(logits) >= 0.50
    ).float()

    tp = ((predictions == 1) & (targets == 1)).sum().item()
    fp = ((predictions == 1) & (targets == 0)).sum().item()
    fn = ((predictions == 0) & (targets == 1)).sum().item()
    tn = ((predictions == 0) & (targets == 0)).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + 1e-8
    )

    iou = tp / (tp + fp + fn + 1e-8)

    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return {
        "precision": precision,
        "recall": recall,
        "dice": dice,
        "iou": iou,
        "accuracy": accuracy
    }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    all_logits = []
    all_targets = []

    with torch.no_grad():

        for batch in loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            targets = batch["mask"].to(DEVICE)

            output = model(sar, dem, rainfall)

            logits = output["logits"]

            loss = criterion(logits, targets)

            total_loss += loss.item()

            all_logits.append(logits)
            all_targets.append(targets)

    all_logits = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)

    metrics = calculate_metrics(
        all_logits,
        all_targets
    )

    metrics["loss"] = total_loss / len(loader)

    return metrics


# --------------------------------------------------
# TRAIN ONE NORMALIZATION METHOD
# --------------------------------------------------

def run_experiment(method):

    print("\n" + "=" * 55)
    print("NORMALIZATION EXPERIMENT:", method)
    print("=" * 55)

    set_seed(SEED)

    train_loader, val_loader = create_loaders(method)

    model = create_model()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    criterion = CombinedLoss()

    best_dice = -1.0
    best_epoch = 0
    patience_counter = 0

    history = []

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"normalization_{method}.pth"
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        train_loss = 0.0

        for batch in train_loader:

            sar = batch["sar"].to(DEVICE)
            dem = batch["dem"].to(DEVICE)
            rainfall = batch["rainfall"].to(DEVICE)
            targets = batch["mask"].to(DEVICE)

            optimizer.zero_grad()

            output = model(sar, dem, rainfall)

            logits = output["logits"]

            loss = criterion(logits, targets)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | "
            f"Precision: {val_metrics['precision']:.4f} | "
            f"Recall: {val_metrics['recall']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics
        })

        if val_metrics["dice"] > best_dice:

            best_dice = val_metrics["dice"]
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                "method": method,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_dice": best_dice
            }, checkpoint_path)

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping.")
            break

    history_path = (
        REPORT_DIR
        / f"normalization_{method}_history.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print("\nBest epoch:", best_epoch)
    print("Best validation Dice:", round(best_dice, 4))
    print("Checkpoint:", checkpoint_path)

    return {
        "method": method,
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "checkpoint": str(checkpoint_path)
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    print("STAGE 9 NORMALIZATION TRAINING")
    print("Device:", DEVICE)
    print("Original checkpoint:", ORIGINAL_CHECKPOINT)

    if not ORIGINAL_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Original checkpoint not found: {ORIGINAL_CHECKPOINT}"
        )

    results = []

    for method in METHODS:

        result = run_experiment(method)

        results.append(result)

    results_path = (
        REPORT_DIR / "normalization_experiment_results.csv"
    )

    pd.DataFrame(results).to_csv(
        results_path,
        index=False
    )

    print("\nNORMALIZATION EXPERIMENTS COMPLETED")
    print("Results saved:", results_path)
