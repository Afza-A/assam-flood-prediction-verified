import os
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# =========================================================
# 1. PATHS
# =========================================================

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

REPORT_DIR = STAGE9_DIR / "reports"

ORIGINAL_STATS_FILE = PROJECT_DIR / "normalization_stats.json"

TRAINING_STATS_FILE = (
    REPORT_DIR / "training_normalization_stats.json"
)

sys.path.insert(0, str(PROJECT_DIR))


# =========================================================
# 2. LOAD STATISTICS
# =========================================================

def load_statistics():

    with open(ORIGINAL_STATS_FILE, "r") as file:
        original_stats = json.load(file)

    with open(TRAINING_STATS_FILE, "r") as file:
        training_stats = json.load(file)

    return original_stats, training_stats


# =========================================================
# 3. NORMALIZATION DATASET
# =========================================================

class NormalizationDataset(Dataset):

    def __init__(self, split="train", method="original_assam"):


        
        os.chdir(PROJECT_DIR)
        from pre_flood_dataset import AssamFloodDataset
        if method not in [
            "original_assam",
            "training_set_zscore",
            "minmax"
        ]:
            raise ValueError("Unknown normalization method.")

        self.dataset = AssamFloodDataset(split)

        self.method = method

        self.original_stats, self.training_stats = (
            load_statistics()
        )

        print("\nNORMALIZATION WRAPPER")
        print("Split:", split)
        print("Method:", method)
        print("Events:", len(self.dataset))

    def __len__(self):
        return len(self.dataset)

    # -----------------------------------------------------
    # Reverse original Z-score normalization
    # -----------------------------------------------------

    def recover_raw(self, values, modality):

        original_mean = self.original_stats[modality]["mean"]
        original_std = self.original_stats[modality]["std"]

        return (
            values * original_std + original_mean
        )

    # -----------------------------------------------------
    # Apply selected normalization
    # -----------------------------------------------------

    def normalize(self, values, modality):

        if self.method == "original_assam":

            stats = self.original_stats[modality]

            return (
                values - stats["mean"]
            ) / stats["std"]

        if self.method == "training_set_zscore":

            stats = self.training_stats[modality]

            return (
                values - stats["mean"]
            ) / stats["std"]

        if self.method == "minmax":

            stats = self.training_stats[modality]

            return (
                (values - stats["min"])
                / (stats["max"] - stats["min"])
            )

        raise ValueError("Unsupported normalization method.")

    # -----------------------------------------------------
    # Retrieve and transform one sample
    # -----------------------------------------------------

    def __getitem__(self, index):

        sample = self.dataset[index]

        for modality in ["sar", "dem", "rainfall"]:

            original_values = sample[modality].clone()

            raw_values = self.recover_raw(
                original_values,
                modality
            )

            normalized_values = self.normalize(
                raw_values,
                modality
            )

            sample[modality] = normalized_values.float()

            if self.method == "original_assam":
                max_difference = (
                    sample[modality] - original_values
                ).abs().max().item()

                if max_difference > 0.0001:
                    print(
                        f"WARNING: {modality} difference = "
                        f"{max_difference}"
                    )

        return sample



# =========================================================
# 4. BASIC EXECUTION TEST
# =========================================================

if __name__ == "__main__":

    from torch.utils.data import DataLoader

    methods = [
        "original_assam",
        "training_set_zscore",
        "minmax"
    ]

    for method in methods:

        dataset = NormalizationDataset(
            split="train",
            method=method
        )

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0
        )

        batch = next(iter(loader))

        print("\nMETHOD:", method)

        for modality in ["sar", "dem", "rainfall"]:

            values = batch[modality]

            print(
                modality,
                "shape:", tuple(values.shape),
                "mean:", round(values.mean().item(), 5),
                "std:", round(values.std().item(), 5),
                "finite:", torch.isfinite(values).all().item()
            )

    print("\nNORMALIZATION WRAPPER TEST COMPLETED")

