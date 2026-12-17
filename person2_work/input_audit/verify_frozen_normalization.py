
from pathlib import Path
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[2]

with open(ROOT / "frozen_model" / "normalization_stats.json") as f:
    stats = json.load(f)

files = {
    "SAR": "kosi_sar_patches.npy",
    "DEM": "kosi_dem_patches.npy",
    "Rainfall": "kosi_rain_patches.npy",
}

for name, filename in files.items():
    data = np.load(ROOT / filename).astype(np.float64)

    mean = stats[name.lower()]["mean"]
    std = stats[name.lower()]["std"]

    reconstructed = data * std + mean

    print(f"\n--- {name}: reconstructed values ---")
    print("Mean:", reconstructed.mean())
    print("Std:", reconstructed.std())
    print("Minimum:", reconstructed.min())
    print("Maximum:", reconstructed.max())

    if name == "Rainfall":
        print("\nRainfall statistics by day:")
        for day in range(10):
            values = reconstructed[:, :, day, :]
            print(
                f"Day {day + 1}: "
                f"mean={values.mean():.4f}, "
                f"std={values.std():.4f}, "
                f"min={values.min():.4f}, "
                f"max={values.max():.4f}"
            )
