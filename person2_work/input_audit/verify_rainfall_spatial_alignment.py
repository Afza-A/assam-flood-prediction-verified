
from pathlib import Path
import json
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]

array = np.load(ROOT / "kosi_rain_patches.npy")

with open(ROOT / "frozen_model" / "normalization_stats.json") as f:
    stats = json.load(f)

mean = stats["rainfall"]["mean"]
std = stats["rainfall"]["std"]

# Reverse frozen Assam normalization.
rain = array.astype(np.float64) * std + mean

# Reconstruct the 330 x 330 rainfall maps.
# 1089 patches = 33 x 33 patches, each containing 10 x 10 pixels.
rain_maps = []

for day in range(10):
    patch_values = rain[:, :, day, 0]

    image = (
        patch_values
        .reshape(33, 33, 10, 10)
        .transpose(0, 2, 1, 3)
        .reshape(330, 330)
    )

    rain_maps.append(image)

source_file = ROOT / "Rainfall_bihar_Kosi region(1-10).tif"

with rasterio.open(source_file) as src:
    for day in range(10):
        source = src.read(day + 1)[:330, :330].astype(np.float64)
        reconstructed = rain_maps[day]

        difference = reconstructed - source

        print(f"\nDay/band {day + 1}")
        print("Source mean:", source.mean())
        print("Array mean:", reconstructed.mean())
        print("Mean absolute error:", np.abs(difference).mean())
        print("Maximum absolute error:", np.abs(difference).max())
        print("Exact pixel match:", np.allclose(
            reconstructed, source, atol=1e-4
        ))
