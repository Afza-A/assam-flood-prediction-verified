
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

files = {
    "SAR": "kosi_sar_patches.npy",
    "DEM": "kosi_dem_patches.npy",
    "Rainfall": "kosi_rain_patches.npy",
}

for name, filename in files.items():
    path = ROOT / filename
    data = np.load(path, mmap_mode="r")

    print(f"\n--- {name} ---")
    print("Shape:", data.shape)
    print("Minimum:", float(np.min(data)))
    print("Maximum:", float(np.max(data)))
    print("Mean:", float(np.mean(data)))
    print("Standard deviation:", float(np.std(data)))
