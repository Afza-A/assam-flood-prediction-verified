import numpy as np
import os

folder = "stage7/processed"

files = [
    "kosi_sar_patches.npy",
    "kosi_dem_patches.npy",
    "kosi_rain_patches.npy",
    "kosi_mask_patches.npy",
    "kosi_sar_raw_330.npy",
    "kosi_mask_raw_330.npy"
]

print("\n===== KOSI ARRAY INSPECTION =====")

for filename in files:
    path = os.path.join(folder, filename)

    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r")

        print(f"\nFile: {filename}")
        print("Shape:", arr.shape)
        print("Data type:", arr.dtype)
        print("Minimum:", np.nanmin(arr))
        print("Maximum:", np.nanmax(arr))
        print("NaN count:", np.isnan(arr).sum())
        print("Inf count:", np.isinf(arr).sum())
    else:
        print("\nMISSING:", filename)