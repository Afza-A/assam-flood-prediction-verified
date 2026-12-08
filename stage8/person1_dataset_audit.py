import os
import numpy as np

# Project paths
BASE_DIR = "stage7"
PROC_DIR = os.path.join(BASE_DIR, "processed")

files = {
    "SAR": "kosi_sar_patches.npy",
    "DEM": "kosi_dem_patches.npy",
    "Rainfall": "kosi_rain_patches.npy",
    "Mask": "kosi_mask_patches.npy"
}

print("\n========== PERSON 1: DATASET AUDIT ==========")

for name, filename in files.items():

    path = os.path.join(PROC_DIR, filename)

    if not os.path.exists(path):
        print(f"\n{name}: FILE NOT FOUND")
        continue

    data = np.load(path)

    print(f"\n--- {name} ---")
    print("Shape:", data.shape)
    print("Minimum:", np.min(data))
    print("Maximum:", np.max(data))
    print("Mean:", np.mean(data))
    print("Standard deviation:", np.std(data))
    print("NaN values:", np.isnan(data).sum())
    print("Infinite values:", np.isinf(data).sum())

print("\n========== AUDIT COMPLETED ==========")

# ==========================================
# FLOOD CLASS DISTRIBUTION ANALYSIS
# ==========================================

mask_path = os.path.join(PROC_DIR, "kosi_mask_patches.npy")
mask = np.load(mask_path)

total_pixels = mask.size

flood_pixels = np.sum(mask == 1)
non_flood_pixels = np.sum(mask == 0)

print("\n========== FLOOD CLASS DISTRIBUTION ==========")

print("Total pixels:", total_pixels)
print("Flood pixels:", flood_pixels)
print("Non-flood pixels:", non_flood_pixels)

print("Flood percentage:",
      (flood_pixels / total_pixels) * 100)

print("Non-flood percentage:",
      (non_flood_pixels / total_pixels) * 100)

# Flood distribution per patch

patch_flood = np.sum(mask, axis=(1, 2, 3))

print("\n========== PATCH ANALYSIS ==========")

print("Total patches:", len(patch_flood))
print("Patches containing flood:",
      np.sum(patch_flood > 0))

print("Patches without flood:",
      np.sum(patch_flood == 0))

print("Maximum flooded pixels in one patch:",
      np.max(patch_flood))

print("Average flooded pixels per patch:",
      np.mean(patch_flood))

print("\n========== ANALYSIS COMPLETED ==========")

# ==========================================
# RAW MASK vs PROCESSED MASK VERIFICATION
# ==========================================

raw_mask_path = os.path.join(
    PROC_DIR,
    "kosi_mask_raw_330.npy"
)

raw_mask = np.load(raw_mask_path)

print("\n======= RAW MASK VERIFICATION =======")

print("Raw mask shape:", raw_mask.shape)

print("Raw mask unique values:",
      np.unique(raw_mask))

print("Raw mask flood pixels:",
      np.sum(raw_mask == 1))

print("Raw mask non-flood pixels:",
      np.sum(raw_mask == 0))

print("Processed mask flood pixels:",
      np.sum(mask == 1))

print("Processed mask non-flood pixels:",
      np.sum(mask == 0))

print("\n======= CONSISTENCY CHECK =======")

if np.sum(raw_mask == 1) == np.sum(mask == 1):
    print("PASS: Flood pixel count is preserved.")
else:
    print("WARNING: Flood pixel count differs.")

if raw_mask.size == mask.size:
    print("PASS: Total pixel count is preserved.")
else:
    print("WARNING: Total pixel count differs.")

print("\n======= VERIFICATION COMPLETED =======")