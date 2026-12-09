from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "stage7" / "processed"

SAR_PATCH_FILE = DATA / "kosi_sar_patches.npy"
RAW_SAR_FILE = DATA / "kosi_sar_raw_330.npy"

# --------------------------------------------------
# 2. LOAD KOSI SAR DATA
# --------------------------------------------------

print("\n========== KOSI SAR PATCH ORDER CHECK ==========")

if not SAR_PATCH_FILE.exists():
    raise FileNotFoundError(f"Missing file: {SAR_PATCH_FILE}")

if not RAW_SAR_FILE.exists():
    raise FileNotFoundError(f"Missing file: {RAW_SAR_FILE}")

sar_patches = np.load(SAR_PATCH_FILE).astype(np.float32)
raw_sar = np.load(RAW_SAR_FILE).astype(np.float32)

print("SAR patches shape:", sar_patches.shape)
print("Raw SAR shape:", raw_sar.shape)

# --------------------------------------------------
# 3. VALIDATE SHAPES
# --------------------------------------------------

if sar_patches.shape != (1089, 1, 10, 10):
    raise ValueError(
        f"Unexpected SAR patch shape: {sar_patches.shape}"
    )

if raw_sar.shape != (330, 330):
    raise ValueError(
        f"Unexpected raw SAR shape: {raw_sar.shape}"
    )

# --------------------------------------------------
# 4. RECONSTRUCT THE SAR RASTER
# --------------------------------------------------

reconstructed = (
    sar_patches[:, 0]
    .reshape(33, 33, 10, 10)
    .transpose(0, 2, 1, 3)
    .reshape(330, 330)
)

# --------------------------------------------------
# 5. NORMALIZE RAW SAR USING ASSAM STATISTICS
# --------------------------------------------------

sar_mean = -14.4372317778
sar_std = 4.9180272882

normalized_raw = (raw_sar - sar_mean) / sar_std

# --------------------------------------------------
# 6. COMPARE BOTH ARRAYS
# --------------------------------------------------

print("\n========== STATISTICAL COMPARISON ==========")

print("Reconstructed SAR mean:", float(reconstructed.mean()))
print("Normalized raw SAR mean:", float(normalized_raw.mean()))

print("Reconstructed SAR std:", float(reconstructed.std()))
print("Normalized raw SAR std:", float(normalized_raw.std()))

correlation = np.corrcoef(
    reconstructed.ravel(),
    normalized_raw.ravel()
)[0, 1]

difference = np.abs(reconstructed - normalized_raw)

print("\nCorrelation:", float(correlation))
print("Mean absolute difference:", float(difference.mean()))
print("Maximum absolute difference:", float(difference.max()))

print(
    "Exact numerical match:",
    bool(np.allclose(reconstructed, normalized_raw, atol=1e-4))
)

# --------------------------------------------------
# 7. VISUAL COMPARISON
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].imshow(normalized_raw, cmap="viridis")
axes[0].set_title("Original normalized SAR")

axes[1].imshow(reconstructed, cmap="viridis")
axes[1].set_title("Reconstructed SAR patches")

axes[2].imshow(difference, cmap="hot")
axes[2].set_title("Absolute difference")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output_file = (
    Path(__file__).resolve().parent
    / "sar_patch_order_check.png"
)

plt.savefig(output_file, dpi=180, bbox_inches="tight")
plt.close()

print("\nSaved image:", output_file)
print("\n========== CHECK COMPLETED ==========")
