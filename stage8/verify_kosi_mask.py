
import os
import glob
import numpy as np
import rasterio

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE7 = os.path.join(PROJECT, "stage7")
PROCESSED = os.path.join(STAGE7, "processed")

CROP = 330

print("\nKOSI REFERENCE MASK VALIDITY CHECK")
print("=" * 60)

# Locate original reference mask
matches = glob.glob(
    os.path.join(STAGE7, "**", "Reference_Mask*.tif"),
    recursive=True
)

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one reference mask, found {len(matches)}"
    )

mask_path = matches[0]

# Load original mask and its validity mask
with rasterio.open(mask_path) as src:
    original = src.read(1, masked=False)
    valid = src.read_masks(1) > 0
    nodata = src.nodata

print("\n1. ORIGINAL RASTER")
print("File:", mask_path)
print("Dimensions:", original.shape)
print("NoData metadata:", nodata)
print("Total pixels:", original.size)
print("Valid pixels:", int(valid.sum()))
print("Invalid / NoData pixels:", int((~valid).sum()))

print("\n2. ORIGINAL LABEL COUNTS")
print("Flood pixels (value 1):", int(np.sum(original == 1)))
print("Zero-valued pixels:", int(np.sum(original == 0)))
print("Valid flood pixels:", int(np.sum((original == 1) & valid)))
print("Valid non-flood pixels:", int(np.sum((original == 0) & valid)))

# Crop both data and validity mask
cropped = original[:CROP, :CROP]
cropped_valid = valid[:CROP, :CROP]

print("\n3. AFTER 330 x 330 CROPPING")
print("Cropped pixels:", cropped.size)
print("Valid pixels:", int(cropped_valid.sum()))
print("Invalid / NoData pixels:", int((~cropped_valid).sum()))
print("Flood pixels:", int(np.sum(cropped == 1)))
print("Valid flood pixels:", int(np.sum((cropped == 1) & cropped_valid)))
print("Valid non-flood pixels:", int(np.sum((cropped == 0) & cropped_valid)))

# Check positive pixels outside the crop
outside_crop = np.ones(original.shape, dtype=bool)
outside_crop[:CROP, :CROP] = False

lost_flood = (original == 1) & outside_crop & valid

print("\n4. FLOOD PIXELS OUTSIDE THE CROP")
print("Flood pixels outside crop:", int(lost_flood.sum()))

if lost_flood.any():
    print("Coordinates (row, column):")
    print(np.argwhere(lost_flood).tolist())

# Load existing processed mask
raw_path = os.path.join(PROCESSED, "kosi_mask_raw_330.npy")

if not os.path.exists(raw_path):
    raise FileNotFoundError(raw_path)

existing = np.load(raw_path)

print("\n5. COMPARISON WITH EXISTING PROCESSED MASK")
print("Existing shape:", existing.shape)
print("Expected shape:", cropped.shape)

if existing.shape == cropped.shape:
    same = np.array_equal(existing, cropped)
    print("Exact raw mask match:", "PASS" if same else "FAIL")

    if not same:
        print("Different pixels:", int(np.sum(existing != cropped)))

    validity_match = np.array_equal(
        existing == 1,
        (cropped == 1) & cropped_valid
    )

    print("Flood-label validity match:",
          "PASS" if validity_match else "FAIL")
else:
    same = False
    validity_match = False
    print("Shape mismatch: comparison not possible")

# Save findings
report = [
    "KOSI REFERENCE MASK VALIDITY REPORT",
    "=" * 60,
    f"Original dimensions: {original.shape}",
    f"NoData metadata: {nodata}",
    f"Original valid pixels: {int(valid.sum())}",
    f"Original invalid pixels: {int((~valid).sum())}",
    f"Original flood pixels: {int(np.sum(original == 1))}",
    f"Cropped valid pixels: {int(cropped_valid.sum())}",
    f"Cropped invalid pixels: {int((~cropped_valid).sum())}",
    f"Cropped flood pixels: {int(np.sum(cropped == 1))}",
    f"Valid non-flood pixels: {int(np.sum((cropped == 0) & cropped_valid))}",
    f"Flood pixels outside crop: {int(lost_flood.sum())}",
    f"Existing mask exactly matches cropped raw raster: {same}",
    f"Flood-label validity match: {validity_match}",
    "",
    "IMPORTANT: Invalid pixels must not be treated as confirmed non-flood labels."
]

output = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "kosi_mask_validity_report.txt"
)

with open(output, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\n" + "=" * 60)
print("Report saved to:", output)
print("Existing arrays were NOT modified.")
print("=" * 60)
