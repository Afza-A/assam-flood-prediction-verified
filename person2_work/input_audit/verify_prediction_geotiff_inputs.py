
from pathlib import Path
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]

prob = np.load(ROOT / "kosi_predicted_probabilities.npy")
binary = np.load(ROOT / "kosi_predicted_binary_mask.npy")

expected = (prob >= 0.5).astype(np.uint8)

print("PREDICTION CHECK")
print("Probability shape:", prob.shape)
print("Binary shape:", binary.shape)
print("Binary matches probability >= 0.5:",
      np.array_equal(binary, expected))
print("Expected positive pixels:", int(expected.sum()))
print("Stored positive pixels:", int(binary.sum()))

print("\nRASTER GRID CHECK")

files = [
    "SAR_Pre-flood_bihar_Kosi region.tif",
    "DEM_bihar_Kosi region.tif",
]

for filename in files:
    with rasterio.open(ROOT / filename) as src:
        print("\n", filename)
        print("CRS:", src.crs)
        print("Shape:", src.shape)
        print("Transform:", src.transform)
        print("Bounds:", src.bounds)

print("\nExpected prediction dimensions:", (330, 330))
