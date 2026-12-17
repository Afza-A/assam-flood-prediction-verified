
from pathlib import Path
import numpy as np
import rasterio
import csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "person2_work" / "input_audit"

files = [
    "DEM_bihar_Kosi region.tif",
    "SAR_Pre-flood_bihar_Kosi region.tif",
    "SAR_Peak-flood_bihar_Kosi region.tif",
    "SAR_Post-flood_bihar_Kosi region.tif",
    "Rainfall_bihar_Kosi region(1-10).tif",
    "Rainfall_bihar_Kosi region(11-20).tif",
    "Rainfall_bihar_Kosi region(21-30).tif",
    "Reference_Mask_bihar_Kosi region.tif",
    "Kosi_June2020_Reference_Mask_3Class_fixed.tif"
]

results = []

for filename in files:
    path = ROOT / filename

    print("\n================================")
    print("FILE:", filename)

    with rasterio.open(path) as src:

        print("Shape:", src.height, src.width)
        print("CRS:", src.crs)
        print("NoData:", src.nodata)
        print("Transform:", src.transform)

        for band in range(1, src.count + 1):

            arr = src.read(band, masked=True)
            values = arr.compressed()

            if values.size == 0:
                print("Band", band, "has no valid pixels")
                continue

            print("\nBand:", band)
            print("Valid pixels:", values.size)
            print("Masked pixels:", arr.mask.sum())
            print("Min:", values.min())
            print("Max:", values.max())
            print("Mean:", values.mean())
            print("Std:", values.std())

            results.append({
                "file": filename,
                "band": band,
                "valid_pixels": int(values.size),
                "masked_pixels": int(arr.mask.sum()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std())
            })

            if "Reference_Mask" in filename or "Reference_Mask" in filename:
                unique, counts = np.unique(values, return_counts=True)
                print("Unique values:", dict(zip(
                    unique.tolist(), counts.tolist()
                )))

output = OUT / "raster_value_inspection.csv"

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nINSPECTION COMPLETED")
print("Report:", output)
