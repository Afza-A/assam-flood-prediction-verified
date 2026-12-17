
from pathlib import Path
import numpy as np
import rasterio
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "person2_work" / "input_audit"

records = []

def audit_array(filename):
    path = ROOT / filename

    if not path.exists():
        print("MISSING:", filename)
        return

    arr = np.load(path, mmap_mode="r")
    finite = np.isfinite(arr)
    valid = arr[finite]

    record = {
        "file": filename,
        "type": "NumPy",
        "shape": str(arr.shape),
        "dtype": str(arr.dtype),
        "total_values": int(arr.size),
        "finite_values": int(finite.sum()),
        "nan_values": int(np.isnan(arr).sum()),
        "infinite_values": int(np.isinf(arr).sum()),
        "minimum": float(valid.min()) if valid.size else None,
        "maximum": float(valid.max()) if valid.size else None,
        "mean": float(valid.mean()) if valid.size else None,
        "std": float(valid.std()) if valid.size else None
    }

    records.append(record)

    print("\nAUDITED:", filename)
    print("Shape:", arr.shape)
    print("Dtype:", arr.dtype)
    print("NaN:", record["nan_values"])
    print("Infinite:", record["infinite_values"])

array_files = [
    "kosi_sar_patches.npy",
    "kosi_dem_patches.npy",
    "kosi_rain_patches.npy",
    "kosi_mask_patches.npy",
    "kosi_mask_raw_330.npy",
    "kosi_sar_raw_330.npy",
    "kosi_predicted_probabilities.npy",
    "kosi_predicted_binary_mask.npy"
]

print("========== NUMPY INPUT AUDIT ==========")

for filename in array_files:
    audit_array(filename)

tif_files = [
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

print("\n========== GEOTIFF AUDIT ==========")

for filename in tif_files:
    path = ROOT / filename

    if not path.exists():
        print("MISSING RASTER:", filename)
        continue

    with rasterio.open(path) as src:
        record = {
            "file": filename,
            "type": "GeoTIFF",
            "shape": f"{src.height} x {src.width}",
            "bands": src.count,
            "dtype": str(src.dtypes),
            "crs": str(src.crs),
            "resolution": str(src.res),
            "nodata": src.nodata,
            "bounds": str(src.bounds)
        }

        records.append(record)

        print("\nRASTER:", filename)
        print("Dimensions:", src.width, "x", src.height)
        print("Bands:", src.count)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("NoData:", src.nodata)

csv_path = OUTPUT / "kosi_input_audit.csv"
json_path = OUTPUT / "kosi_input_audit.json"

columns = sorted({key for r in records for key in r})

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(records)

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(records, f, indent=4)

print("\n========== AUDIT COMPLETED ==========")
print("Files audited:", len(records))
print("CSV:", csv_path)
print("JSON:", json_path)
