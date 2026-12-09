
from pathlib import Path
import numpy as np
import csv

ROOT = Path(__file__).resolve().parent

DATA_FILES = {
    "SAR patches": ROOT / "kosi_sar_patches.npy",
    "DEM patches": ROOT / "kosi_dem_patches.npy",
    "Rainfall patches": ROOT / "kosi_rain_patches.npy",
    "Reference mask patches": ROOT / "kosi_mask_patches.npy",
    "Raw SAR": ROOT / "kosi_sar_raw_330.npy",
    "Raw reference mask": ROOT / "kosi_mask_raw_330.npy",
    "Predicted probabilities": ROOT / "kosi_predicted_probabilities.npy",
    "Predicted binary mask": ROOT / "kosi_predicted_binary_mask.npy",
}

print("=" * 65)
print("PERSON 3 - KOSI DATASET VERIFICATION")
print("=" * 65)

results = []

for name, path in DATA_FILES.items():
    print(f"\n--- {name} ---")

    if not path.exists():
        print("STATUS: FILE MISSING")
        results.append([name, "MISSING", "", "", "", ""])
        continue

    try:
        data = np.load(path, allow_pickle=False)
        finite = np.isfinite(data).all()

        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Finite values:", finite)

        if finite:
            print("Minimum:", float(data.min()))
            print("Maximum:", float(data.max()))
            print("Mean:", float(data.mean()))
            print("Standard deviation:", float(data.std()))

        unique_values = np.unique(data)
        print("Unique values (first 15):", unique_values[:15])

        if "mask" in name.lower():
            values, counts = np.unique(data, return_counts=True)
            print("Mask value counts:")
            for value, count in zip(values, counts):
                print(f"  {value}: {count}")

        status = "PASS" if finite else "CHECK NON-FINITE VALUES"

        results.append([
            name,
            status,
            str(data.shape),
            str(data.dtype),
            str(finite),
            str(data.size)
        ])

    except Exception as error:
        print("ERROR:", error)
        results.append([name, "ERROR", "", "", "", ""])

output = ROOT / "person3_dataset_verification_results.csv"

with open(output, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Dataset", "Status", "Shape",
        "Data Type", "All Finite", "Number of Values"
    ])
    writer.writerows(results)

print("\n" + "=" * 65)
print("VERIFICATION COMPLETED")
print("Report saved:", output)
print("=" * 65)
