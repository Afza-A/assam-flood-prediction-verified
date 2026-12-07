import os
from pathlib import Path
import rasterio

# Search all folders inside stage7/Datasets
DATA_DIR = Path("stage7") / "Datasets"

# Find the four rasters used for evaluation
patterns = {
    "SAR": "SAR_Pre-flood*.tif",
    "DEM": "DEM_bihar*.tif",
    "Rainfall": "Rainfall_bihar_Kosi region(1-10).tif",
    "Reference Mask": "Reference_Mask_bihar*.tif"
}

print("\nSTAGE 7 ALIGNMENT VERIFICATION")
print("=" * 65)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_DIR.resolve()}"
    )

selected_files = {}

for name, pattern in patterns.items():
    matches = list(DATA_DIR.rglob(pattern))

    if len(matches) == 0:
        print(f"\nFAIL: {name} - file not found")
    elif len(matches) > 1:
        print(f"\nFAIL: {name} - multiple matching files found:")
        for path in matches:
            print("  ", path)
    else:
        selected_files[name] = matches[0]
        print(f"\nFOUND: {name}")
        print(" ", matches[0])

if len(selected_files) != 4:
    print("\nALIGNMENT VERIFICATION: FAIL")
    print("One or more required TIFF files could not be located.")
    raise SystemExit(1)

reference = None
all_passed = True

print("\n" + "=" * 65)
print("CHECKING RASTER ALIGNMENT")
print("=" * 65)

for name, path in selected_files.items():
    with rasterio.open(path) as src:
        details = {
            "crs": src.crs,
            "transform": src.transform,
            "shape": (src.height, src.width),
            "bounds": src.bounds
        }

        print(f"\n{name}")
        print("  Bands:", src.count)
        print("  Shape:", details["shape"])
        print("  CRS:", details["crs"])
        print("  Bounds:", details["bounds"])

        if reference is None:
            reference = details
        else:
            checks = {
                "CRS": details["crs"] == reference["crs"],
                "Transform": details["transform"] == reference["transform"],
                "Shape": details["shape"] == reference["shape"],
                "Bounds": details["bounds"] == reference["bounds"]
            }

            for check, passed in checks.items():
                print(f"  {check}: {'PASS' if passed else 'FAIL'}")
                if not passed:
                    all_passed = False

print("\n" + "=" * 65)

if all_passed:
    print("ALIGNMENT VERIFICATION: PASS")
    print("All four evaluation rasters share the same grid.")
else:
    print("ALIGNMENT VERIFICATION: FAIL")
    print("Some raster grids do not match. Review the details above.")

print("=" * 65)