
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds


ROOT = Path(__file__).resolve().parents[2]

DEM_FILE = (
    ROOT / "stage6" / "real_data" / "dem"
    / "n26_e092_1arc_v3.tif"
)

# Previously inspected Sentinel-1 footprint
SAR_BOUNDS = (92.675, 26.335, 92.685, 26.345)
SAR_CRS = "EPSG:4326"


def main():
    print("=" * 60)
    print("STAGE 6 - REAL SRTM DEM INSPECTION")
    print("=" * 60)

    if not DEM_FILE.exists():
        print("ERROR: DEM file not found:")
        print(DEM_FILE)
        return

    with rasterio.open(DEM_FILE) as src:
        print("\n1. DEM FILE INFORMATION")
        print("Filename:", DEM_FILE.name)
        print("Dimensions:", src.width, "x", src.height)
        print("Bands:", src.count)
        print("CRS:", src.crs)
        print("Bounds:", src.bounds)
        print("Resolution:", src.res)
        print("Data type:", src.dtypes)
        print("NoData value:", src.nodata)

        if src.count < 1:
            print("ERROR: No raster band found.")
            return

        dem = src.read(1, masked=True)
        valid = dem.compressed()
        valid = valid[np.isfinite(valid)]

        print("\n2. FULL DEM ELEVATION QUALITY")

        if valid.size == 0:
            print("ERROR: No valid elevation pixels found.")
            return

        print("Valid pixels:", valid.size)
        print("Invalid/masked pixels:", dem.size - valid.size)
        print("Minimum elevation (m):", float(valid.min()))
        print("Maximum elevation (m):", float(valid.max()))
        print("Mean elevation (m):", float(valid.mean()))
        print("Median elevation (m):", float(np.median(valid)))

        print("\n3. NAGAON SAR FOOTPRINT COVERAGE")

        if src.crs is None:
            print("Cannot check coverage: DEM CRS is missing.")
            return

        target_bounds = transform_bounds(
            SAR_CRS,
            src.crs,
            *SAR_BOUNDS,
            densify_pts=21
        )

        dem_bounds = src.bounds

        overlaps = (
            dem_bounds.left <= target_bounds[2]
            and dem_bounds.right >= target_bounds[0]
            and dem_bounds.bottom <= target_bounds[3]
            and dem_bounds.top >= target_bounds[1]
        )

        print("SAR footprint transformed to DEM CRS:", target_bounds)
        print("DEM overlaps SAR footprint:", overlaps)

        if overlaps:
            window = from_bounds(
                *target_bounds,
                transform=src.transform
            ).round_offsets().round_lengths()

            subset = src.read(
                1,
                window=window,
                masked=True,
                boundless=True
            )

            subset_valid = subset.compressed()
            subset_valid = subset_valid[np.isfinite(subset_valid)]

            print("DEM pixels in footprint window:", subset.size)
            print("Valid DEM pixels in footprint window:", subset_valid.size)

            if subset_valid.size:
                print(
                    "Footprint minimum elevation (m):",
                    float(subset_valid.min())
                )
                print(
                    "Footprint maximum elevation (m):",
                    float(subset_valid.max())
                )
                print(
                    "Footprint mean elevation (m):",
                    float(subset_valid.mean())
                )

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
