
from pathlib import Path
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]

DEM = ROOT / "stage6" / "processed" / "nagaon_srtm_aligned.tif"
SAR = ROOT / "real_data" / "sentinel1" / "nagaon" / "s1_nagaon_20210703_vv.tif"

with rasterio.open(DEM) as dem, rasterio.open(SAR) as sar:

    print("=" * 55)
    print("INDEPENDENT ALIGNED DEM VERIFICATION")
    print("=" * 55)

    print("\nDEM dimensions:", dem.width, dem.height)
    print("SAR dimensions:", sar.width, sar.height)

    print("\nDEM CRS:", dem.crs)
    print("SAR CRS:", sar.crs)

    print("\nDEM transform:", dem.transform)
    print("SAR transform:", sar.transform)

    same_grid = (
        dem.width == sar.width
        and dem.height == sar.height
        and dem.crs == sar.crs
        and dem.transform == sar.transform
    )

    print("\nExact same grid:", same_grid)

    values = dem.read(1)
    valid = np.isfinite(values) & (values != dem.nodata)

    print("Valid DEM pixels:", int(valid.sum()))
    print("Invalid DEM pixels:", int((~valid).sum()))

    if valid.any():
        print("Minimum elevation:", float(values[valid].min()))
        print("Maximum elevation:", float(values[valid].max()))
        print("Mean elevation:", float(values[valid].mean()))

    if not same_grid:
        raise RuntimeError("DEM and SAR grids do not match!")

    if not valid.all():
        raise RuntimeError("Some DEM pixels are invalid!")

    print("\nVERIFICATION PASSED")


