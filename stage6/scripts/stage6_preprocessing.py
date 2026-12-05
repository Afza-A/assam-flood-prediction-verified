
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling


ROOT = Path(__file__).resolve().parents[2]

DEM_FILE = (
    ROOT / "stage6" / "real_data" / "dem"
    / "n26_e092_1arc_v3.tif"
)

SAR_FILE = (
    ROOT / "real_data" / "sentinel1" / "nagaon"
    / "s1_nagaon_20210703_vv.tif"
)

OUTPUT_DIR = ROOT / "stage6" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "nagaon_srtm_aligned.tif"


def main():
    print("=" * 60)
    print("STAGE 6 - SRTM DEM ALIGNMENT")
    print("=" * 60)

    if not DEM_FILE.exists():
        raise FileNotFoundError(f"DEM not found: {DEM_FILE}")

    if not SAR_FILE.exists():
        raise FileNotFoundError(f"SAR file not found: {SAR_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with rasterio.open(SAR_FILE) as sar:
        reference_crs = sar.crs
        reference_transform = sar.transform
        width = sar.width
        height = sar.height

        print("\n1. SAR REFERENCE GRID")
        print("Dimensions:", width, "x", height)
        print("CRS:", reference_crs)
        print("Transform:", reference_transform)

        # Confirm that the reference SAR has valid coverage.
        sar_vv = sar.read(1)
        sar_mask = sar.read(2)

        sar_valid = (
            np.isfinite(sar_vv)
            & (sar_vv != -9999)
            & (sar_mask > 0)
        )

        print("Valid SAR pixels:", int(sar_valid.sum()))

        with rasterio.open(DEM_FILE) as dem:
            print("\n2. SOURCE SRTM DEM")
            print("CRS:", dem.crs)
            print("Resolution:", dem.res)
            print("NoData:", dem.nodata)

            if dem.crs is None:
                raise ValueError("Source DEM has no CRS.")

            destination = np.full(
                (height, width),
                -9999.0,
                dtype=np.float32
            )

            reproject(
                source=rasterio.band(dem, 1),
                destination=destination,
                src_transform=dem.transform,
                src_crs=dem.crs,
                src_nodata=dem.nodata,
                dst_transform=reference_transform,
                dst_crs=reference_crs,
                dst_nodata=-9999.0,
                resampling=Resampling.bilinear
            )

        # Check the output against the SAR valid-data mask.
        dem_valid = np.isfinite(destination) & (destination != -9999)
        common_valid = dem_valid & sar_valid

        print("\n3. ALIGNED DEM QUALITY")
        print("Output dimensions:", destination.shape)
        print("Valid DEM pixels:", int(dem_valid.sum()))
        print("Valid DEM and SAR overlap:", int(common_valid.sum()))

        if common_valid.any():
            values = destination[common_valid]
            print("Minimum elevation (m):", float(values.min()))
            print("Maximum elevation (m):", float(values.max()))
            print("Mean elevation (m):", float(values.mean()))

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "float32",
            "crs": reference_crs,
            "transform": reference_transform,
            "nodata": -9999.0,
            "compress": "lzw"
        }

        with rasterio.open(OUTPUT_FILE, "w", **profile) as output:
            output.write(destination, 1)
            output.set_band_description(1, "SRTM elevation in metres")

    print("\n4. OUTPUT")
    print("Saved:", OUTPUT_FILE)
    print("DEM alignment completed.")


if __name__ == "__main__":
    main()
