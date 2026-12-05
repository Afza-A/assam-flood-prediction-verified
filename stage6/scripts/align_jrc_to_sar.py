
import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

# Input files
sar_path = (
    "real_data/sentinel1/nagaon/consistent_pair/"
    "s1_nagaon_20210703_vv_vh.tif"
)

jrc_path = "real_data/jrc/nagaon_jrc_surface_water.tif"

# Output folder and file
os.makedirs("real_data/jrc/processed", exist_ok=True)

output_path = (
    "real_data/jrc/processed/"
    "nagaon_jrc_aligned.tif"
)

# Read reference SAR grid
with rasterio.open(sar_path) as sar:
    target_crs = sar.crs
    target_transform = sar.transform
    target_width = sar.width
    target_height = sar.height

# Read and align JRC bands
with rasterio.open(jrc_path) as jrc:

    print("Original JRC dimensions:", jrc.width, "x", jrc.height)
    print("Original JRC CRS:", jrc.crs)
    print("JRC band count:", jrc.count)

    if jrc.count < 4:
        raise ValueError("Expected four JRC bands.")

    output = np.zeros(
        (4, target_height, target_width),
        dtype=np.float32
    )

    for band_index in range(1, 5):
        reproject(
            source=rasterio.band(jrc, band_index),
            destination=output[band_index - 1],
            src_transform=jrc.transform,
            src_crs=jrc.crs,
            src_nodata=jrc.nodata,
            dst_transform=target_transform,
            dst_crs=target_crs,
            dst_nodata=-9999,
            resampling=Resampling.nearest
        )

    profile = {
        "driver": "GTiff",
        "height": target_height,
        "width": target_width,
        "count": 4,
        "dtype": "float32",
        "crs": target_crs,
        "transform": target_transform,
        "nodata": -9999,
        "compress": "lzw"
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(output)

        names = [
            "occurrence",
            "seasonality",
            "recurrence",
            "max_extent"
        ]

        for i, name in enumerate(names, 1):
            dst.set_band_description(i, name)

print("\nJRC alignment completed.")
print("Saved:", output_path)

# Verify output
with rasterio.open(output_path) as result:
    print("\nVerification:")
    print("Dimensions:", result.width, "x", result.height)
    print("CRS:", result.crs)
    print("Bands:", result.count)
    print("Descriptions:", result.descriptions)

    for i in range(1, 5):
        values = result.read(i)
        valid = (values != -9999) & np.isfinite(values)

        print(
            result.descriptions[i - 1],
            "| Valid pixels:", int(valid.sum()),
            "| Min:", float(values[valid].min()) if valid.any() else "No data",
            "| Max:", float(values[valid].max()) if valid.any() else "No data"
        )
