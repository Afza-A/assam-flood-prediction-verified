import rasterio
import numpy as np

source = "Kosi_June2020_Reference_Mask_3Class.tif"
output = "Kosi_June2020_Reference_Mask_3Class_fixed.tif"

with rasterio.open(source) as src:
    data = src.read()
    profile = src.profile.copy()

    profile.update(
        nodata=255,
        compress="lzw"
    )

    with rasterio.open(output, "w", **profile) as dst:
        dst.write(data)

print("Corrected raster saved:", output)

with rasterio.open(output) as check:
    arr = check.read(1)
    valid = check.read_masks(1) > 0

    print("Dimensions:", arr.shape)
    print("CRS:", check.crs)
    print("NoData:", check.nodata)
    print("Pixel counts:", dict(zip(*np.unique(arr, return_counts=True))))
    print("Valid pixels:", int(valid.sum()))
    print("Valid flood:", int(np.sum((arr == 1) & valid)))
    print("Valid non-flood:", int(np.sum((arr == 0) & valid)))
