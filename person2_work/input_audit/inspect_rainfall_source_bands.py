
from pathlib import Path
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]

files = [
    "Rainfall_bihar_Kosi region(1-10).tif",
    "Rainfall_bihar_Kosi region(11-20).tif",
    "Rainfall_bihar_Kosi region(21-30).tif",
]

for filename in files:
    path = ROOT / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)

    with rasterio.open(path) as src:
        print("Shape:", (src.height, src.width))
        print("Band count:", src.count)
        print("CRS:", src.crs)
        print("Descriptions:", src.descriptions)
        print("Band tags:", src.tags(1))
        print("Dataset tags:", src.tags())

        for band in range(1, src.count + 1):
            arr = src.read(band, masked=True)
            values = arr.compressed()

            print(f"\nBand {band}")
            print("Description:", src.descriptions[band - 1])
            print("Valid pixels:", values.size)
            print("Masked pixels:", arr.mask.sum())
            if values.size:
                print("Min:", float(values.min()))
                print("Max:", float(values.max()))
                print("Mean:", float(values.mean()))
                print("Std:", float(values.std()))
