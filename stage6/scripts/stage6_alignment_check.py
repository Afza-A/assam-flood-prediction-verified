
from pathlib import Path
import math

import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[2]

rainfall_csv = (
    ROOT / "real_data" / "rainfall"
    / "nagaon_rainfall_20210624_20210703.csv"
)

sar_file = (
    ROOT / "real_data" / "sentinel1" / "nagaon"
    / "s1_nagaon_20210703_vv.tif"
)

dem_csv = ROOT / "synthetic_assam_dem.csv"

print("=" * 60)
print("STAGE 6 - SPATIAL ALIGNMENT CHECK")
print("=" * 60)

rain = pd.read_csv(rainfall_csv)

rain_lon = float(rain["LONGITUDE"].iloc[0])
rain_lat = float(rain["LATITUDE"].iloc[0])

print("\n1. RAINFALL LOCATION")
print("Longitude:", rain_lon)
print("Latitude:", rain_lat)

with rasterio.open(sar_file) as src:
    bounds = src.bounds

    print("\n2. SENTINEL-1 SAR COVERAGE")
    print("CRS:", src.crs)
    print("Bounds:", bounds)
    print("Dimensions:", src.width, "x", src.height)

    inside = (
        bounds.left <= rain_lon <= bounds.right
        and bounds.bottom <= rain_lat <= bounds.top
    )

    print("Rainfall point inside SAR bounds:", inside)

    center_lon = (bounds.left + bounds.right) / 2
    center_lat = (bounds.bottom + bounds.top) / 2

    # Approximate distance using local latitude/longitude scaling.
    lat_distance = (rain_lat - center_lat) * 111.32
    lon_distance = (
        (rain_lon - center_lon)
        * 111.32
        * math.cos(math.radians(center_lat))
    )

    distance_km = math.sqrt(
        lat_distance ** 2 + lon_distance ** 2
    )

    print("SAR centre:", center_lon, center_lat)
    print(
        "Approximate distance from rainfall point to SAR centre:",
        round(distance_km, 2), "km"
    )

print("\n3. SYNTHETIC DEM GRID")

if dem_csv.exists():
    dem = pd.read_csv(dem_csv)
    nagaon = dem[dem["District"].str.lower() == "nagaon"]

    print("Nagaon grid cells:", len(nagaon))

    print(
        "Synthetic grid longitude range:",
        nagaon["Longitude"].min(),
        "to",
        nagaon["Longitude"].max()
    )

    print(
        "Synthetic grid latitude range:",
        nagaon["Latitude"].min(),
        "to",
        nagaon["Latitude"].max()
    )

    print(
        "Synthetic grid elevation range (m):",
        nagaon["Elevation_m"].min(),
        "to",
        nagaon["Elevation_m"].max()
    )
else:
    print("Synthetic DEM CSV not found:", dem_csv)

print("\n4. ALIGNMENT CONCLUSION")
print("Rainfall and SAR coordinates must be checked before fusion.")
print("This script does not create or modify any dataset.")
print("\nAlignment check completed.")
