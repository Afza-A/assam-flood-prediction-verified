
from pathlib import Path
import numpy as np
from netCDF4 import Dataset

ROOT = Path(__file__).resolve().parents[2]

nc_path = (
    ROOT / "real_data" / "rainfall"
    / "RF25_ind2021_rfp25.nc"
)

# Centre of the Sentinel-1 image
sar_lon = 92.680
sar_lat = 26.340

with Dataset(nc_path, "r") as ds:
    lon = np.asarray(ds.variables["LONGITUDE"][:])
    lat = np.asarray(ds.variables["LATITUDE"][:])

    lon_idx = int(np.abs(lon - sar_lon).argmin())
    lat_idx = int(np.abs(lat - sar_lat).argmin())

    nearest_lon = float(lon[lon_idx])
    nearest_lat = float(lat[lat_idx])

    print("=" * 55)
    print("IMD GRID AND SENTINEL-1 PROXIMITY CHECK")
    print("=" * 55)

    print("\nIMD longitude range:", lon.min(), "to", lon.max())
    print("IMD latitude range:", lat.min(), "to", lat.max())

    print("\nLongitude grid spacing (degrees):")
    print(np.unique(np.round(np.diff(lon), 6)))

    print("\nLatitude grid spacing (degrees):")
    print(np.unique(np.round(np.diff(lat), 6)))

    print("\nSAR image centre:")
    print("Longitude:", sar_lon)
    print("Latitude:", sar_lat)

    print("\nNearest IMD grid point:")
    print("Longitude:", nearest_lon)
    print("Latitude:", nearest_lat)

    print("\nGrid indices:")
    print("Longitude index:", lon_idx)
    print("Latitude index:", lat_idx)

    lat_km = (nearest_lat - sar_lat) * 111.32
    lon_km = (
        (nearest_lon - sar_lon)
        * 111.32
        * np.cos(np.radians(sar_lat))
    )

    distance = np.sqrt(lat_km**2 + lon_km**2)

    print("\nApproximate distance:")
    print(round(float(distance), 2), "km")

    print("\nIMD grid metadata:")
    print("Rainfall units:", ds.variables["RAINFALL"].units)
    print("Time units:", ds.variables["TIME"].units)

print("\nCheck completed.")
