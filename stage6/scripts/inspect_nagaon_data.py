
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from netCDF4 import Dataset, num2date


# Project folders
ROOT = Path(__file__).resolve().parents[2]
REAL_DATA = ROOT / "real_data"

RAINFALL_CSV = (
    REAL_DATA / "rainfall" / "nagaon_rainfall_20210624_20210703.csv"
)
RAINFALL_NC = REAL_DATA / "rainfall" / "RF25_ind2021_rfp25.nc"
SAR_FOLDER = REAL_DATA / "sentinel1" / "nagaon"


def inspect_rainfall_csv():
    print("\n" + "=" * 60)
    print("1. IMD RAINFALL CSV")
    print("=" * 60)

    if not RAINFALL_CSV.exists():
        print("Rainfall CSV not found:", RAINFALL_CSV)
        return

    df = pd.read_csv(RAINFALL_CSV)
    print("File:", RAINFALL_CSV.name)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("\nRainfall records:")
    print(df.to_string(index=False))

    if "Rainfall_mm" in df.columns:
        values = pd.to_numeric(df["Rainfall_mm"], errors="coerce")
        print("\nMissing rainfall values:", values.isna().sum())
        print("Minimum rainfall (mm):", values.min())
        print("Maximum rainfall (mm):", values.max())
        print("Mean rainfall (mm):", values.mean())


def inspect_rainfall_netcdf():
    print("\n" + "=" * 60)
    print("2. IMD NETCDF METADATA")
    print("=" * 60)

    if not RAINFALL_NC.exists():
        print("NetCDF file not found:", RAINFALL_NC)
        return

    with Dataset(RAINFALL_NC, "r") as ds:
        print("File:", RAINFALL_NC.name)
        print("Dimensions:", {
            name: len(dim) for name, dim in ds.dimensions.items()
        })
        print("Variables:", list(ds.variables.keys()))

        for name in ["LONGITUDE", "LATITUDE", "TIME", "RAINFALL"]:
            if name in ds.variables:
                var = ds.variables[name]
                print(f"\n{name}:")
                print("  Shape:", var.shape)
                print("  Units:", getattr(var, "units", "Not specified"))

        lon = np.asarray(ds.variables["LONGITUDE"][:])
        lat = np.asarray(ds.variables["LATITUDE"][:])

        target_lon = 92.75
        target_lat = 26.25

        lon_idx = int(np.abs(lon - target_lon).argmin())
        lat_idx = int(np.abs(lat - target_lat).argmin())

        print("\nNearest IMD grid point to target (92.75, 26.25):")
        print("  Longitude:", float(lon[lon_idx]))
        print("  Latitude:", float(lat[lat_idx]))
        print("  Longitude index:", lon_idx)
        print("  Latitude index:", lat_idx)

        time_var = ds.variables["TIME"]
        dates = num2date(
            time_var[:],
            units=time_var.units,
            calendar=getattr(time_var, "calendar", "standard"),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )

        print("\nNetCDF date coverage:")
        print("  First date:", dates[0])
        print("  Last date:", dates[-1])

        rainfall = ds.variables["RAINFALL"]
        selected = []

        print("\nIMD rainfall at nearest grid point, 24 June–3 July 2021:")

        for i, date in enumerate(dates):
            date_text = date.strftime("%Y-%m-%d")
            if "2021-06-24" <= date_text <= "2021-07-03":
                value = np.ma.asarray(
                    rainfall[i, lat_idx, lon_idx]
                ).item()

                print(f"  {date_text}: {value} mm")
                selected.append(value)

        print("  Number of daily records:", len(selected))


def inspect_sentinel1():
    print("\n" + "=" * 60)
    print("3. SENTINEL-1 SAR TIFF FILES")
    print("=" * 60)

    files = sorted(SAR_FOLDER.glob("*.tif"))

    if not files:
        print("No TIFF files found in:", SAR_FOLDER)
        return

    for file_path in files:
        print("\nFile:", file_path.name)

        try:
            with rasterio.open(file_path) as src:
                print("  Size:", src.width, "x", src.height)
                print("  Bands:", src.count)
                print("  CRS:", src.crs)
                print("  Bounds:", src.bounds)
                print("  Resolution:", src.res)
                print("  NoData metadata:", src.nodata)

                vv = src.read(1)
                finite = np.isfinite(vv)
                valid = finite & (vv != -9999)

                print("  Band 1 finite pixels:", int(finite.sum()))
                print("  Band 1 valid VV pixels:", int(valid.sum()))
                print("  Band 1 invalid pixels:", int((~valid).sum()))

                if valid.any():
                    print("  VV minimum:", float(vv[valid].min()))
                    print("  VV maximum:", float(vv[valid].max()))
                    print("  VV mean:", float(vv[valid].mean()))

                if src.count >= 2:
                    mask = src.read(2)
                    print("  Band 2 unique values:", np.unique(mask).tolist())

        except Exception as error:
            print("  Could not inspect file:", error)


if __name__ == "__main__":
    print("STAGE 6 - NAGAON REAL DATA INSPECTION")
    print("Project root:", ROOT)

    inspect_rainfall_csv()
    inspect_rainfall_netcdf()
    inspect_sentinel1()

    print("\nInspection completed.")
