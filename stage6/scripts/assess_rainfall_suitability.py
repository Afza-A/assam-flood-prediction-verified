
from pathlib import Path
import pandas as pd
import math

ROOT = Path(__file__).resolve().parents[2]

CSV = (
    ROOT / "real_data" / "rainfall"
    / "nagaon_rainfall_20210624_20210703.csv"
)

SAR_CENTRE = (92.68, 26.34)
RAIN_POINT = (92.75, 26.25)

def distance_km(a, b):
    lon1, lat1 = a
    lon2, lat2 = b

    lat_mid = math.radians((lat1 + lat2) / 2)

    dx = (lon2 - lon1) * 111.32 * math.cos(lat_mid)
    dy = (lat2 - lat1) * 111.32

    return math.sqrt(dx**2 + dy**2)

df = pd.read_csv(CSV)
distance = distance_km(SAR_CENTRE, RAIN_POINT)

print("=" * 55)
print("IMD RAINFALL SPATIAL SUITABILITY ASSESSMENT")
print("=" * 55)

print("Rainfall records:", len(df))
print("Missing rainfall values:", df["Rainfall_mm"].isna().sum())
print("Rainfall dates:", df["TIME"].min(), "to", df["TIME"].max())

print("Rainfall location:", RAIN_POINT)
print("SAR centre:", SAR_CENTRE)
print("Approximate distance:", round(distance, 2), "km")

print("\nAssessment:")
print("Rainfall is a regional grid-point observation.")
print("It is outside the small SAR footprint.")
print("It must not be treated as pixel-level rainfall.")

print("\nPotential use:")
print("Investigate rainfall as a regional temporal input.")
print("Confirm model compatibility before hybrid integration.")

print("\nNo data has been modified.")
