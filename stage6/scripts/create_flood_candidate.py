
import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt

base = "real_data/sentinel1/nagaon/consistent_pair"
pre_path = f"{base}/s1_nagaon_20210621_vv_vh.tif"
event_path = f"{base}/s1_nagaon_20210703_vv_vh.tif"
jrc_path = "real_data/jrc/processed/nagaon_jrc_aligned.tif"

out_dir = "stage6/processed"
os.makedirs(out_dir, exist_ok=True)

with rasterio.open(pre_path) as src:
    pre_vv = src.read(1)
    pre_vh = src.read(2)
    pre_valid = src.read(3) > 0
    profile = src.profile.copy()
    transform = src.transform
    crs = src.crs

with rasterio.open(event_path) as src:
    if src.transform != transform or src.crs != crs:
        raise ValueError("Sentinel-1 grids do not match")
    event_vv = src.read(1)
    event_vh = src.read(2)
    event_valid = src.read(3) > 0

with rasterio.open(jrc_path) as src:
    if src.transform != transform or src.crs != crs:
        raise ValueError("JRC grid does not match Sentinel-1")
    occurrence = src.read(1)
    max_extent = src.read(4)

valid = (
    pre_valid & event_valid
    & np.isfinite(pre_vv) & np.isfinite(event_vv)
    & np.isfinite(pre_vh) & np.isfinite(event_vh)
    & (pre_vv != -9999) & (event_vv != -9999)
    & (pre_vh != -9999) & (event_vh != -9999)
)

# Exploratory thresholds, not validated flood-classification rules.
vv_drop = event_vv - pre_vv <= -3.0
vh_drop = event_vh - pre_vh <= -3.0
dark_event = (event_vv < -12.0) & (event_vh < -17.0)

candidate = valid & dark_event & (vv_drop | vh_drop)

# Conservative historical-water exclusion.
# JRC max_extent is "ever detected water", NOT permanent water.
historical_water = np.isfinite(max_extent) & (max_extent == 1)
candidate_excluding_historical = candidate & ~historical_water

profile.update(
    driver="GTiff",
    count=1,
    dtype="uint8",
    nodata=255,
    compress="lzw"
)

output = np.full(pre_vv.shape, 255, dtype=np.uint8)
output[valid] = candidate_excluding_historical[valid].astype(np.uint8)

out_tif = f"{out_dir}/nagaon_flood_candidate_20210703.tif"

with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(output, 1)
    dst.set_band_description(1, "Exploratory flood-change candidate")

plt.figure(figsize=(7, 6))
plt.imshow(np.ma.masked_where(output == 255, output),
           cmap="Blues", vmin=0, vmax=1)
plt.title("Nagaon: Preliminary SAR Flood-Change Candidate")
plt.colorbar(label="Candidate (1) / Other (0)")
plt.tight_layout()
plt.savefig(
    f"{out_dir}/nagaon_flood_candidate_20210703.png",
    dpi=180
)
plt.close()

print("Valid pixels:", int(valid.sum()))
print("Initial SAR candidates:", int(candidate.sum()))
print("Historical-water pixels:", int(historical_water.sum()))
print("Remaining candidates:", int(candidate_excluding_historical.sum()))
print("Saved:", out_tif)
print("WARNING: Exploratory candidate only; not validated ground truth.")
