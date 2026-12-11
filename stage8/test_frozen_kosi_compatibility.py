import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = MultimodalFloodModel(
    SAREncoder(),
    DEMEncoder(),
    RainfallEncoder()
).to(device)

checkpoint = torch.load(
    "best_flood_model.pth",
    map_location=device,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint, strict=True)
model.eval()

sar = np.load("stage7/processed/kosi_sar_patches.npy")
dem = np.load("stage7/processed/kosi_dem_patches.npy")
rain = np.load("stage7/processed/kosi_rain_patches.npy")

with torch.no_grad():
    sar_t = torch.from_numpy(sar[:4]).float().to(device)
    dem_t = torch.from_numpy(dem[:4]).float().to(device)
    rain_t = torch.from_numpy(rain[:4]).float().to(device)

    output = model(sar_t, dem_t, rain_t)

print("\nCHECKPOINT LOADING: SUCCESS")

for name, value in output.items():
    print(
        name,
        "shape:", tuple(value.shape),
        "finite:", torch.isfinite(value).all().item()
    )

print("\nCOMPLETE MODEL COMPATIBILITY TEST FINISHED")
