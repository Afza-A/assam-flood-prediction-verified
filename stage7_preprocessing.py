
import os
import json
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from fusion_decoder import MultimodalFloodModel
from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = os.path.dirname(os.path.abspath(__file__))

PROC_DIR = os.path.join(ROOT, "stage7", "processed")
MAP_DIR = os.path.join(ROOT, "stage7", "stage7_prediction_maps")

os.makedirs(MAP_DIR, exist_ok=True)

THRESHOLD_FILE = os.path.join(ROOT, "best_threshold.json")
CHECKPOINT_FILE = os.path.join(ROOT, "best_flood_model.pth")

# --------------------------------------------------
# 2. CHECK REQUIRED FILES
# --------------------------------------------------

required_files = [
    THRESHOLD_FILE,
    CHECKPOINT_FILE,
    os.path.join(PROC_DIR, "kosi_sar_patches.npy"),
    os.path.join(PROC_DIR, "kosi_dem_patches.npy"),
    os.path.join(PROC_DIR, "kosi_rain_patches.npy"),
    os.path.join(PROC_DIR, "kosi_mask_patches.npy"),
    os.path.join(PROC_DIR, "kosi_mask_raw_330.npy"),
    os.path.join(PROC_DIR, "kosi_sar_raw_330.npy")
]

for file in required_files:
    if not os.path.isfile(file):
        raise FileNotFoundError(f"Required file missing: {file}")

print("All required files found.")

# --------------------------------------------------
# 3. LOAD FROZEN THRESHOLD
# --------------------------------------------------

with open(THRESHOLD_FILE, "r") as f:
    threshold_config = json.load(f)

if isinstance(threshold_config, (int, float)):
    THRESHOLD = float(threshold_config)
else:
    THRESHOLD = float(
        threshold_config.get(
            "threshold",
            threshold_config.get(
                "best_threshold",
                threshold_config.get("selected_threshold", 0.5)
            )
        )
    )

print(f"\nFrozen threshold: {THRESHOLD}")

# --------------------------------------------------
# 4. LOAD KOSI DATA
# --------------------------------------------------

sar = torch.tensor(
    np.load(os.path.join(PROC_DIR, "kosi_sar_patches.npy")),
    dtype=torch.float32
)

dem = torch.tensor(
    np.load(os.path.join(PROC_DIR, "kosi_dem_patches.npy")),
    dtype=torch.float32
)

rain = torch.tensor(
    np.load(os.path.join(PROC_DIR, "kosi_rain_patches.npy")),
    dtype=torch.float32
)

mask = torch.tensor(
    np.load(os.path.join(PROC_DIR, "kosi_mask_patches.npy")),
    dtype=torch.float32
)

print("\nInput shapes:")
print("SAR:", sar.shape)
print("DEM:", dem.shape)
print("Rainfall:", rain.shape)
print("Mask:", mask.shape)

# --------------------------------------------------
# 5. INITIALIZE MODEL WITH ALL THREE ENCODERS
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

model = MultimodalFloodModel(
    sar_encoder=SAREncoder(output_channels=32),
    dem_encoder=DEMEncoder(output_channels=32),
    rainfall_encoder=RainfallEncoder(
        input_size=1,
        hidden_size=32,
        num_layers=2
    )
).to(device)

# --------------------------------------------------
# 6. LOAD FROZEN CHECKPOINT
# --------------------------------------------------

try:
    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )
except TypeError:
    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device
    )

if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

model.load_state_dict(state_dict, strict=True)
model.eval()

print("\nFrozen model loaded successfully.")

# --------------------------------------------------
# 7. RUN DIRECT TRANSFER INFERENCE
# --------------------------------------------------

all_probs = []
BATCH_SIZE = 64

with torch.no_grad():

    for i in range(0, len(sar), BATCH_SIZE):

        b_sar = sar[i:i+BATCH_SIZE].to(device)
        b_dem = dem[i:i+BATCH_SIZE].to(device)
        b_rain = rain[i:i+BATCH_SIZE].to(device)

        output = model(b_sar, b_dem, b_rain)

        # MultimodalFloodModel returns a dictionary
        logits = output["logits"]

        probabilities = torch.sigmoid(logits).cpu()

        all_probs.append(probabilities)

probs_tensor = torch.cat(all_probs, dim=0)

preds_tensor = (
    probs_tensor >= THRESHOLD
).float()

# --------------------------------------------------
# 8. COMPUTE PIXEL-WISE METRICS
# --------------------------------------------------

y_true = mask.numpy().flatten()
y_pred = preds_tensor.numpy().flatten()

tp = float(np.sum((y_pred == 1) & (y_true == 1)))
fp = float(np.sum((y_pred == 1) & (y_true == 0)))
fn = float(np.sum((y_pred == 0) & (y_true == 1)))
tn = float(np.sum((y_pred == 0) & (y_true == 0)))

eps = 1e-7

precision = tp / (tp + fp + eps)
recall = tp / (tp + fn + eps)

dice = (
    2 * tp
) / (2 * tp + fp + fn + eps)

iou = tp / (tp + fp + fn + eps)

accuracy = (
    tp + tn
) / (tp + tn + fp + fn + eps)

print("\n===== STAGE 7: BIHAR KOSI DIRECT TRANSFER =====")

print(f"Threshold  : {THRESHOLD}")
print(f"TP         : {int(tp)}")
print(f"FP         : {int(fp)}")
print(f"FN         : {int(fn)}")
print(f"TN         : {int(tn)}")

print(f"Precision  : {precision:.4f}")
print(f"Recall     : {recall:.4f}")
print(f"Dice       : {dice:.4f}")
print(f"IoU        : {iou:.4f}")
print(f"Accuracy   : {accuracy:.4f}")

# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

metrics_csv = os.path.join(
    ROOT, "stage7", "stage7_metrics.csv"
)

with open(metrics_csv, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Evaluation", "Data_Type", "Approach",
        "Threshold", "Precision", "Recall",
        "Dice", "IoU", "Accuracy",
        "TP", "FP", "FN", "TN"
    ])

    writer.writerow([
        "Assam 2025", "Synthetic", "Frozen Model",
        THRESHOLD, "-", "-", 0.8762, 0.7796,
        "-", "-", "-", "-", "-"
    ])

    writer.writerow([
        "Bihar Kosi June 2020",
        "Real",
        "Approach A - Direct Transfer",
        THRESHOLD,
        round(precision, 4),
        round(recall, 4),
        round(dice, 4),
        round(iou, 4),
        round(accuracy, 4),
        int(tp), int(fp), int(fn), int(tn)
    ])

# --------------------------------------------------
# 10. RECONSTRUCT FULL MAPS
# --------------------------------------------------

def stitch_grid(patches, n_rows=33, n_cols=33, p=10):

    grid = patches.reshape(n_rows, n_cols, p, p)

    return grid.transpose(
        0, 2, 1, 3
    ).reshape(n_rows * p, n_cols * p)


prob_map = stitch_grid(
    probs_tensor.numpy()[:, 0]
)

pred_map = stitch_grid(
    preds_tensor.numpy()[:, 0]
)

true_map = np.load(
    os.path.join(PROC_DIR, "kosi_mask_raw_330.npy")
)

sar_vis = np.load(
    os.path.join(PROC_DIR, "kosi_sar_raw_330.npy")
)

true_map = (true_map > 0).astype(np.uint8)

# --------------------------------------------------
# 11. ERROR MAP
# --------------------------------------------------

err_map = np.zeros_like(
    true_map, dtype=np.uint8
)

err_map[(pred_map == 1) & (true_map == 1)] = 1
err_map[(pred_map == 1) & (true_map == 0)] = 2
err_map[(pred_map == 0) & (true_map == 1)] = 3

# --------------------------------------------------
# 12. VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 5, figsize=(22, 4.5)
)

axes[0].imshow(
    sar_vis, cmap="gray", vmin=-25, vmax=0
)
axes[0].set_title("1. Pre-Flood SAR VV")

im = axes[1].imshow(
    prob_map, cmap="viridis", vmin=0, vmax=1
)
axes[1].set_title("2. Predicted Flood Probability")

plt.colorbar(im, ax=axes[1], fraction=0.046)

axes[2].imshow(
    pred_map, cmap="Blues", vmin=0, vmax=1
)
axes[2].set_title(f"3. Binary Prediction T={THRESHOLD}")

axes[3].imshow(
    true_map, cmap="Blues", vmin=0, vmax=1
)
axes[3].set_title("4. Reference Flood Mask")

cmap_err = ListedColormap([
    "#1a1a1a",
    "#2ecc71",
    "#e74c3c",
    "#f1c40f"
])

axes[4].imshow(
    err_map, cmap=cmap_err, vmin=0, vmax=3
)

axes[4].set_title("5. Error Map: TP / FP / FN")

for ax in axes:
    ax.axis("off")

plt.suptitle(
    f"Kosi Cross-Location Transfer | "
    f"Dice={dice:.4f}, IoU={iou:.4f}"
)

plt.tight_layout()

out_png = os.path.join(
    MAP_DIR,
    "kosi_june2020_direct_transfer_comparison.png"
)

plt.savefig(out_png, dpi=200)
plt.close()

# --------------------------------------------------
# 13. SAVE PREDICTION ARRAYS
# --------------------------------------------------

np.save(
    os.path.join(MAP_DIR, "kosi_predicted_probabilities.npy"),
    prob_map
)

np.save(
    os.path.join(MAP_DIR, "kosi_predicted_binary_mask.npy"),
    pred_map
)

print("\n===== STAGE 7 COMPLETED =====")
print("Metrics:", metrics_csv)
print("Visualization:", out_png)
print("Prediction maps saved successfully.")
