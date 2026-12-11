import os
import sys
import json
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# --------------------------------------------------
# 1. PATHS AND MODEL IMPORTS
# --------------------------------------------------

sys.path.insert(0, os.path.abspath("frozen_model"))

from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel

PROC_DIR = os.path.join("stage7", "processed")
MAP_DIR = os.path.join("stage7", "stage7_prediction_maps")

os.makedirs(MAP_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_flood_model.pth")
THRESHOLD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_threshold.json")

METRICS_PATH = os.path.join(
    "stage7", "stage7_metrics.csv"
)

# --------------------------------------------------
# 2. LOAD FROZEN THRESHOLD
# --------------------------------------------------

with open(THRESHOLD_PATH, "r") as f:
    thresh_cfg = json.load(f)

if isinstance(thresh_cfg, (int, float)):
    THRESHOLD = float(thresh_cfg)
else:
    THRESHOLD = float(thresh_cfg["threshold"])

print("\nFROZEN MODEL THRESHOLD:", THRESHOLD)

# --------------------------------------------------
# 3. LOAD PREPROCESSED ARRAYS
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

# --------------------------------------------------
# 4. INPUT VALIDATION
# --------------------------------------------------

assert sar.shape == (1089, 1, 10, 10), sar.shape
assert dem.shape == (1089, 1, 10, 10), dem.shape
assert rain.shape == (1089, 100, 10, 1), rain.shape
assert mask.shape == (1089, 1, 10, 10), mask.shape

assert torch.isfinite(sar).all()
assert torch.isfinite(dem).all()
assert torch.isfinite(rain).all()
assert torch.isfinite(mask).all()

assert torch.all((mask == 0) | (mask == 1))

print("\nINPUT VALIDATION: PASS")
print("SAR:", tuple(sar.shape))
print("DEM:", tuple(dem.shape))
print("Rainfall:", tuple(rain.shape))
print("Mask:", tuple(mask.shape))

# --------------------------------------------------
# 5. LOAD FROZEN MODEL
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

model = MultimodalFloodModel(
    SAREncoder(),
    DEMEncoder(),
    RainfallEncoder()
).to(device)

ckpt = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
    state_dict = ckpt["model_state_dict"]

elif isinstance(ckpt, dict) and "state_dict" in ckpt:
    state_dict = ckpt["state_dict"]

else:
    state_dict = ckpt

model.load_state_dict(state_dict, strict=True)

model.eval()

print("Frozen checkpoint loaded successfully.")
print("Model evaluation mode:", not model.training)

# --------------------------------------------------
# 6. FROZEN MODEL INFERENCE
# --------------------------------------------------

all_probs = []

BATCH_SIZE = 64

with torch.no_grad():

    for i in range(0, len(sar), BATCH_SIZE):

        b_sar = sar[i:i+BATCH_SIZE].to(device)
        b_dem = dem[i:i+BATCH_SIZE].to(device)
        b_rain = rain[i:i+BATCH_SIZE].to(device)

        outputs = model(
            b_sar,
            b_dem,
            b_rain
        )

        if not isinstance(outputs, dict):
            raise TypeError(
                "Expected model output to be a dictionary."
            )

        if "probabilities" not in outputs:
            raise KeyError(
                "Model output does not contain 'probabilities'."
            )

        # Already sigmoid probabilities.
        # Do NOT apply sigmoid again.
        probabilities = outputs["probabilities"]

        if not torch.isfinite(probabilities).all():
            raise ValueError("Non-finite prediction probabilities.")

        all_probs.append(probabilities.cpu())

# Combine batches
probs_tensor = torch.cat(all_probs, dim=0)

assert probs_tensor.shape == (1089, 1, 10, 10)
assert torch.isfinite(probs_tensor).all()
assert torch.all(
    (probs_tensor >= 0) & (probs_tensor <= 1)
)

print("\nINFERENCE COMPLETED")
print("Probability tensor:", tuple(probs_tensor.shape))
print("Probability range:",
      float(probs_tensor.min()),
      float(probs_tensor.max()))

# --------------------------------------------------
# 7. BINARY PREDICTIONS
# --------------------------------------------------

preds_tensor = (
    probs_tensor >= THRESHOLD
).float()

# --------------------------------------------------
# 8. CALCULATE EVALUATION METRICS
# --------------------------------------------------

y_true = mask.numpy().flatten()
y_pred = preds_tensor.numpy().flatten()

tp = int(np.sum((y_pred == 1) & (y_true == 1)))
fp = int(np.sum((y_pred == 1) & (y_true == 0)))
fn = int(np.sum((y_pred == 0) & (y_true == 1)))
tn = int(np.sum((y_pred == 0) & (y_true == 0)))

eps = 1e-7

precision = tp / (tp + fp + eps)
recall = tp / (tp + fn + eps)

dice = (
    2.0 * tp
) / (
    2.0 * tp + fp + fn + eps
)

iou = tp / (
    tp + fp + fn + eps
)

accuracy = (
    tp + tn
) / (
    tp + tn + fp + fn + eps
)

print("\n==============================================")
print("STAGE 7: BIHAR KOSI JUNE 2020 DIRECT TRANSFER")
print("==============================================")

print(f"Frozen Threshold : {THRESHOLD}")
print(f"TP               : {tp}")
print(f"FP               : {fp}")
print(f"FN               : {fn}")
print(f"TN               : {tn}")

print(f"Precision        : {precision:.4f}")
print(f"Recall           : {recall:.4f}")
print(f"Dice Score       : {dice:.4f}")
print(f"IoU              : {iou:.4f}")
print(f"Accuracy         : {accuracy:.4f}")

print("\nAssam synthetic 2025 reference:")
print("Dice: 0.8762")
print("IoU : 0.7796")

# --------------------------------------------------
# 9. SAVE METRICS CSV
# --------------------------------------------------

with open(METRICS_PATH, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Evaluation",
        "Data_Type",
        "Approach",
        "Threshold",
        "Precision",
        "Recall",
        "Dice",
        "IoU",
        "Accuracy",
        "TP",
        "FP",
        "FN",
        "TN"
    ])

    # Previously reported Assam results.
    # These are reference values, not recalculated here.
    writer.writerow([
        "Assam 2025",
        "Synthetic",
        "Frozen Model",
        0.5,
        "-",
        "-",
        0.8762,
        0.7796,
        "-",
        "-",
        "-",
        "-",
        "-"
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
        tp,
        fp,
        fn,
        tn
    ])

print("\nMetrics saved:", METRICS_PATH)

# --------------------------------------------------
# 10. RECONSTRUCT SPATIAL MAPS
# --------------------------------------------------

def stitch_grid(
    patches_np,
    n_rows=33,
    n_cols=33,
    patch_size=10
):

    grid = patches_np.reshape(
        n_rows,
        n_cols,
        patch_size,
        patch_size
    )

    return grid.transpose(
        0, 2, 1, 3
    ).reshape(
        n_rows * patch_size,
        n_cols * patch_size
    )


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

# Verify mask reconstruction
mask_from_patches = stitch_grid(
    mask.numpy()[:, 0]
)

assert true_map.shape == (330, 330)
assert sar_vis.shape == (330, 330)

assert np.array_equal(
    mask_from_patches,
    true_map
), "Reconstructed mask does not match reference mask."

print("\nReference mask reconstruction: PASS")

# --------------------------------------------------
# 11. CREATE ERROR MAP
# --------------------------------------------------

err_map = np.zeros_like(
    true_map,
    dtype=np.uint8
)

err_map[
    (pred_map == 1) & (true_map == 1)
] = 1

err_map[
    (pred_map == 1) & (true_map == 0)
] = 2

err_map[
    (pred_map == 0) & (true_map == 1)
] = 3

# --------------------------------------------------
# 12. GENERATE VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    5,
    figsize=(22, 4.5)
)

axes[0].imshow(
    sar_vis,
    cmap="gray",
    vmin=-25,
    vmax=0
)

axes[0].set_title(
    "1. Pre-Flood SAR VV (dB)"
)

im1 = axes[1].imshow(
    prob_map,
    cmap="viridis",
    vmin=0,
    vmax=1
)

axes[1].set_title(
    "2. Predicted Flood Probability"
)

plt.colorbar(
    im1,
    ax=axes[1],
    fraction=0.046
)

axes[2].imshow(
    pred_map,
    cmap="Blues",
    vmin=0,
    vmax=1
)

axes[2].set_title(
    f"3. Binary Prediction (T={THRESHOLD})"
)

axes[3].imshow(
    true_map,
    cmap="Blues",
    vmin=0,
    vmax=1
)

axes[3].set_title(
    "4. Reference Mask (Peak June)"
)

cmap_err = ListedColormap([
    "#1a1a1a",
    "#2ecc71",
    "#e74c3c",
    "#f1c40f"
])

axes[4].imshow(
    err_map,
    cmap=cmap_err,
    vmin=0,
    vmax=3
)

axes[4].set_title(
    "5. Error (Green=TP, Red=FP, Yellow=FN)"
)

for ax in axes:
    ax.axis("off")

plt.suptitle(
    "Stage 7 Cross-Location Transfer: "
    f"Bihar Kosi Basin (June 2020) | "
    f"Dice={dice:.4f}, IoU={iou:.4f}",
    fontsize=13
)

plt.tight_layout()

out_png = os.path.join(
    MAP_DIR,
    "kosi_june2020_direct_transfer_comparison.png"
)

plt.savefig(
    out_png,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 13. SAVE PREDICTION ARRAYS
# --------------------------------------------------

np.save(
    os.path.join(
        MAP_DIR,
        "kosi_predicted_probabilities.npy"
    ),
    prob_map
)

np.save(
    os.path.join(
        MAP_DIR,
        "kosi_predicted_binary_mask.npy"
    ),
    pred_map
)

print("\n==============================================")
print("STAGE 7 EVALUATION FINISHED")
print("==============================================")

print("Metrics CSV:", METRICS_PATH)
print("Prediction map:", out_png)

print("\nNo model retraining or fine-tuning was performed.")
print("Frozen checkpoint and threshold were retained.")

