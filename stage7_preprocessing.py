import os
import sys
import json
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Ensure frozen_model encoders/decoder can be imported cleanly
sys.path.insert(0, os.path.abspath("frozen_model"))
from fusion_decoder import MultimodalFloodModel

PROC_DIR = os.path.join("stage7", "processed")
MAP_DIR = os.path.join("stage7", "stage7_prediction_maps")
os.makedirs(MAP_DIR, exist_ok=True)

# 1. Load frozen threshold automatically regardless of JSON key name
with open(os.path.join("frozen_model", "best_threshold.json"), "r") as f:
    thresh_cfg = json.load(f)

if isinstance(thresh_cfg, (int, float)):
    THRESHOLD = float(thresh_cfg)
else:
    for k in ["best_threshold", "selected_threshold", "threshold", "optimal_threshold"]:
        if k in thresh_cfg:
            THRESHOLD = float(thresh_cfg[k])
            break
    else:
        THRESHOLD = float(next(v for v in thresh_cfg.values() if isinstance(v, (int, float))))

# 2. Load preprocessed Kosi tensors
sar = torch.tensor(np.load(os.path.join(PROC_DIR, "kosi_sar_patches.npy")), dtype=torch.float32)
dem = torch.tensor(np.load(os.path.join(PROC_DIR, "kosi_dem_patches.npy")), dtype=torch.float32)
rain = torch.tensor(np.load(os.path.join(PROC_DIR, "kosi_rain_patches.npy")), dtype=torch.float32)
mask = torch.tensor(np.load(os.path.join(PROC_DIR, "kosi_mask_patches.npy")), dtype=torch.float32)

# 3. Load frozen MultimodalFloodModel weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultimodalFloodModel().to(device)
ckpt = torch.load(os.path.join("frozen_model", "best_flood_model.pth"), map_location=device)
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
model.load_state_dict(state_dict)
model.eval()

# 4. Run Direct Transfer Inference (Approach A)
all_probs = []
BATCH_SIZE = 64
with torch.no_grad():
    for i in range(0, len(sar), BATCH_SIZE):
        b_sar = sar[i:i+BATCH_SIZE].to(device)
        b_dem = dem[i:i+BATCH_SIZE].to(device)
        b_rain = rain[i:i+BATCH_SIZE].to(device)
        logits = model(b_sar, b_dem, b_rain)
        probs = torch.sigmoid(logits).cpu()
        all_probs.append(probs)

probs_tensor = torch.cat(all_probs, dim=0)  # (1089, 1, 10, 10)
preds_tensor = (probs_tensor >= THRESHOLD).float()

# 5. Compute Pixel-Wise Metrics (Precision, Recall, Dice, IoU, Accuracy)
y_true = mask.numpy().flatten()
y_pred = preds_tensor.numpy().flatten()

tp = float(np.sum((y_pred == 1) & (y_true == 1)))
fp = float(np.sum((y_pred == 1) & (y_true == 0)))
fn = float(np.sum((y_pred == 0) & (y_true == 1)))
tn = float(np.sum((y_pred == 0) & (y_true == 0)))
eps = 1e-7

precision = tp / (tp + fp + eps)
recall = tp / (tp + fn + eps)
dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
iou = tp / (tp + fp + fn + eps)
accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

print("\n=== STAGE 7: BIHAR KOSI (JUNE 2020) DIRECT TRANSFER RESULTS ===")
print(f"Frozen Threshold : {THRESHOLD}")
print(f"TP={int(tp)}, FP={int(fp)}, FN={int(fn)}, TN={int(tn)}")
print(f"Precision        : {precision:.4f}")
print(f"Recall           : {recall:.4f}")
print(f"Dice Score       : {dice:.4f}   (Assam 2025 Synthetic: 0.8762)")
print(f"IoU              : {iou:.4f}   (Assam 2025 Synthetic: 0.7796)")
print(f"Accuracy         : {accuracy:.4f}")

# 6. Save stage7_metrics.csv
metrics_csv = os.path.join("stage7", "stage7_metrics.csv")
with open(metrics_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Evaluation", "Data_Type", "Approach", "Threshold", "Precision", "Recall", "Dice", "IoU", "Accuracy", "TP", "FP", "FN", "TN"])
    writer.writerow(["Assam 2025", "Synthetic", "Frozen Model", THRESHOLD, "-", "-", 0.8762, 0.7796, "-", "-", "-", "-", "-"])
    writer.writerow(["Bihar Kosi June 2020", "Real", "Approach A - Direct Transfer", THRESHOLD,
                     round(precision, 4), round(recall, 4), round(dice, 4), round(iou, 4), round(accuracy, 4),
                     int(tp), int(fp), int(fn), int(tn)])

# 7. Reconstruct 330x330 full maps from 33x33 patches & save visualizations
def stitch_grid(patches_np, n_rows=33, n_cols=33, p=10):
    grid = patches_np.reshape(n_rows, n_cols, p, p)
    return grid.transpose(0, 2, 1, 3).reshape(n_rows * p, n_cols * p)

prob_map = stitch_grid(probs_tensor.numpy()[:, 0])
pred_map = stitch_grid(preds_tensor.numpy()[:, 0])
true_map = np.load(os.path.join(PROC_DIR, "kosi_mask_raw_330.npy"))
sar_vis = np.load(os.path.join(PROC_DIR, "kosi_sar_raw_330.npy"))

err_map = np.zeros_like(true_map, dtype=np.uint8)
err_map[(pred_map == 1) & (true_map == 1)] = 1
err_map[(pred_map == 1) & (true_map == 0)] = 2
err_map[(pred_map == 0) & (true_map == 1)] = 3

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
axes[0].imshow(sar_vis, cmap="gray", vmin=-25, vmax=0)
axes[0].set_title("1. Pre-Flood SAR VV (dB)")

im1 = axes[1].imshow(prob_map, cmap="viridis", vmin=0, vmax=1)
axes[1].set_title("2. Predicted Flood Prob")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

axes[2].imshow(pred_map, cmap="Blues", vmin=0, vmax=1)
axes[2].set_title(f"3. Binary Pred (T={THRESHOLD})")

axes[3].imshow(true_map, cmap="Blues", vmin=0, vmax=1)
axes[3].set_title("4. Reference Mask (Peak June)")

cmap_err = ListedColormap(["#1a1a1a", "#2ecc71", "#e74c3c", "#f1c40f"])
axes[4].imshow(err_map, cmap=cmap_err, vmin=0, vmax=3)
axes[4].set_title("5. Error (G=TP, R=FP, Y=FN)")

for ax in axes:
    ax.axis("off")

plt.suptitle(f"Stage 7 Cross-Location Transfer: Bihar Kosi Basin (June 2020) | Dice={dice:.4f}, IoU={iou:.4f}", fontsize=13)
plt.tight_layout()
out_png = os.path.join(MAP_DIR, "kosi_june2020_direct_transfer_comparison.png")
plt.savefig(out_png, dpi=200)
plt.close()

np.save(os.path.join(MAP_DIR, "kosi_predicted_probabilities.npy"), prob_map)
np.save(os.path.join(MAP_DIR, "kosi_predicted_binary_mask.npy"), pred_map)
print(f"\nSaved metrics to: {metrics_csv}")
print(f"Saved maps to   : {out_png}")
