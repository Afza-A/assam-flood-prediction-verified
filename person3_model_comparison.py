
from pathlib import Path
import sys
import csv
import json
import numpy as np
import torch

# ============================================================
# PERSON 3 - MODEL COMPARISON ON KOSI DATA
# Automatically locates project files
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CURRENT_DIR = Path.cwd()

def find_project_root():
    candidates = []

    for base in [SCRIPT_DIR, CURRENT_DIR]:
        candidates.extend([base, *base.parents])

    for folder in candidates:
        required = [
            "sar_encoder.py",
            "dem_encoder.py",
            "rainfall_encoder.py",
            "fusion_decoder.py"
        ]
        if all((folder / f).exists() for f in required):
            return folder

    raise FileNotFoundError(
        "Could not locate project root. "
        "The folder must contain sar_encoder.py, "
        "dem_encoder.py, rainfall_encoder.py and fusion_decoder.py."
    )

ROOT = find_project_root()
sys.path.insert(0, str(ROOT))

from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = ROOT / "person3_model_comparison_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# LOCATE DATA
# ============================================================

def find_file(filename, folders):
    for folder in folders:
        path = folder / filename
        if path.exists():
            return path

    raise FileNotFoundError(f"Cannot find {filename}")

data_folders = [
    ROOT,
    ROOT / "stage7" / "processed"
]

SAR_FILE = find_file("kosi_sar_patches.npy", data_folders)
DEM_FILE = find_file("kosi_dem_patches.npy", data_folders)
RAIN_FILE = find_file("kosi_rain_patches.npy", data_folders)
MASK_FILE = find_file("kosi_mask_patches.npy", data_folders)

# ============================================================
# LOAD DATA
# ============================================================

print("\n==============================================")
print("PERSON 3 - KOSI MODEL COMPARISON")
print("==============================================")
print("Project root:", ROOT)
print("Device:", DEVICE)

sar = np.load(SAR_FILE).astype(np.float32)
dem = np.load(DEM_FILE).astype(np.float32)
rain = np.load(RAIN_FILE).astype(np.float32)
mask = np.load(MASK_FILE).astype(np.float32)

if not (
    len(sar) == len(dem) == len(rain) == len(mask)
):
    raise ValueError("Input modality sample counts do not match.")

if not all(np.isfinite(x).all() for x in [sar, dem, rain, mask]):
    raise ValueError("NaN or infinite values found in dataset.")

known_flood = mask == 1
valid_positive_count = int(known_flood.sum())

if valid_positive_count == 0:
    raise ValueError("No known flooded pixels found.")

print("\nDataset shapes:")
print("SAR:", sar.shape)
print("DEM:", dem.shape)
print("Rainfall:", rain.shape)
print("Mask:", mask.shape)
print("Known positive pixels:", valid_positive_count)

# ============================================================
# MODEL CREATION
# ============================================================

def create_model():
    return MultimodalFloodModel(
        SAREncoder(),
        DEMEncoder(),
        RainfallEncoder()
    ).to(DEVICE)

def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "model"
        ]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]

    return checkpoint

def load_checkpoint(model, checkpoint_path):
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    state = extract_state_dict(checkpoint)

    # Handle DataParallel checkpoints
    if state and all(k.startswith("module.") for k in state):
        state = {
            k.replace("module.", "", 1): v
            for k, v in state.items()
        }

    model.load_state_dict(state, strict=True)
    model.eval()

# ============================================================
# PREDICTION
# ============================================================

def evaluate_model(checkpoint_path, model_name, threshold=0.5):
    print(f"\nEvaluating: {model_name}")

    model = create_model()

    load_checkpoint(model, checkpoint_path)

    probability_parts = []

    with torch.no_grad():
        for start in range(0, len(sar), 64):
            end = min(start + 64, len(sar))

            sar_batch = torch.from_numpy(
                sar[start:end]
            ).to(DEVICE)

            dem_batch = torch.from_numpy(
                dem[start:end]
            ).to(DEVICE)

            rain_batch = torch.from_numpy(
                rain[start:end]
            ).to(DEVICE)

            output = model(
                sar_batch,
                dem_batch,
                rain_batch
            )

            probabilities = output["probabilities"]

            probability_parts.append(
                probabilities.detach().cpu().numpy()
            )

    probabilities = np.concatenate(
        probability_parts,
        axis=0
    )

    binary = probabilities >= threshold

    # Compare only known positive reference pixels.
    detected = int(np.sum(binary & known_flood))
    missed = valid_positive_count - detected
    recall = detected / valid_positive_count

    predicted_pixels = int(binary.sum())
    grid_fraction = predicted_pixels / binary.size

    print("Recall on known flooded pixels:", round(recall, 6))
    print("Detected flooded pixels:", detected)
    print("Missed flooded pixels:", missed)
    print("Total predicted flooded pixels:", predicted_pixels)
    print("Predicted grid fraction:", round(grid_fraction, 6))

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "threshold": threshold,
        "known_flood_pixels": valid_positive_count,
        "detected_flood_pixels": detected,
        "missed_flood_pixels": missed,
        "recall_on_known_flood": round(recall, 6),
        "predicted_flood_pixels": predicted_pixels,
        "predicted_grid_fraction": round(grid_fraction, 6),
        "precision": "NOT_EVALUABLE",
        "false_positives": "NOT_EVALUABLE",
        "dice": "NOT_EVALUABLE",
        "iou": "NOT_EVALUABLE"
    }

# ============================================================
# FIND CHECKPOINTS
# ============================================================

baseline_candidates = [
    ROOT / "frozen_model" / "best_flood_model.pth",
    ROOT / "best_flood_model.pth"
]

baseline = next(
    (p for p in baseline_candidates if p.exists()),
    None
)

if baseline is None:
    raise FileNotFoundError(
        "Original best_flood_model.pth not found."
    )

checkpoint_dirs = [
    ROOT / "stage9_person2" / "experimental_checkpoints",
    ROOT / "stage9_person2_download" / "stage9_person2" / "experimental_checkpoints",
    ROOT / "stage8" / "person2_model_improvement" / "experimental_checkpoints"
]

checkpoints = []

for folder in checkpoint_dirs:
    if folder.exists():
        for path in sorted(folder.glob("*.pth")):
            # MinMax checkpoint is excluded because its
            # normalization requires a separate input transformation.
            if "minmax" in path.name.lower():
                print("Skipping MinMax checkpoint:", path.name)
                continue

            checkpoints.append(path)

# ============================================================
# RUN COMPARISON
# ============================================================

results = []

results.append(
    evaluate_model(
        baseline,
        "Original frozen model",
        threshold=0.5
    )
)

for checkpoint in checkpoints:
    try:
        results.append(
            evaluate_model(
                checkpoint,
                checkpoint.stem,
                threshold=0.5
            )
        )
    except Exception as error:
        print("\nCould not evaluate:", checkpoint.name)
        print("Reason:", error)

# ============================================================
# SAVE RESULTS
# ============================================================

if not results:
    raise RuntimeError("No models were evaluated.")

csv_path = OUTPUT_DIR / "person3_model_comparison.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n==============================================")
print("PERSON 3 MODEL COMPARISON COMPLETED")
print("==============================================")
print("Results saved to:", csv_path)

print("\nIMPORTANT:")
print("Only recall on known flooded pixels is evaluated.")
print("Precision, false positives, Dice and IoU are not")
print("valid without verified dry reference pixels.")
