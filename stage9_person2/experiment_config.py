
"""
Stage 9 - Person 2
Central configuration for controlled model improvement experiments.

The original frozen model and Stage 7 files are read-only inputs.
No experiment overwrites the original checkpoint.
"""

from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

STAGE9_DIR = Path(__file__).resolve().parent

PROJECT_DIR = (
    STAGE9_DIR.parent
    / "assam-multimodal-flood-prediction"
    / "assam-multimodal-flood-prediction"
)

FROZEN_MODEL_DIR = PROJECT_DIR / "frozen_model"
KOSI_DATA_DIR = PROJECT_DIR / "stage7_kosi_inputs"

CHECKPOINT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

ORIGINAL_CHECKPOINT = FROZEN_MODEL_DIR / "best_flood_model.pth"
ORIGINAL_THRESHOLD = FROZEN_MODEL_DIR / "best_threshold.json"
NORMALIZATION_STATS = FROZEN_MODEL_DIR / "normalization_stats.json"

# Original Kosi arrays
SAR_DATA = KOSI_DATA_DIR / "kosi_sar_patches.npy"
DEM_DATA = KOSI_DATA_DIR / "kosi_dem_patches.npy"
RAIN_DATA = KOSI_DATA_DIR / "kosi_rain_patches.npy"
MASK_DATA = KOSI_DATA_DIR / "kosi_mask_patches.npy"

PROBABILITY_DATA = KOSI_DATA_DIR / "kosi_predicted_probabilities.npy"
REFERENCE_MASK = KOSI_DATA_DIR / "kosi_mask_raw_330.npy"

# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

RANDOM_SEED = 42

# --------------------------------------------------
# 3. TRAINING SETTINGS
# --------------------------------------------------

LEARNING_RATE = 0.0001
BATCH_SIZE = 32
EPOCHS = 20
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 5

DEVICE = "cuda"  # Training scripts will fall back to CPU if unavailable.

# --------------------------------------------------
# 4. LOSS FUNCTION EXPERIMENTS
# --------------------------------------------------

LOSS_EXPERIMENTS = [
    "bce",
    "weighted_bce",
    "dice",
    "combined_bce_dice",
]

POSITIVE_CLASS_WEIGHT = 0.7704
BCE_LOSS_WEIGHT = 0.5
DICE_LOSS_WEIGHT = 0.5

# --------------------------------------------------
# 5. NORMALIZATION EXPERIMENTS
# --------------------------------------------------

NORMALIZATION_EXPERIMENTS = [
    "original_assam",
    "training_set_zscore",
    "minmax",
]

# Original Assam normalization remains the frozen baseline.
# Alternative statistics must be calculated from training data only.

# --------------------------------------------------
# 6. MODALITY EXPERIMENTS
# --------------------------------------------------

MODALITY_EXPERIMENTS = [
    "sar_dem_rain",
    "sar_dem",
    "sar_rain",
    "dem_rain",
]

# --------------------------------------------------
# 7. THRESHOLD EXPERIMENTS
# --------------------------------------------------

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90,
]

BASELINE_THRESHOLD = 0.50

# --------------------------------------------------
# 8. EXPERIMENT SAFETY
# --------------------------------------------------

PRESERVE_ORIGINAL_CHECKPOINT = True
PRESERVE_STAGE7_RESULTS = True
USE_TEST_DATA_FOR_TUNING = False
ALLOW_FINE_TUNING_WITHOUT_VALID_LABELS = False

# Kosi reference currently has no valid non-flood observations.
# Do not calculate conventional FP, precision, Dice or IoU from it.

KOSI_REFERENCE_HAS_VALID_NEGATIVES = False


def validate_paths():
    """Check that the required original project files exist."""

    required = [
        ORIGINAL_CHECKPOINT,
        ORIGINAL_THRESHOLD,
        SAR_DATA,
        DEM_DATA,
        RAIN_DATA,
        MASK_DATA,
        PROBABILITY_DATA,
        REFERENCE_MASK,
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required project files:\n" + "\n".join(missing)
        )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Stage 9 experiment configuration validated.")
    print("Original checkpoint:", ORIGINAL_CHECKPOINT)
    print("Kosi data directory:", KOSI_DATA_DIR)
    print("Checkpoint directory:", CHECKPOINT_DIR)


if __name__ == "__main__":
    validate_paths()
