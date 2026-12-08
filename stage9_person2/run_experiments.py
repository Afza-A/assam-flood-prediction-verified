
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
CHECKPOINT_DIR = BASE_DIR / "experimental_checkpoints"

EXPECTED_REPORTS = [
    "experiment_results.csv",
    "stage9_person2_final_contribution_report.md",
    "stage9_validation_comparison.md",
    "stage9_modality_ablation_report.md",
    "training_normalization_stats.json",
    "normalization_experiment_results.csv",
    "stage9_normalization_experiment_report.md",
]

EXPECTED_CHECKPOINTS = [
    "normalization_original_assam.pth",
    "normalization_minmax.pth",
]

print("\nSTAGE 9 - PERSON 2 EXPERIMENT AUDIT")
print("=" * 50)

print("\nREPORT CHECK")
for filename in EXPECTED_REPORTS:
    path = REPORT_DIR / filename
    status = "FOUND" if path.exists() else "MISSING"
    print(f"{status}: {filename}")

print("\nCHECKPOINT CHECK")
for filename in EXPECTED_CHECKPOINTS:
    path = CHECKPOINT_DIR / filename
    status = "FOUND" if path.exists() else "MISSING"
    print(f"{status}: {filename}")

print("\nALL SAVED CHECKPOINTS")
if CHECKPOINT_DIR.exists():
    checkpoints = list(CHECKPOINT_DIR.glob("*.pth"))
    for checkpoint in checkpoints:
        print(f"- {checkpoint.name}")
else:
    print("Checkpoint folder not found.")

print("\nAUDIT COMPLETE - NO TRAINING WAS RUN.")
