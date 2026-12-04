
import csv
import os

input_file = os.path.join(
    "baseline_experiments",
    "baseline_vs_proposed_2025.csv"
)

output_file = os.path.join(
    "stage5_ablation_research",
    "stage5_model_comparison.csv"
)

os.makedirs("stage5_ablation_research", exist_ok=True)

model_names = {
    "Proposed full three-modality model": "Full model",
    "SAR-only": "SAR only",
    "DEM-only": "DEM only",
    "Rainfall-only": "Rainfall only",
    "SAR+DEM": "SAR + DEM",
    "SAR+Rainfall": "SAR + Rainfall",
    "DEM+Rainfall": "DEM + Rainfall",
    "Random Forest": "Random Forest"
}

columns = [
    "Model",
    "Precision",
    "Recall",
    "Dice",
    "IoU",
    "Accuracy"
]

with open(input_file, "r", newline="") as source:
    reader = csv.DictReader(source)

    with open(output_file, "w", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=columns
        )

        writer.writeheader()

        for row in reader:
            model = row["Model"]

            if model in model_names:
                writer.writerow({
                    "Model": model_names[model],
                    "Precision": row["Precision"],
                    "Recall": row["Recall"],
                    "Dice": row["Dice"],
                    "IoU": row["IoU"],
                    "Accuracy": row["Accuracy"]
                })

print("Comparison CSV created successfully!")
print("Saved at:", output_file)
