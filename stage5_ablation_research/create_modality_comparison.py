
import csv
import os
import matplotlib.pyplot as plt

folder = os.path.dirname(os.path.abspath(__file__))

input_file = os.path.join(
    folder,
    "stage5_model_comparison.csv"
)

output_file = os.path.join(
    folder,
    "stage5_modality_comparison.png"
)

models = []
dice_scores = []

with open(input_file, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    print("CSV columns found:", reader.fieldnames)

    for row in reader:
        models.append(row["Model"].strip())
        dice_scores.append(float(row["Dice"]))

plt.figure(figsize=(12, 7))

bars = plt.bar(models, dice_scores)

plt.title("Dice Score Comparison Across Models", fontsize=15)
plt.xlabel("Model", fontsize=12)
plt.ylabel("Dice Score", fontsize=12)

plt.ylim(0, 1)
plt.xticks(rotation=30, ha="right")

for bar, score in zip(bars, dice_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.01,
        f"{score:.4f}",
        ha="center",
        fontsize=9
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(output_file, dpi=300)
plt.show()

print("Modality comparison graph created!")
print("Saved at:", output_file)
