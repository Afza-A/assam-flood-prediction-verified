
import csv
import os
import matplotlib.pyplot as plt

# Locate the CSV in the same folder as this script
folder = os.path.dirname(os.path.abspath(__file__))

input_file = os.path.join(
    folder,
    "stage5_fusion_ablation.csv"
)

output_file = os.path.join(
    folder,
    "stage5_fusion_comparison.png"
)

methods = []
dice_scores = []


with open(input_file, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    print("CSV columns found:", reader.fieldnames)

    for row in reader:
        methods.append(row["Fusion_Method"].strip())
        dice_scores.append(float(row["Dice"].strip()))


# Create comparison graph
plt.figure(figsize=(10, 6))

bars = plt.bar(methods, dice_scores)

plt.title(
    "Comparison of Fusion Methods",
    fontsize=15
)
plt.xlabel("Fusion Method", fontsize=12)
plt.ylabel("Dice Score", fontsize=12)

# Use a zero baseline to avoid exaggerating small differences
plt.ylim(0, 1)

plt.xticks(rotation=20, ha="right")

# Display Dice values above bars
for bar, score in zip(bars, dice_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.01,
        f"{score:.4f}",
        ha="center",
        fontsize=10
    )

plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(output_file, dpi=300)
plt.show()

print("Fusion comparison graph created!")
print("Saved at:", output_file)
