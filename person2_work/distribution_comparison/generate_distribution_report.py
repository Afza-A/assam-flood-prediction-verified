
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[2]
STAGE8 = ROOT / "stage8"
OUT = ROOT / "person2_work" / "distribution_comparison"
OUT.mkdir(parents=True, exist_ok=True)

dataset_file = STAGE8 / "dataset_comparison.csv"
normalization_file = STAGE8 / "normalization_comparison.csv"

if not dataset_file.exists():
    raise FileNotFoundError(dataset_file)

if not normalization_file.exists():
    raise FileNotFoundError(normalization_file)


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


dataset_rows = read_csv(dataset_file)
normalization_rows = read_csv(normalization_file)

# Find the required rows by modality and representation.
def find_dataset(modality, representation):
    for row in dataset_rows:
        if (row["Modality"] == modality
                and row["Representation"] == representation):
            return row
    raise ValueError(
        f"Missing dataset row: {modality}, {representation}"
    )


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


lines = []

lines.append("# Assam–Kosi Input Distribution Comparison")
lines.append("")
lines.append("## 1. Objective")
lines.append(
    "To compare the input distributions of the Assam training dataset "
    "and Kosi evaluation dataset, and identify distribution differences "
    "that may affect direct cross-location model transfer."
)
lines.append("")
lines.append("## 2. Raw input distribution comparison")
lines.append("")
lines.append(
    "Kosi values below are reconstructed by reversing the frozen "
    "Assam normalization statistics. They are not newly downloaded "
    "or independently measured observations."
)
lines.append("")
lines.append(
    "| Modality | Dataset | Count | Minimum | Maximum | Mean | Std. deviation |"
)
lines.append("|---|---|---:|---:|---:|---:|---:|")

for modality in ["SAR", "DEM", "Rainfall"]:
    if modality == "Rainfall":
        assam_rep = "Original CSV values"
    else:
        assam_rep = "Original CSV values"

    assam = find_dataset(modality, assam_rep)
    kosi = find_dataset(
        modality, "Provisional inverse-normalized values"
    )

    for label, row in [
        ("Assam training", assam),
        ("Kosi evaluation", kosi),
    ]:
        lines.append(
            f"| {modality} | {label} | {int(float(row['count']))} "
            f"| {fmt(row['minimum'])} | {fmt(row['maximum'])} "
            f"| {fmt(row['mean'])} | {fmt(row['std'])} |"
        )

lines.append("")
lines.append("## 3. Kosi values after frozen Assam normalization")
lines.append("")
lines.append(
    "The following values describe the existing normalized Kosi inputs. "
    "They are compared against the frozen normalization reference "
    "used by the model."
)
lines.append("")
lines.append(
    "| Modality | Frozen mean | Frozen std. | "
    "Kosi normalized mean | Kosi normalized std. | "
    "Kosi normalized min | Kosi normalized max |"
)
lines.append("|---|---:|---:|---:|---:|---:|---:|")

for row in normalization_rows:
    lines.append(
        f"| {row['Modality']} "
        f"| {fmt(row['Frozen_Mean'])} "
        f"| {fmt(row['Frozen_Std'])} "
        f"| {fmt(row['Kosi_Normalized_Mean'])} "
        f"| {fmt(row['Kosi_Normalized_Std'])} "
        f"| {fmt(row['Kosi_Normalized_Min'])} "
        f"| {fmt(row['Kosi_Normalized_Max'])} |"
    )

lines.append("")
lines.append("## 4. Main observations")
lines.append("")
lines.append(
    "- **SAR:** Kosi has a less negative raw mean and a substantially "
    "smaller standard deviation than the Assam training data. "
    "After frozen normalization, the Kosi mean is positive."
)
lines.append(
    "- **DEM:** Kosi elevation values have a lower mean and narrower "
    "range than the Assam training data. After frozen normalization, "
    "the Kosi mean is substantially negative."
)
lines.append(
    "- **Rainfall:** Kosi has a lower reconstructed mean than Assam. "
    "Its reconstructed median is zero, and several source raster bands "
    "were found to contain only zeros."
)
lines.append(
    "- These differences indicate input distribution shifts between "
    "the training and evaluation locations. They do not, by themselves, "
    "prove the cause of prediction errors."
)
lines.append("")
lines.append("## 5. Data and methodology limitations")
lines.append("")
lines.append(
    "1. The frozen checkpoint and its normalization statistics were "
    "not modified."
)
lines.append(
    "2. Kosi inputs were already normalized. No second normalization "
    "was applied during this comparison."
)
lines.append(
    "3. Kosi raw values were provisionally reconstructed by reversing "
    "the frozen normalization statistics."
)
lines.append(
    "4. Kosi rainfall source provenance and the dates represented by "
    "each raster band have not yet been independently verified. "
    "The Stage 7 documentation mentions CHIRPS, but the actual export "
    "process and band-date metadata were not confirmed."
)
lines.append(
    "5. Zero-valued rainfall bands are present in the stored source "
    "raster. They have not been assumed to represent verified dry days."
)
lines.append(
    "6. Distribution differences are descriptive evidence. They do "
    "not establish causation or independently validate flood predictions."
)
lines.append("")
lines.append("## 6. Conclusion")
lines.append("")
lines.append(
    "The comparison identifies noticeable differences in SAR, DEM "
    "and rainfall distributions between Assam training data and Kosi "
    "evaluation data. The largest clear shifts are the higher "
    "frozen-normalized SAR mean and lower frozen-normalized DEM mean "
    "for Kosi. Rainfall interpretation remains provisional because "
    "source-band dates and provenance are unverified. These findings "
    "should be considered when interpreting the frozen model's "
    "cross-location predictions."
)
lines.append("")

report_path = OUT / "assam_kosi_distribution_comparison.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Distribution comparison report created:")
print(report_path)

print("\nInput CSV files used:")
print(dataset_file)
print(normalization_file)
