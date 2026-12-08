from pathlib import Path

# Find the main project folder automatically
STAGE8_DIR = Path(__file__).resolve().parent
PROJECT_DIR = STAGE8_DIR.parent

KEYWORDS = [
    "Reference_Mask",
    "reference_mask",
    "kosi_mask",
    "mask_raw",
    "mask_patches",
    "np.save",
    "np.load",
    "rainfall",
    "Rainfall",
    "read_masks",
    "masked",
    "nodata",
    "NoData",
    "rasterio.open",
    "read(",
    "Pre-flood",
    "Peak-flood",
    "Post-flood",
    "June",
    "reshape",
    "nan_to_num",
    "isnan",
]

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "__pycache__",
    "site-packages",
    ".git",
}

MAX_MATCHES_PER_FILE = 100
CONTEXT_LINES = 2

report = []
report.append("STAGE 7 PREPROCESSING TRACE")
report.append("=" * 70)
report.append(f"Project directory: {PROJECT_DIR}")
report.append("")

python_files = []

for file_path in PROJECT_DIR.rglob("*.py"):
    if any(part in EXCLUDED_DIRS for part in file_path.parts):
        continue

    if file_path.resolve() == Path(__file__).resolve():
        continue

    python_files.append(file_path)

report.append(f"Python files inspected: {len(python_files)}")
report.append("")

total_matches = 0

for file_path in sorted(python_files):

    try:
        lines = file_path.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()
    except Exception as error:
        report.append(f"Could not read {file_path}: {error}")
        continue

    matches = []

    for index, line in enumerate(lines):

        if any(keyword.lower() in line.lower() for keyword in KEYWORDS):
            matches.append(index)

    if not matches:
        continue

    report.append("")
    report.append("=" * 70)
    report.append(f"FILE: {file_path.relative_to(PROJECT_DIR)}")
    report.append("=" * 70)

    printed_lines = set()
    match_count = 0

    for index in matches:

        if match_count >= MAX_MATCHES_PER_FILE:
            report.append("Match limit reached for this file.")
            break

        start = max(0, index - CONTEXT_LINES)
        end = min(len(lines), index + CONTEXT_LINES + 1)

        if any(i in printed_lines for i in range(start, end)):
            continue

        report.append("")
        report.append(f"--- Around line {index + 1} ---")

        for i in range(start, end):
            report.append(f"{i + 1:4}: {lines[i]}")
            printed_lines.add(i)

        match_count += 1
        total_matches += 1

report.append("")
report.append("=" * 70)
report.append(f"TOTAL MATCHED SECTIONS: {total_matches}")
report.append("TRACE COMPLETE")

output_file = STAGE8_DIR / "preprocessing_trace.txt"
output_file.write_text("\n".join(report), encoding="utf-8")

print("\nPreprocessing trace completed.")
print(f"Python files inspected: {len(python_files)}")
print(f"Matched sections: {total_matches}")
print(f"Report saved to: {output_file}")