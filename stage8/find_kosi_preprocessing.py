
from pathlib import Path
import json

STAGE8 = Path(__file__).resolve().parent
PROJECT = STAGE8.parent

KEYWORDS = [
    "kosi_mask_raw_330",
    "kosi_mask_patches",
    "kosi_sar_patches",
    "kosi_dem_patches",
    "kosi_rain_patches",
    "kosi_sar_raw_330",
    "Reference_Mask_bihar",
    "Rainfall_bihar_Kosi",
    "np.save",
    "np.savez",
    "numpy.save",
    "np.load",
    "rasterio.open",
    "read_masks",
    "NoData",
    "nodata",
]

EXCLUDED = {
    ".git", ".venv", "venv", "__pycache__",
    "site-packages", "node_modules"
}

report = [
    "KOSI ORIGINAL PREPROCESSING SEARCH",
    "=" * 75,
    f"Project: {PROJECT}",
    ""
]

files_checked = 0
matches_found = 0

for path in PROJECT.rglob("*"):

    if not path.is_file():
        continue

    if any(part in EXCLUDED for part in path.parts):
        continue

    suffix = path.suffix.lower()

    if suffix not in {".py", ".ipynb"}:
        continue

    if path.resolve() == Path(__file__).resolve():
        continue

    files_checked += 1

    try:
        content = path.read_text(encoding="utf-8", errors="ignore")

        if suffix == ".ipynb":
            notebook = json.loads(content)
            lines = []

            for cell in notebook.get("cells", []):
                source = cell.get("source", [])
                if isinstance(source, list):
                    lines.extend(source)
                else:
                    lines.append(source)
                lines.append("\n")

            content_lines = "".join(lines).splitlines()

        else:
            content_lines = content.splitlines()

    except Exception as error:
        report.append(f"Could not inspect {path.name}: {error}")
        continue

    matched = []

    for i, line in enumerate(content_lines):
        if any(k.lower() in line.lower() for k in KEYWORDS):
            matched.append(i)

    if not matched:
        continue

    matches_found += len(matched)

    report.extend([
        "",
        "=" * 75,
        f"FILE: {path.relative_to(PROJECT)}",
        "=" * 75
    ])

    printed = set()

    for i in matched:
        start = max(0, i - 4)
        end = min(len(content_lines), i + 5)

        if any(j in printed for j in range(start, end)):
            continue

        report.append(f"\n--- Around line {i + 1} ---")

        for j in range(start, end):
            report.append(f"{j + 1:4}: {content_lines[j]}")
            printed.add(j)

report.extend([
    "",
    "=" * 75,
    f"Files inspected: {files_checked}",
    f"Matching lines: {matches_found}",
    "SEARCH COMPLETE"
])

output = STAGE8 / "kosi_preprocessing_search.txt"
output.write_text("\n".join(report), encoding="utf-8")

print("Search completed successfully.")
print("Files inspected:", files_checked)
print("Matching lines:", matches_found)
print("Report saved to:", output)
