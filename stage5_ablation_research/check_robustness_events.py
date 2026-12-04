
import csv
from collections import defaultdict

input_file = "robustness_experiments/robustness_event_metrics.csv"

results = defaultdict(list)
counts = defaultdict(int)

with open(input_file, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        condition = row["Condition"]
        dice = float(row["Dice"])

        results[condition].append(dice)
        counts[condition] += 1

print("\nROBUSTNESS EVENT SUMMARY")
print("-" * 65)

for condition, scores in results.items():
    average_dice = sum(scores) / len(scores)

    print(f"\nCondition: {condition}")
    print(f"Number of events: {counts[condition]}")
    print(f"Mean event-level Dice: {average_dice:.4f}")

print("\nSummary completed.")
