
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

files = [
    "kosi_predicted_probabilities.npy",
    "kosi_predicted_binary_mask.npy",
]

for filename in files:
    path = ROOT / filename
    data = np.load(path)

    print("\n" + "=" * 50)
    print("File:", filename)
    print("Shape:", data.shape)
    print("Data type:", data.dtype)
    print("Minimum:", data.min())
    print("Maximum:", data.max())
    print("Mean:", data.mean())
    print("Unique values:", np.unique(data)[:20])
    print("NaN values:", np.isnan(data).sum())
