
# --------------------------------------------------
# PATHS
# --------------------------------------------------

STAGE9_DIR = Path(__file__).resolve().parent

# Actual project root
PROJECT_DIR = STAGE9_DIR.parent

# Experimental outputs (separate from original model)
CHECKPOINT_DIR = STAGE9_DIR / "experimental_checkpoints"
REPORT_DIR = STAGE9_DIR / "reports"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(STAGE9_DIR))
sys.path.insert(0, str(PROJECT_DIR))

os.chdir(PROJECT_DIR)

from normalization_dataset import NormalizationDataset

from sar_encoder import SAREncoder
from dem_encoder import DEMEncoder
from rainfall_encoder import RainfallEncoder
from fusion_decoder import MultimodalFloodModel

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 4
EPOCHS = 20
LEARNING_RATE = 0.0001
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Read the original checkpoint from the project root
ORIGINAL_CHECKPOINT = PROJECT_DIR / "best_flood_model.pth"

METHODS = [
    "original_assam",
    "minmax"
]

# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------
