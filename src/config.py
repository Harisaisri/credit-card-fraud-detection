from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

TARGET_COL = "Class"
SCALED_COLS = ["Time", "Amount"]
RANDOM_STATE = 42
TEST_SIZE = 0.2
