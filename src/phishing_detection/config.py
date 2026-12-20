"""Paths and constants shared across the package."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"

# identifier / text columns that are not used as features
DROP_COLUMNS = ["FILENAME", "URL", "Domain", "Title"]
TARGET = "label"

SEED = 21
TEST_SIZE = 0.2

# label 0 = phishing, label 1 = legitimate
CLASS_NAMES = ["Phishing", "Legitimate"]
