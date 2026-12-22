"""Shared paths anchored at the repository root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "yamaha_listings_synthetic.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "resale_price_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
