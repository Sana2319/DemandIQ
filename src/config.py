"""
config.py - every path and constant in one place.
All paths are relative to the project folder, so it runs on any laptop.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "outputs" / "reports"
FORECAST_DIR = ROOT / "outputs" / "forecasts"
SUBMISSION_DIR = ROOT / "outputs" / "submissions"

RAW_FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "macro": "macro_indicators.csv",
    "sku_master": "sku_master.csv",
    "events": "events_calendar.csv",
    "stockouts": "inventory_stockouts.csv",
    "sample_submission": "sample_submission.csv",
}

HISTORY_START = "2019-01"
HISTORY_END = "2026-10"
FORECAST_START = "2026-11"
FORECAST_END = "2028-05"
HORIZON = 19

KEYS = ["Date", "SKU_ID", "Region"]

# Backtest: we pretend "today" is each of these months and forecast the next 19.
BACKTEST_ORIGINS = ["2023-10", "2024-10"]

RANDOM_SEED = 42


def make_dirs():
    for folder in [PROCESSED_DIR, REPORTS_DIR, FORECAST_DIR, SUBMISSION_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
