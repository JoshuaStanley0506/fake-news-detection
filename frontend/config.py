"""Static configuration shared by every frontend module."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "Fake News Detection"
APP_SUBTITLE = "ML Training & Analysis Workspace"
APP_VERSION = "0.1.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_LOCAL_DIR = ROOT_DIR / "data" / "local"
DATASET_STORE_DIR = DATA_LOCAL_DIR / "datasets"
MODELS_DIR = ROOT_DIR / "models"

HISTORY_FILE = DATA_LOCAL_DIR / "prediction_history.jsonl"
# Development mock predictions are never mixed with genuine history.
MOCK_HISTORY_FILE = DATA_LOCAL_DIR / "prediction_history.mock.jsonl"

# "auto" uses the real backend when its modules import, otherwise the mock.
# "real" fails loudly if the backend is missing. "mock" forces the mock.
BACKEND_MODE = os.environ.get("FND_BACKEND", "auto").strip().lower()

# Canonical label contract from interface.md: 1 = Real, 0 = Fake.
LABEL_REAL = 1
LABEL_FAKE = 0
LABEL_TEXT = {LABEL_REAL: "Real", LABEL_FAKE: "Fake"}

CATEGORIES = ("general", "sports")
REQUIRED_COLUMNS = ("title", "text", "category", "label")

ALGORITHMS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
    "linear_svm": "Linear SVM",
}
ALGORITHM_SHORT: dict[str, str] = {
    "logistic_regression": "LR",
    "naive_bayes": "MNB",
    "linear_svm": "SVM",
}

TEST_FRACTIONS = (0.30, 0.20, 0.10)
DEFAULT_TEST_FRACTION = 0.20
DEFAULT_RANDOM_STATE = 42

HISTORY_PREVIEW_CHARS = 200
MAX_UPLOAD_MB = 200

DISCLAIMER = (
    "This prediction is based on learned statistical patterns and does not "
    "independently verify factual claims."
)


def algorithm_label(key: str | None) -> str:
    """Human readable algorithm name, tolerant of unknown keys."""
    if not key:
        return "Unknown"
    return ALGORITHMS.get(key, key.replace("_", " ").title())
