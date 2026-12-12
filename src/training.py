"""Train and evaluate local TF-IDF classifiers on a held-out news split."""

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from time import perf_counter
from uuid import uuid4

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.dataset import CATEGORIES, COLUMNS
from src.preprocessing import make_feature_pipeline
from src.splitting import NewsSplit, split_news

CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "naive_bayes": MultinomialNB,
    "linear_svm": LinearSVC,
}
ALGORITHMS = tuple(CLASSIFIERS)


def _classification_metrics(actual, predicted) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", pos_label=1, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "sample_count": len(actual),
    }


def _dataset_version(data: pd.DataFrame) -> str:
    canonical = data.loc[:, list(COLUMNS)].to_csv(index=False, lineterminator="\n")
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def _fit_model(split: NewsSplit, algorithm: str, dataset_version: str) -> tuple[Pipeline, dict, dict]:
    classifier = CLASSIFIERS[algorithm]
    options = {} if algorithm == "naive_bayes" else {"random_state": split.report["random_state"]}
    pipeline = make_feature_pipeline()
    pipeline.steps.append(("classifier", classifier(**options)))

    start = perf_counter()
    pipeline.fit(split.train, split.train["label"])
    duration = perf_counter() - start
    actual = split.test["label"].to_numpy()
    predicted = pipeline.predict(split.test)
    metrics = _classification_metrics(actual, predicted)
    metrics["training_duration_seconds"] = duration
    metrics["per_category"] = {}
    for category in CATEGORIES:
        subset = split.test["category"].eq(category).to_numpy()
        if set(actual[subset]) == {0, 1}:
            metrics["per_category"][category] = _classification_metrics(actual[subset], predicted[subset])

    metadata = {
        "model_id": f"{algorithm}-{uuid4().hex}",
        "algorithm": algorithm,
        "dataset_version": dataset_version,
        "test_size": split.report["test_fraction_requested"],
        "random_state": split.report["random_state"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "split": dict(split.report),
        "metrics": deepcopy(metrics),
    }
    pipeline.news_metadata_ = deepcopy(metadata)
    return pipeline, metrics, metadata


def train_model(
    data: pd.DataFrame,
    algorithm: str,
    test_size: float = 0.20,
    random_state: int = 42,
    *,
    story_groups=None,
) -> tuple[Pipeline, dict, dict]:
    """Fit one classifier on validated data and evaluate it on the held-out rows."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Choose one of: {', '.join(ALGORITHMS)}.")
    split = split_news(data, test_size=test_size, random_state=random_state, story_groups=story_groups)
    return _fit_model(split, algorithm, _dataset_version(data))


def train_all_models(
    data: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    *,
    story_groups=None,
) -> dict[str, tuple[Pipeline, dict, dict]]:
    """Evaluate each algorithm using exactly the same training and test rows."""
    split = split_news(data, test_size=test_size, random_state=random_state, story_groups=story_groups)
    version = _dataset_version(data)
    return {algorithm: _fit_model(split, algorithm, version) for algorithm in ALGORITHMS}
