"""Make predictions with fitted local news classifiers."""

from collections.abc import Mapping

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.dataset import LABELS
from src.preprocessing import normalize_text
from src.training import ALGORITHMS


def _news_input(title: str, text: str) -> pd.DataFrame:
    if not (normalize_text(title) or normalize_text(text)):
        raise ValueError("Enter a headline or article body.")
    return pd.DataFrame({"title": [title], "text": [text]})


def fitted_model_metadata(pipeline: Pipeline) -> dict:
    """Validate that the pipeline looks like a fitted backend news model."""
    if not isinstance(pipeline, Pipeline) or not hasattr(pipeline, "news_metadata_"):
        raise ValueError("Train or load a fitted news model first.")
    check_is_fitted(pipeline)
    metadata = pipeline.news_metadata_
    if not isinstance(metadata, dict) or metadata.get("algorithm") not in ALGORITHMS or not metadata.get("model_id"):
        raise ValueError("The fitted model has invalid metadata.")
    return metadata


def _predict(pipeline: Pipeline, news: pd.DataFrame) -> dict:
    metadata = fitted_model_metadata(pipeline)
    label = int(pipeline.predict(news)[0])
    probability = None
    decision_score = None
    if hasattr(pipeline, "predict_proba"):
        class_index = pipeline.classes_.tolist().index(label)
        probability = float(pipeline.predict_proba(news)[0, class_index])
    elif hasattr(pipeline, "decision_function"):
        decision_score = float(pipeline.decision_function(news)[0])
    return {
        "status": "ok",
        "model_id": metadata["model_id"],
        "algorithm": metadata["algorithm"],
        "label": label,
        "label_text": LABELS[label],
        "probability": probability,
        "decision_score": decision_score,
    }


def predict_news(pipeline: Pipeline, title: str = "", text: str = "") -> dict:
    """Classify a headline, an article, or both with a fitted pipeline."""
    return _predict(pipeline, _news_input(title, text))


def compare_predictions(models: Mapping[str, Pipeline], title: str = "", text: str = "") -> dict:
    """Predict once per algorithm, isolating missing models and prediction errors."""
    news = _news_input(title, text)
    results = {}
    for algorithm in ALGORITHMS:
        pipeline = models.get(algorithm)
        if pipeline is None:
            results[algorithm] = {
                "status": "missing", "algorithm": algorithm, "message": "Train or load this model first.",
            }
            continue
        try:
            if fitted_model_metadata(pipeline)["algorithm"] != algorithm:
                raise ValueError("The selected model belongs to a different algorithm.")
            results[algorithm] = _predict(pipeline, news)
        except Exception as exc:
            results[algorithm] = {"status": "error", "algorithm": algorithm, "message": str(exc)}
    return results
