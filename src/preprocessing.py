"""Shared news text preprocessing and training-only TF-IDF."""

from html import unescape
import re
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

TOKEN_PATTERN = r"(?u)\b\w+\b"
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")


def normalize_text(value: object) -> str:
    """Normalize text while preserving punctuation, numbers, and negations."""
    if not isinstance(value, str):
        return ""
    text = HTML_TAG.sub(" ", unescape(value))
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def combine_news(data: pd.DataFrame) -> list[str]:
    """Combine headline and article body in the same way for fit and transform."""
    missing = {"title", "text"}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing news text columns: {', '.join(sorted(missing))}")
    documents = []
    for title, body in data[["title", "text"]].itertuples(index=False, name=None):
        document = f"{normalize_text(title)} {normalize_text(body)}".strip()
        if not document:
            raise ValueError("Each news input needs a non-empty headline or article body.")
        documents.append(document)
    return documents


def make_feature_pipeline():
    """Build an unfitted scikit-learn pipeline. Fit it on training rows only."""
    return make_pipeline(
        FunctionTransformer(combine_news),
        TfidfVectorizer(lowercase=False, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2)),
    )
