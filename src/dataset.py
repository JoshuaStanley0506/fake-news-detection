"""Validate data in the backend's canonical news dataset format."""

import unicodedata

import pandas as pd

COLUMNS = ("title", "text", "category", "label")
CATEGORIES = ("general", "sports")
LABELS = {0: "Fake", 1: "Real"}


def _clean_text(value):
    return value.strip() if isinstance(value, str) else ""


def _comparison_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def validate_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return canonical rows and a JSON-serializable validation report.

    Treat row indexes in the result as zero-based positions in the input.
    Drop invalid rows, exclude all rows in conflicting duplicate groups,
    and retain the first remaining copy of each repeated body or title-only
    headline. Report missing category/label combinations without inventing rows.
    """
    missing = [name for name in COLUMNS if name not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if data.columns.has_duplicates:
        raise ValueError("Dataset column names must be unique.")

    rows = data.loc[:, list(COLUMNS)].reset_index(drop=True)
    for name in ("title", "text", "category"):
        rows[name] = rows[name].map(_clean_text)
    rows["category"] = rows["category"].str.casefold()

    # CSV readers may infer floating-point labels when the column has blanks.
    labels = rows["label"].astype("string").str.strip()
    rows["label"] = labels.map({"0": 0, "1": 1, "0.0": 0, "1.0": 1})
    missing_label = labels.fillna("").eq("")
    blank_title = rows["title"].eq("")
    blank_text = rows["text"].eq("")
    bad_category = ~rows["category"].isin(CATEGORIES)
    bad_label = rows["label"].isna()
    rejected = (blank_title & blank_text) | bad_category | bad_label
    valid = rows.loc[~rejected].copy()
    valid["label"] = valid["label"].astype("int64")

    content = valid["text"].where(valid["text"].ne(""), valid["title"])
    content_key = content.map(_comparison_text)
    by_content = valid.groupby(content_key, sort=False)
    label_conflict = by_content["label"].transform("nunique").gt(1)
    category_conflict = by_content["category"].transform("nunique").gt(1)
    conflict = label_conflict | category_conflict
    duplicate = content_key.loc[~conflict].duplicated()
    clean = valid.loc[duplicate.index[~duplicate]].copy()

    counts = clean.groupby(["category", "label"]).size()
    class_counts = {
        category: {name: int(counts.get((category, label), 0)) for label, name in LABELS.items()}
        for category in CATEGORIES
    }
    report = {
        "input_rows": len(rows),
        "output_rows": len(clean),
        "blank_title_rows": int(blank_title.sum()),
        "blank_text_rows": int(blank_text.sum()),
        "blank_content_rows": int((blank_title & blank_text).sum()),
        "invalid_category_rows": int(bad_category.sum()),
        "missing_label_rows": int(missing_label.sum()),
        "invalid_label_rows": int((bad_label & ~missing_label).sum()),
        "invalid_rows_removed": int(rejected.sum()),
        "duplicate_rows_removed": int(duplicate.sum()),
        "conflicting_label_groups": int(content_key.loc[label_conflict].nunique()),
        "conflicting_category_groups": int(content_key.loc[category_conflict].nunique()),
        "conflicting_rows_removed": int(conflict.sum()),
        "class_counts": class_counts,
        "missing_category_labels": [
            {"category": category, "label": label}
            for category, per_label in class_counts.items()
            for label, count in per_label.items()
            if count == 0
        ],
    }
    return clean, report
