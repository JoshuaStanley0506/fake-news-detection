"""Dataset profiling, import options and local dataset storage.

Profiling here is descriptive (counts of what is in the uploaded file) and
is computed directly from the data, so it is genuine regardless of which
backend is active. The authoritative validation verdict comes from the
backend's ``validate_dataset``.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from frontend.config import CATEGORIES, DATASET_STORE_DIR, REQUIRED_COLUMNS

# ------------------------------------------------------------------ reading


class DatasetReadError(ValueError):
    """Raised when an uploaded file cannot be parsed as CSV."""


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    if not data:
        raise DatasetReadError("The uploaded file is empty.")
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetReadError("The CSV file has no columns or rows.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetReadError(f"The file is not a well-formed CSV: {exc}") from exc
    raise DatasetReadError(f"Unsupported text encoding: {last_error}")


# ------------------------------------------------------------------ import options


@dataclass
class ImportOptions:
    normalise_headers: bool = True
    trim_whitespace: bool = True
    lowercase_category: bool = True
    map_text_labels: bool = False  # explicit opt-in: "real"->1, "fake"->0


@dataclass
class ImportFeedback:
    renamed_columns: dict[str, str] = field(default_factory=dict)
    trimmed_cells: int = 0
    lowered_categories: int = 0
    mapped_labels: int = 0

    def messages(self) -> list[str]:
        out = []
        if self.renamed_columns:
            pairs = ", ".join(f"'{a}' → '{b}'" for a, b in self.renamed_columns.items())
            out.append(f"Normalised column headers: {pairs}.")
        if self.trimmed_cells:
            out.append(f"Trimmed surrounding whitespace in {self.trimmed_cells:,} cells.")
        if self.lowered_categories:
            out.append(f"Lower-cased {self.lowered_categories:,} category values.")
        if self.mapped_labels:
            out.append(f"Mapped {self.mapped_labels:,} text labels to the 1 = Real / 0 = Fake convention.")
        return out


_TEXT_LABEL_MAP = {"real": "1", "true": "1", "fake": "0", "false": "0"}


def apply_import_options(df: pd.DataFrame, options: ImportOptions) -> tuple[pd.DataFrame, ImportFeedback]:
    out = df.copy()
    feedback = ImportFeedback()
    if options.normalise_headers:
        mapping = {}
        for column in out.columns:
            clean = re.sub(r"\s+", "_", str(column).strip().lower())
            if clean != column:
                mapping[column] = clean
        if mapping:
            out = out.rename(columns=mapping)
            feedback.renamed_columns = mapping
    if options.trim_whitespace:
        for column in out.columns:
            if pd.api.types.is_string_dtype(out[column]) or out[column].dtype == object:
                stripped = out[column].astype(str).str.strip()
                feedback.trimmed_cells += int((stripped != out[column].astype(str)).sum())
                out[column] = stripped
    if options.lowercase_category and "category" in out.columns:
        lowered = out["category"].astype(str).str.lower()
        feedback.lowered_categories = int((lowered != out["category"].astype(str)).sum())
        out["category"] = lowered
    if options.map_text_labels and "label" in out.columns:
        original = out["label"].astype(str)
        mapped = original.str.strip().str.lower().map(_TEXT_LABEL_MAP)
        mask = mapped.notna()
        feedback.mapped_labels = int(mask.sum())
        out.loc[mask, "label"] = mapped[mask]
    return out, feedback


# ------------------------------------------------------------------ profiling


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Descriptive statistics of a raw or cleaned dataset."""
    columns = [str(c) for c in df.columns]
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in columns]
    profile: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": columns,
        "missing_columns": missing_columns,
        "missing_values": {},
        "empty_title_and_text": 0,
        "duplicates": 0,
        "conflicting_labels": 0,
        "label_counts": {},
        "category_counts": {},
        "invalid_labels": 0,
        "invalid_categories": 0,
        "coverage": {},
    }
    for column in REQUIRED_COLUMNS:
        if column in df.columns:
            profile["missing_values"][column] = int(_blank(df[column]).sum())
    if {"title", "text"}.issubset(df.columns):
        profile["empty_title_and_text"] = int((_blank(df["title"]) & _blank(df["text"])).sum())
        key = (
            df["title"].astype(str).str.strip().str.lower()
            + "\u241f"
            + df["text"].astype(str).str.strip().str.lower()
        )
        profile["duplicates"] = int(key.duplicated().sum())
        if "label" in df.columns:
            labels_per_key = pd.DataFrame({"k": key, "l": df["label"].astype(str).str.strip()})
            nunique = labels_per_key.groupby("k")["l"].nunique()
            profile["conflicting_labels"] = int((nunique > 1).sum())
    if "label" in df.columns:
        labels = df["label"].astype(str).str.strip()
        profile["label_counts"] = {str(k): int(v) for k, v in labels.value_counts().items()}
        profile["invalid_labels"] = int((~labels.isin(["0", "1"])).sum())
    if "category" in df.columns:
        categories = df["category"].astype(str).str.strip()
        profile["category_counts"] = {str(k): int(v) for k, v in categories.value_counts().items()}
        profile["invalid_categories"] = int((~categories.isin(CATEGORIES)).sum())
    if {"label", "category"}.issubset(df.columns):
        labels = df["label"].astype(str).str.strip()
        categories = df["category"].astype(str).str.strip()
        coverage: dict[str, dict[str, int]] = {}
        for category in CATEGORIES:
            in_cat = labels[categories == category]
            coverage[category] = {"0": int((in_cat == "0").sum()), "1": int((in_cat == "1").sum())}
        profile["coverage"] = coverage
    return profile


def real_fake_counts(profile: dict[str, Any]) -> tuple[int, int]:
    counts = profile.get("label_counts", {})
    return int(counts.get("1", 0)), int(counts.get("0", 0))


# ------------------------------------------------------------------ validation report


def normalise_report(report: Any) -> dict[str, Any]:
    """Map a backend validation report onto the fields the UI renders.

    The exact report schema is an open item in interface.md, so this is
    deliberately tolerant: known keys are surfaced, everything else is kept
    under ``extra`` and shown verbatim.
    """
    if report is None:
        report = {}
    if not isinstance(report, dict):
        report = getattr(report, "__dict__", {"value": str(report)})
    errors = report.get("errors") or []
    warnings = report.get("warnings") or []
    if isinstance(errors, str):
        errors = [errors]
    if isinstance(warnings, str):
        warnings = [warnings]
    errors = [e if isinstance(e, str) else json.dumps(e, default=str) for e in errors]
    warnings = [w if isinstance(w, str) else json.dumps(w, default=str) for w in warnings]
    if "is_valid" in report:
        is_valid = bool(report["is_valid"])
    elif "valid" in report:
        is_valid = bool(report["valid"])
    else:
        is_valid = not errors
    known = {"errors", "warnings", "is_valid", "valid", "row_issues"}
    return {
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "row_issues": list(report.get("row_issues") or []),
        "extra": {k: v for k, v in report.items() if k not in known},
    }


# ------------------------------------------------------------------ local storage


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-").lower()
    return slug[:60] or "dataset"


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    digest = hashlib.sha1(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values.tobytes())
    return digest.hexdigest()[:10]


@dataclass
class StoredDataset:
    slug: str
    name: str
    source_filename: str
    size_bytes: int
    created_at: str
    updated_at: str
    manual_additions: int = 0

    @property
    def folder(self) -> Path:
        return DATASET_STORE_DIR / self.slug


class DatasetStore:
    """Datasets uploaded through the UI, kept under ``data/local/datasets``.

    ``original.csv`` keeps the file exactly as uploaded; ``working.csv`` is
    the original plus manually added labelled rows.
    """

    def __init__(self, root: Path = DATASET_STORE_DIR) -> None:
        self.root = root

    def _meta_path(self, slug: str) -> Path:
        return self.root / slug / "meta.json"

    def list(self) -> list[StoredDataset]:
        if not self.root.exists():
            return []
        items = []
        for meta in sorted(self.root.glob("*/meta.json")):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                items.append(StoredDataset(**data))
            except (OSError, ValueError, TypeError):
                continue
        items.sort(key=lambda d: d.updated_at, reverse=True)
        return items

    def get(self, slug: str) -> StoredDataset | None:
        path = self._meta_path(slug)
        if not path.exists():
            return None
        try:
            return StoredDataset(**json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None

    def unique_slug(self, name: str) -> str:
        base = slugify(name)
        slug, n = base, 2
        while (self.root / slug).exists():
            slug, n = f"{base}-{n}", n + 1
        return slug

    def create(self, name: str, source_filename: str, raw_bytes: bytes, working: pd.DataFrame) -> StoredDataset:
        slug = self.unique_slug(name)
        folder = self.root / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "original.csv").write_bytes(raw_bytes)
        working.to_csv(folder / "working.csv", index=False)
        now = datetime.now().isoformat(timespec="seconds")
        record = StoredDataset(slug, name.strip() or slug, source_filename, len(raw_bytes), now, now)
        self._write_meta(record)
        return record

    def load_working(self, slug: str) -> pd.DataFrame:
        return pd.read_csv(self.root / slug / "working.csv", dtype=str, keep_default_na=False)

    def append_row(self, slug: str, row: dict[str, str]) -> StoredDataset:
        record = self.get(slug)
        if record is None:
            raise KeyError(f"Unknown dataset '{slug}'.")
        working = self.load_working(slug)
        working = pd.concat([working, pd.DataFrame([row])], ignore_index=True)
        working.to_csv(self.root / record.slug / "working.csv", index=False)
        record.manual_additions += 1
        record.updated_at = datetime.now().isoformat(timespec="seconds")
        self._write_meta(record)
        return record

    def delete(self, slug: str) -> None:
        folder = self.root / slug
        if folder.exists() and folder.resolve().parent == self.root.resolve():
            shutil.rmtree(folder)

    def _write_meta(self, record: StoredDataset) -> None:
        self._meta_path(record.slug).write_text(json.dumps(record.__dict__, indent=2), encoding="utf-8")
