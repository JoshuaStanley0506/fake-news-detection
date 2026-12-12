"""Local prediction history (frontend-owned, see interface.md).

Records are stored as JSON Lines, one record per successful model
prediction. Comparison predictions share a ``request_id``. Missing files
yield an empty history; corrupt lines are skipped and counted.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from frontend.config import HISTORY_PREVIEW_CHARS

HISTORY_FIELDS = (
    "request_id",
    "timestamp",
    "news_title",
    "news_text",
    "news_preview",
    "model_id",
    "algorithm",
    "label",
    "probability",
    "decision_score",
)


@dataclass
class HistoryLoadResult:
    records: list[dict[str, Any]] = field(default_factory=list)
    corrupt_lines: int = 0
    error: str | None = None


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def make_preview(title: str, text: str, limit: int = HISTORY_PREVIEW_CHARS) -> str:
    source = (title or "").strip() or (text or "").strip()
    source = " ".join(source.split())
    return source if len(source) <= limit else source[: limit - 1].rstrip() + "…"


def build_records(
    request_id: str,
    title: str,
    text: str,
    results: Iterable[dict[str, Any]],
    *,
    is_mock: bool = False,
) -> list[dict[str, Any]]:
    """Turn backend prediction results into history records.

    Only results with ``status == "ok"`` are recorded; missing or failed
    models are never written to history.
    """
    timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    records = []
    for result in results:
        if not isinstance(result, dict) or result.get("status") != "ok":
            continue
        record = {
            "request_id": request_id,
            "timestamp": timestamp,
            "news_title": title or "",
            "news_text": text or "",
            "news_preview": make_preview(title, text),
            "model_id": result.get("model_id"),
            "algorithm": result.get("algorithm"),
            "label": result.get("label"),
            "probability": result.get("probability"),
            "decision_score": result.get("decision_score"),
        }
        if is_mock:
            record["mock"] = True
        records.append(record)
    return records


def append_records(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_history(path: Path) -> HistoryLoadResult:
    result = HistoryLoadResult()
    if not path.exists():
        return result
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    result.corrupt_lines += 1
                    continue
                if not isinstance(record, dict) or "timestamp" not in record:
                    result.corrupt_lines += 1
                    continue
                result.records.append(record)
    except OSError as exc:
        result.error = f"Could not read history file: {exc}"
    result.records.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
    return result


def clear_history(path: Path) -> None:
    if path.exists():
        path.unlink()
