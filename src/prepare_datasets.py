"""Prepare and audit the Phase 2 datasets from local upstream downloads."""

import argparse
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from src.dataset import validate_dataset

AMT_PREFIX = "fakeNewsDatasets/fakeNewsDataset/"
AMT_ENTRY = re.compile(
    r"(fake|legit)/((biz|edu|entmt|polit|sports|tech)\d+)\.(fake|legit)\.txt"
)
AMT_LABELS = {"fake": 0, "legit": 1}
POLITIFACT_LABELS = {"fake": 0, "real": 1}


def load_fakenewsamt(archive_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map archive labels and topics and retain upstream story-group IDs."""
    records = []
    provenance = []
    story_labels: dict[str, set[int]] = {}
    with ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            if not member.startswith(AMT_PREFIX) or not member.endswith(".txt"):
                continue
            match = AMT_ENTRY.fullmatch(member.removeprefix(AMT_PREFIX))
            if match is None or match[1] != match[4]:
                raise ValueError(f"Unexpected FakeNewsAMT file: {member}")
            folder_label, story_id, topic, _ = match.groups()
            label = AMT_LABELS[folder_label]
            labels = story_labels.setdefault(story_id, set())
            if label in labels:
                raise ValueError(f"Repeated FakeNewsAMT story and label: {member}")
            labels.add(label)

            content = archive.read(member).decode("utf-8-sig").strip()
            first_line, _, remainder = content.partition("\n")
            if remainder.strip() and not remainder.split("\n", 1)[0].strip():
                title, text = first_line.strip(), remainder.strip()
            else:
                title, text = "", content
            category = "sports" if topic == "sports" else "general"
            records.append({"title": title, "text": text, "category": category, "label": label})
            provenance.append({"source_file": member, "source_topic": topic, "story_group": story_id})

    if len(story_labels) != 240 or any(labels != {0, 1} for labels in story_labels.values()):
        raise ValueError("Expected 240 original story IDs with one fake and one legitimate file each.")
    return pd.DataFrame(records), pd.DataFrame(provenance)


def load_politifact(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the headline-only PolitiFact subset of FakeNewsNet."""
    records = []
    provenance = []
    for source_label, label in POLITIFACT_LABELS.items():
        source = pd.read_csv(
            raw_dir / f"politifact_{source_label}.csv",
            usecols=["id", "title"],
            dtype="string",
            keep_default_na=False,
        )
        records.append(source[["title"]].assign(text="", category="general", label=label))
        provenance.append(source[["id"]].rename(columns={"id": "source_id"}))
    return pd.concat(records, ignore_index=True), pd.concat(provenance, ignore_index=True)


def write_dataset(name: str, source, output_dir: Path) -> dict:
    data, provenance = source
    clean, report = validate_dataset(data)
    clean.to_csv(output_dir / f"{name}.csv", index=False)
    provenance.loc[clean.index].to_csv(output_dir / f"{name}_provenance.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    amt = load_fakenewsamt(args.raw_dir / "fakeNewsDatasets.zip")
    politifact = load_politifact(args.raw_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = {
        "fakenewsamt": write_dataset("fakenewsamt", amt, args.output_dir),
        "politifact_headlines": write_dataset("politifact_headlines", politifact, args.output_dir),
    }
    report_json = json.dumps(reports, indent=2) + "\n"
    (args.output_dir / "validation_report.json").write_text(report_json, encoding="utf-8")
    print(report_json, end="")


if __name__ == "__main__":
    main()
