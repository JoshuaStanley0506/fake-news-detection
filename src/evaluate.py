"""Evaluate all backend classifiers on one local FakeNewsAMT split."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.splitting import TEST_FRACTIONS
from src.training import train_all_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--test-size", type=float, choices=TEST_FRACTIONS, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.data_dir / "fakenewsamt.csv", keep_default_na=False)
    provenance = pd.read_csv(args.data_dir / "fakenewsamt_provenance.csv", keep_default_na=False)
    results = train_all_models(data, args.test_size, args.random_state, story_groups=provenance["story_group"])
    first_metadata = next(iter(results.values()))[2]
    print(json.dumps({
        "dataset_version": first_metadata["dataset_version"],
        "split": first_metadata["split"],
        "metrics": {algorithm: result[1] for algorithm, result in results.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
