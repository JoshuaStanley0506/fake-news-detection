"""Run the Phase 3 split and training-only TF-IDF on local FakeNewsAMT data."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.preprocessing import make_feature_pipeline
from src.splitting import TEST_FRACTIONS, split_news


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--test-size", type=float, choices=TEST_FRACTIONS, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.data_dir / "fakenewsamt.csv", keep_default_na=False)
    provenance = pd.read_csv(args.data_dir / "fakenewsamt_provenance.csv", keep_default_na=False)
    split = split_news(
        data,
        test_size=args.test_size,
        random_state=args.random_state,
        story_groups=provenance["story_group"],
    )
    features = make_feature_pipeline()
    train_matrix = features.fit_transform(split.train)
    test_matrix = features.transform(split.test)
    print(json.dumps({
        **split.report,
        "train_tfidf_shape": train_matrix.shape,
        "test_tfidf_shape": test_matrix.shape,
    }, indent=2))


if __name__ == "__main__":
    main()
