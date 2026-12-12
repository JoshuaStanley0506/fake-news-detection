"""Deduplicate and split news records without breaking related story groups."""

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from src.dataset import CATEGORIES
from src.preprocessing import TOKEN_PATTERN, normalize_text

TEST_FRACTIONS = (0.10, 0.20, 0.30)
NEAR_DUPLICATE_SIMILARITY = 0.85
STRATA = pd.MultiIndex.from_product([CATEGORIES, (0, 1)])


@dataclass(frozen=True)
class NewsSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    report: dict


class _Groups:
    """Keep connected rows together, including transitive matches."""

    def __init__(self, size: int):
        self.parent = list(range(size))

    def root(self, index: int) -> int:
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def merge(self, left: int, right: int) -> None:
        self.parent[self.root(right)] = self.root(left)


def _near_duplicate_pairs(content: pd.Series):
    # Stateless shingles compare content without learning a corpus vocabulary.
    vectorizer = HashingVectorizer(
        token_pattern=TOKEN_PATTERN,
        ngram_range=(3, 3),
        binary=True,
        norm=None,
        alternate_sign=False,
    )
    shingles = vectorizer.transform(content)
    eligible = np.flatnonzero(shingles.getnnz(axis=1) >= 2)
    if len(eligible) < 2:
        return
    neighbors = NearestNeighbors(
        radius=1 - NEAR_DUPLICATE_SIMILARITY, metric="cosine", algorithm="brute"
    ).fit(shingles[eligible])
    for local_index, matches in enumerate(neighbors.radius_neighbors(return_distance=False)):
        for match in matches:
            if local_index < match:
                yield int(eligible[local_index]), int(eligible[match])


def _deduplicate(data: pd.DataFrame, story_groups) -> tuple[pd.DataFrame, np.ndarray, dict]:
    rows = data.reset_index(drop=True)
    row_strata = list(rows[["category", "label"]].itertuples(index=False, name=None))
    content = rows["text"].map(normalize_text)
    content = content.where(content.ne(""), rows["title"].map(normalize_text))
    if content.eq("").any():
        raise ValueError("Dataset has a row with no headline or body after text normalization.")

    duplicates = _Groups(len(rows))
    related = _Groups(len(rows))
    if story_groups is not None:
        supplied = pd.Series(story_groups, dtype="string").reset_index(drop=True).str.strip()
        if len(supplied) != len(rows) or supplied.fillna("").eq("").any():
            raise ValueError("Provide one non-empty story group for every input row.")
        for positions in supplied.groupby(supplied, sort=False).indices.values():
            for position in positions[1:]:
                related.merge(positions[0], position)

    exact_groups = content.groupby(content, sort=False).indices
    conflicts = set()
    for positions in exact_groups.values():
        if len(positions) < 2:
            continue
        if len({row_strata[position] for position in positions}) > 1:
            conflicts.update(positions)
        for position in positions[1:]:
            duplicates.merge(positions[0], position)
            related.merge(positions[0], position)

    near_pairs = 0
    for left, right in _near_duplicate_pairs(content):
        if content.iat[left] == content.iat[right]:
            continue
        near_pairs += 1
        related.merge(left, right)
        if row_strata[left] == row_strata[right]:
            duplicates.merge(left, right)

    keep = []
    seen = set()
    for position, stratum in enumerate(row_strata):
        key = (duplicates.root(position), stratum)
        if position not in conflicts and key not in seen:
            seen.add(key)
            keep.append(position)

    report = {
        "input_rows": len(rows),
        "duplicate_rows_removed": len(rows) - len(keep) - len(conflicts),
        "exact_conflict_rows_removed": len(conflicts),
        "near_duplicate_pairs": near_pairs,
    }
    return data.iloc[keep], np.asarray([related.root(position) for position in keep]), report


def _stratified_group_indices(rows, groups, test_size, random_state):
    # Count each label/category within each group, then score candidate group splits.
    group_ids, group_positions = np.unique(groups, return_inverse=True)
    strata_positions = STRATA.get_indexer(pd.MultiIndex.from_frame(rows[["category", "label"]]))
    group_counts = np.zeros((len(group_ids), len(STRATA)), dtype=int)
    np.add.at(group_counts, (group_positions, strata_positions), 1)
    totals = group_counts.sum(axis=0)
    observed = totals > 0
    if np.any((group_counts[:, observed] > 0).sum(axis=0) < 2):
        raise ValueError("Every observed category and label combination needs at least two story groups.")

    # Group counts round to whole groups. Try either adjacent size when they differ.
    exact_group_target = len(group_ids) * test_size
    sizes = {math.floor(exact_group_target), math.ceil(exact_group_target)}
    best_test = None
    best_score = math.inf
    for size in sorted(sizes):
        if size < 1 or size >= len(group_ids):
            continue
        candidates = GroupShuffleSplit(n_splits=256, test_size=size, random_state=random_state)
        for _, test_groups in candidates.split(group_ids, groups=group_ids):
            test_counts = group_counts[test_groups].sum(axis=0)
            if np.any(test_counts[observed] == 0) or np.any(test_counts[observed] == totals[observed]):
                continue
            stratum_error = np.abs(test_counts[observed] / totals[observed] - test_size).mean()
            size_error = abs(test_counts.sum() / len(rows) - test_size)
            score = stratum_error + size_error
            if score < best_score:
                best_score = score
                best_test = test_groups
            if score == 0:
                break
        if best_score == 0:
            break

    if best_test is None:
        raise ValueError(
            "Could not find a grouped split covering every observed category and label "
            "at the requested fraction."
        )
    test_mask = np.isin(group_positions, best_test)
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def split_news(
    data: pd.DataFrame,
    *,
    test_size: float = 0.20,
    random_state: int = 42,
    story_groups=None,
) -> NewsSplit:
    """Split validated data by label and category, keeping related rows together.

    Story groups, when supplied, align positionally with the input. Opposite-label
    near matches are kept together, while redundant same-label copies are removed.
    """
    if test_size not in TEST_FRACTIONS:
        raise ValueError("Choose a test fraction of 0.10, 0.20, or 0.30.")
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, Integral)
        or not 0 <= random_state < 2**32
    ):
        raise ValueError("Random state must be an integer from 0 through 4294967295.")
    missing = {"title", "text", "category", "label"}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(sorted(missing))}")
    if data.columns.has_duplicates:
        raise ValueError("Dataset column names must be unique.")
    if not data["category"].isin(CATEGORIES).all() or set(data["label"]) != {0, 1}:
        raise ValueError("Use validated data with general/sports categories and both binary labels.")

    rows, groups, report = _deduplicate(data, story_groups)
    if set(rows["label"]) != {0, 1}:
        raise ValueError("Both labels must remain after deduplication.")
    train_index, test_index = _stratified_group_indices(rows, groups, test_size, random_state)
    train, test = rows.iloc[train_index].copy(), rows.iloc[test_index].copy()

    report.update({
        "test_fraction_requested": test_size,
        "test_fraction_actual": len(test) / len(rows),
        "random_state": int(random_state),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_groups": int(np.unique(groups[train_index]).size),
        "test_groups": int(np.unique(groups[test_index]).size),
    })
    return NewsSplit(train, test, report)
