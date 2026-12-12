# Phase 2 dataset sources and validation

## Selected datasets

**FakeNewsAMT v1.1** is the main English corpus. The authors report verifying the legitimate stories against multiple sources and using Mechanical Turk to collect fabricated counterparts based on those stories. The archive encodes labels in the folder and filename. Map `legit` to `1` (Real) and `fake` to `0` (Fake). Map the `sports` filename prefix to `sports` and the five other documented topics (business, education, entertainment, politics, and technology) to `general`. The researcher's downloads page states that its data is released under the GNU GPL and does not specify a version. [Author’s release and licence statement](https://web.eecs.umich.edu/~mihalcea/downloads.html#FakeNews), [COLING paper, Section 3.1](https://aclanthology.org/C18-1287/)

**FakeNewsNet PolitiFact** is a separate English headline-only corpus for a general-news evaluation later. The source publishes separate files for Real and Fake. Use those file labels and map the political headlines to `general`. The repository describes limits on distributing publisher content and social data, and provides no explicit licence for the released CSVs. Keep the actual files local for course research. [Upstream README at the audited revision](https://github.com/KaiDMML/FakeNewsNet/tree/654361e1c8d5baa751baf1dac5032df621652280#fakenewsnet), [dataset paper](https://arxiv.org/abs/1809.01286)

**BEN-FND v1** was assessed as an alternative. Its 16,349 rows included 8,883 tagged English after trimming and case-folding the language field. Only nine of those were tagged Sports and all nine were labeled Real. It was excluded from the prepared corpora. The publisher states that CC0 covers its curation work and the original texts retain their publishers' copyright. The local CSV matched the publisher’s SHA-256, `3d7e2137799faa6812d729d1792d674668ff6d6ba7f84313d4954ec0a32eecb2`. [BEN-FND release and licence scope](https://data.mendeley.com/datasets/cxxpmb8ykh/1)

## Validation results

| Prepared corpus | Input rows | Clean rows | General Real | General Fake | Sports Real | Sports Fake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FakeNewsAMT | 480 | 480 | 200 | 200 | 40 | 40 |
| PolitiFact headline audit | 1,056 | 981 | 555 | 426 | 0 | 0 |

- Both exports have exactly `title,text,category,label`, with binary integer labels. Neither source had invalid or missing labels, invalid categories, or rows with both text fields blank.
- FakeNewsAMT had zero exact duplicates or conflicting labels. A first line followed by a blank line was treated as a headline. In 50 files without that boundary, the entire input was kept in `text` and `title` was left empty.
- PolitiFact had 71 redundant copies with matching labels and two headline groups with opposing labels. All four rows in those groups were excluded. PolitiFact has no article body in the release used here.
- Exact duplicate checks ignore Unicode presentation variants, case, and repeated whitespace. They compare article bodies when available and headlines for headline-only records. At training time, Phase 3 removes redundant same-label/category near matches using hashed word trigrams with cosine similarity of at least 0.85. Related stories and near matches stay in the same split. See [evaluation.md](evaluation.md) for split counts.

## Reproduce locally

Place the source files in `data/raw/` using these filenames. Keep the ZIP intact.

| Local filename | Download | SHA-256 |
| --- | --- | --- |
| `fakeNewsDatasets.zip` | [University of Michigan archive v1.1](https://web.eecs.umich.edu/~mihalcea/downloads/fakeNewsDatasets.zip) | `649dd52b0378b0f95a68afd4e55cfe8e3c70a6bd9d647e10194ebb69fb562f77` |
| `politifact_fake.csv` | [FakeNewsNet pinned Fake CSV](https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/654361e1c8d5baa751baf1dac5032df621652280/dataset/politifact_fake.csv) | `abe7fe7aad801b1e2ab5fc963cbd0881d9670190262ae3df85e91c3380bd004c` |
| `politifact_real.csv` | [FakeNewsNet pinned Real CSV](https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/654361e1c8d5baa751baf1dac5032df621652280/dataset/politifact_real.csv) | `2500f86a7addca0f59fe8cf089c0f802d3eca6980f53538992b3b0e9687dbae0` |

From the repository root, run `.venv/bin/python -m src.prepare_datasets` on Linux/macOS or `.\.venv\Scripts\python.exe -m src.prepare_datasets` on Windows. The command runs offline once the raw files are present. It writes these local files under `data/processed/`.

| Output | Purpose |
| --- | --- |
| `fakenewsamt.csv` | Main corpus with both classes in both categories |
| `fakenewsamt_provenance.csv` | Source file, original topic, and story group for each output row, in the same order |
| `politifact_headlines.csv` | Separate general-news headline corpus |
| `politifact_headlines_provenance.csv` | Upstream source ID for each output row, in the same order |
| `validation_report.json` | Machine-readable counts, exclusions, and coverage gaps |

All raw downloads and generated data files are Git-ignored. The backend exposes `from src.dataset import validate_dataset`. It returns the cleaned pandas DataFrame and a report with per-category counts, missing category/label pairs, invalid-row counts, and duplicate/conflict counts. The cleaned DataFrame index contains zero-based input positions so callers can align metadata.

## Limits for later evaluation

FakeNewsAMT contains 240 underlying story groups, including 40 sports groups. Keep each real/fake pair in the same split using the topic and numeric ID from its filename, and check for near-duplicates across groups. The sports samples are small and the fake examples are commissioned rewrites, so results measure performance on this benchmark. PolitiFact covers a different domain and input format. Keep it separate and check overlap before using it as an external evaluation set. [FakeNewsAMT study design](https://aclanthology.org/C18-1287/), [FakeNewsNet release](https://github.com/KaiDMML/FakeNewsNet/tree/654361e1c8d5baa751baf1dac5032df621652280#fakenewsnet)
