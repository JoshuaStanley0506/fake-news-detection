# Fake News Detection System — Progress Tracker

Update this file after completing each phase. Detailed task checkboxes are maintained in [member1.md](member1.md) and [member2.md](member2.md). This file tracks shared phase status and results. Member 1 (teammate) owns the backend; Member 2 (Chiranthan) owns the frontend. Work in parallel using [interface.md](interface.md).

| Phase | Task | Owner | Status | PR / Evidence |
|---|---|---|---|---|
| 1 | Project initialization | Member 1 (teammate) | In progress | [Published Phase 1 branch](https://github.com/JoshuaStanley0506/fake-news-detection/tree/39d587572025018774a4de833c50ee5d26bdc586). Contract review pending. |
| 2 | Dataset collection and validation | Member 1 (teammate) | Completed | [Dataset validation report](datasets.md). FakeNewsAMT has 480 clean rows with both labels in general and sports. |
| 3 | Preprocessing and TF-IDF | Member 1 (teammate) | Not started | — |
| 4 | ML training and prediction engine | Member 1 (teammate) | Not started | — |
| 5 | Evaluation and algorithm comparison | Member 1 (teammate) | Not started | — |
| 6 | Streamlit frontend | Member 2 (Chiranthan) | Not started | — |
| 7 | Training and model management integration | Member 2 (Chiranthan) | Not started | — |
| 8 | Testing and bug fixes | Both (Member 2 leads) | Not started | — |
| 9 | Documentation and demonstration | Both (Member 2 leads) | Not started | — |

**Overall progress:** 1/9 phases completed. Phase 2 is complete. Phase 1 is awaiting agreement on the proposed interface.

## Status legend

Not started / In progress / Blocked / In review / Completed

## Current blockers and decisions

| Item | Owner | Status |
|---|---|---|
| Select suitable labelled general and sports datasets | Member 1 (teammate) | FakeNewsAMT selected. PolitiFact validated separately. |
| Agree on backend/frontend interface (`interface.md`) | Both | Draft examples and open interface decisions ready for Member 2 review |
| Generate `frontend_prompt.md` after backend tests pass | Member 1 | Pending |
| Integrate existing UI with completed backend | Member 2 | Pending |
| Agree on repository and branch setup | Both | Phase 1 pushed to `feature/ml-backend`. Team confirmation pending. |

## Feature acceptance checklist

Mark complete only after testing the actual implementation. These are planning requirements, not claims of completed work.

| Feature | Owner | Status |
|---|---|---|
| General and sports labelled dataset; upload, validation and record addition | Both | Not started |
| Actual local manual training and retraining: LR, NB, Linear SVM | Both | Not started |
| Accuracy, precision, recall, F1, confusion matrix and algorithm evaluation | Both | Not started |
| Paste headline or full article and select fitted model | Member 2 | Not started |
| Analyse News and Clear Input buttons | Member 2 | Not started |
| Real/Fake prediction and honest confidence visualization | Both | Not started |
| Side-by-side predictions from three trained models | Both | Not started |
| Persistent local prediction history and separate clear-history action | Member 2 | Not started |
| Local model save/load/list/delete | Both | Not started |
| Unseen genuine/fabricated news tests in both domains | Both | Not started |
| Backend handoff prompt generated from actual implementation | Member 1 | Not started |
| End-to-end integration, no mocks, fully local operation | Both | Not started |

## Model evaluation log

Record actual measured results using the same evaluation split. Do not enter estimated metrics.

| Algorithm | Dataset version | Accuracy | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|---|
| Logistic Regression | — | — | — | — | — | — |
| Multinomial Naive Bayes | — | — | — | — | — | — |
| Linear SVM | — | — | — | — | — | — |

## Development log

| Date | Member | Completed work | Tests / PR | Next task |
|---|---|---|---|---|
| 2026-12-12 | Member 1 | Created the private repository, backend branch, Python environment and scaffold. Added draft interface examples. | Linux Python 3.14 dependency and import checks passed. CSV and JSON examples parsed successfully. | Review the proposed interface with Member 2. |
| 2026-12-12 | Member 1 | Prepared the FakeNewsAMT corpus and audited PolitiFact headlines. Recorded source labels and exclusions. | Four validator tests passed. Both exported corpora were checked against the backend schema. | Use story groups for the Phase 3 split and check for near-duplicates. |
