# Fake News Detection System — Progress Tracker

Update this file after completing each phase. Detailed task checkboxes are maintained in [member1.md](member1.md) and [member2.md](member2.md). This file tracks shared phase status and results. Member 1 (teammate) owns the backend; Member 2 (Chiranthan) owns the frontend. Work in parallel using [interface.md](interface.md).

| Phase | Task | Owner | Status | PR / Evidence |
|---|---|---|---|---|
| 1 | Project initialization | Member 1 (teammate) | In review | [Published Phase 1 setup](https://github.com/JoshuaStanley0506/fake-news-detection/tree/39d587572025018774a4de833c50ee5d26bdc586). Joint contract review pending. |
| 2 | Dataset collection and validation | Member 1 (teammate) | Completed | [Dataset validation report](datasets.md). FakeNewsAMT has 480 clean rows with both labels in general and sports. |
| 3 | Preprocessing and TF-IDF | Member 1 (teammate) | Completed | Grouped, stratified holdout and training-only TF-IDF verified at all three supported fractions. |
| 4 | ML training and prediction engine | Member 1 (teammate) | Completed | Three trainable classifiers, comparison and authenticated local model storage. Joint history-format review pending. |
| 5 | Evaluation and algorithm comparison | Member 1 (teammate) | Completed | [Measured evaluation results](evaluation.md) and [frontend handoff](frontend_prompt.md). |
| 6 | Streamlit frontend | Member 2 (Chiranthan) | Completed | All 7 pages on `feature/professional-frontend`; mock adapter removed during integration. |
| 7 | Training and model management integration | Member 2 (Chiranthan) | In review | `integration/backend-frontend` (local, not pushed): `frontend/services/backend.py` now delegates to `src` only. Joint review before merge pending. |
| 8 | Testing and bug fixes | Both (Member 2 leads) | In progress | 37 pytest tests pass on Windows (backend + frontend + adapter integration + end-to-end UI flow). Manual demo with FakeNewsAMT pending. |
| 9 | Documentation and demonstration | Both (Member 2 leads) | Not started | — |

**Overall progress:** 5/9 phases completed; integration in review. Phase 1 still awaits joint interface agreement.

## Status legend

Not started / In progress / Blocked / In review / Completed

## Current blockers and decisions

| Item | Owner | Status |
|---|---|---|
| Select suitable labelled general and sports datasets | Member 1 (teammate) | FakeNewsAMT selected. PolitiFact validated separately. |
| Agree on backend/frontend interface and history fields | Both | Implemented interface and proposed history schema ready for Member 2 review |
| Generate `frontend_prompt.md` after backend tests pass | Member 1 | Completed |
| Integrate existing UI with completed backend | Member 2 | Done locally on `integration/backend-frontend`; awaiting review, push and merge approval |
| History stores full article or preview | Both | Current UI stores a preview (`HISTORY_PREVIEW_CHARS`); confirm |
| Agree on repository and branch setup | Both | Phase 1 pushed to `feature/ml-backend`. Team confirmation pending. |

## Feature acceptance checklist

Mark complete only after testing the actual implementation. These are planning requirements, not claims of completed work.

| Feature | Owner | Status |
|---|---|---|
| General and sports labelled dataset; upload, validation and record addition | Both | Dataset and backend validation complete. UI pending. |
| Actual local manual training and retraining: LR, NB, Linear SVM | Both | Backend verified. UI pending. |
| Accuracy, precision, recall, F1, confusion matrix and algorithm evaluation | Both | Backend verified. UI pending. |
| Paste headline or full article and select fitted model | Member 2 | Not started |
| Analyse News and Clear Input buttons | Member 2 | Not started |
| Real/Fake prediction and honest confidence visualization | Both | Backend verified. UI pending. |
| Side-by-side predictions from three trained models | Both | Backend verified. UI pending. |
| Persistent local prediction history and separate clear-history action | Member 2 | Not started |
| Local model save/load/list/delete | Both | Backend verified. UI pending. |
| Unseen genuine/fabricated news tests in both domains | Both | Held-out backend smoke check complete. UI tests pending. |
| Backend handoff prompt generated from actual implementation | Member 1 | Completed |
| End-to-end integration, no mocks, fully local operation | Both | Automated flow test passes (train all → compare → history → clear input). Manual demo pending. |

## Model evaluation log

Record actual measured results using the same evaluation split. Do not enter estimated metrics.

| Algorithm | Dataset version | Accuracy | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|---|
| Logistic Regression | FakeNewsAMT v1.1 | 0.7917 | 0.7917 | 0.7917 | 0.7917 | 0.8192 s |
| Multinomial Naive Bayes | FakeNewsAMT v1.1 | 0.7917 | 0.8043 | 0.7708 | 0.7872 | 0.0806 s |
| Linear SVM | FakeNewsAMT v1.1 | 0.8125 | 0.8000 | 0.8333 | 0.8163 | 0.0665 s |

## Development log

| Date | Member | Completed work | Tests / PR | Next task |
|---|---|---|---|---|
| 2026-12-12 | Member 1 | Created the private repository, backend branch, Python environment and scaffold. Added draft interface examples. | Linux Python 3.14 dependency and import checks passed. CSV and JSON examples parsed successfully. | Review the proposed interface with Member 2. |
| 2026-12-12 | Member 2 | Built the 7-page Streamlit UI, centralized design system, bundled Inter fonts, local dataset/history persistence, and isolated `MockBackend` adapter on `feature/professional-frontend`. | `pytest tests/frontend -v` (17 passed); live browser inspection across all 7 pages. | Integrate `src` backend once Member 1 completes Phases 2–5 and `frontend_prompt.md`. |
| 2026-12-12 | Member 1 | Prepared the FakeNewsAMT corpus and audited PolitiFact headlines. Recorded source labels and exclusions. | Four validator tests passed. Both exported corpora were checked against the backend schema. | Use story groups for the Phase 3 split and check for near-duplicates. |
| 2026-12-12 | Member 1 | Completed preprocessing, model training and prediction, local model storage, evaluation, and frontend handoff. | 15 tests passed. All classifiers evaluated on the same 96-article holdout. | Review the interface and integrate the UI. |
| 2026-12-13 | Member 2 | Merged `feature/ml-backend` into local `integration/backend-frontend`. Replaced the mock with a thin `src` adapter: UI validation verdicts derived from the backend report, optional `story_group` CSV column passed to grouped splitting, signed metadata saved unchanged with UI labels in `data/local/model_annotations.json`. Removed `MockBackend`. | 37 pytest tests passed on Windows, including adapter integration and an end-to-end AppTest flow. | Joint review; manual demo on FakeNewsAMT; approve push/merge. |
