# Fake News Detection System — Member 1 Tasks

**Course:** 5th Semester ISMLA  
**Team:** Two members  
**Scope:** General and sports news, binary Real/Fake classification  
**Execution:** Local Streamlit application; no deployment, external APIs or GPU required.

## Your assignment

**Member 1:** ML backend, dataset and evaluation  
**Your branch:** `feature/ml-backend`

Member 1 is your teammate (backend); Member 2 is Chiranthan (frontend). Member 2 owns the Streamlit UI, integration and end-to-end testing. Both members can start in parallel using the proposed shared [interface.md](interface.md). Share the agreed contract and sample outputs early, and communicate any changes before implementation.

Both members share final documentation, integration review and viva preparation. Update your task checkboxes here as work progresses.

## Part 1 — Member 1: Machine Learning and Backend

### Phase 1 — Project initialization
- [x] Create GitHub repository and Python virtual environment.
- [x] Create project directories, requirements.txt, .gitignore and README.md.
- [x] Check `git status` before changes; create or switch to `feature/ml-backend` without overwriting existing work.
- [ ] Agree on `interface.md` with Member 2 before independent development; provide sample inputs and outputs. Do not push or merge without explicit permission.

The proposed contract now includes sample inputs and outputs for Member 2's review.

### Phase 2 — Dataset collection and validation
- [x] Find labelled real and fake news datasets covering general and sports news.
- [x] Record dataset sources, licences and label definitions.
- [x] Standardize columns: `title`, `text`, `category`, `label` (`1` = Real, `0` = Fake); verify original dataset label mappings rather than assuming them.
- [x] Verify both labels are represented in both categories.
- [x] Check missing values, duplicates, class balance and conflicting labels.
- [x] Document dataset limitations and avoid fabricating labels.

See [datasets.md](datasets.md) for the selected corpus, separate headline audit, and full validation results.

### Phase 3 — Preprocessing and feature extraction
- [ ] Clean text and combine headline/article text consistently.
- [ ] Implement stratified train/test splitting with configurable ratios and random state.
- [ ] Remove duplicate or near-duplicate articles before splitting; prevent data leakage.
- [ ] Implement TF-IDF using a scikit-learn pipeline fitted only on training data.
- [ ] Support the same preprocessing for training and prediction.

### Phase 4 — Model training and prediction engine
- [ ] Implement Logistic Regression, Multinomial Naive Bayes and Linear SVM.
- [ ] Implement configurable manual training through callable backend functions.
- [ ] Implement custom headline/article prediction, accepting either a headline or a full article (or both); reject blank/whitespace-only input.
- [ ] Return the predicted label, algorithm/model identifier and predicted-class probability where supported. Linear SVM may instead return a clearly labelled decision score or no confidence; never turn an uncalibrated score into a percentage.
- [ ] Support simultaneous predictions from three already-trained pipelines (Logistic Regression, Multinomial Naive Bayes, Linear SVM) for the same input. Return separate results and explicit per-model errors or missing-model statuses. Do not silently train on prediction.
- [ ] Save/load the complete fitted pipeline using Joblib, with metadata (model ID, algorithm, dataset version, split, seed, metrics, training timestamp). Restrict loading to trusted, locally generated artifacts.
- [ ] Expose local model listing and deletion functions for the UI; validate paths and model IDs.
- [ ] Agree on the prediction-history record format with Member 2. Member 2 owns local history persistence; the backend must return the data needed to record it.
- [ ] Add automated backend tests for all algorithms, empty input, comparison with missing models, probability/decision-score semantics, save/load/list/delete and unseen news inputs.

### Phase 5 — Model evaluation
- [ ] Calculate accuracy, precision, recall and F1-score.
- [ ] Generate confusion matrix and training duration.
- [ ] Compare algorithms using the same split and evaluation protocol.
- [ ] Report results separately for general and sports news where sample sizes permit.
- [ ] Provide backend outputs and documentation to Member 2.

**Part 1 deliverable:** Working, tested ML backend that can train, evaluate, predict, and save/load models independently of the UI.

## Mandatory final step — Generate the frontend handoff prompt using Codex

**Complete this step after Phases 1–5 are implemented and the backend tests pass. Member 1 is responsible for generating the prompt; Member 2 will use it in a separate Codex session to build or integrate the frontend already being developed in parallel.**

- [ ] Inspect the actual completed backend repository, including its directory structure, source files, dependencies, tests, dataset schema and documentation.
- [ ] Verify the actual callable functions, import paths, parameters, return types, errors, model artifacts and supported algorithms. Do not assume the proposed integration contract below exactly matches the finished code.
- [ ] Generate a complete, standalone, copy-paste-ready Codex prompt for Member 2 to integrate the existing frontend with the backend, or complete any unfinished frontend components.
- [ ] Save the generated prompt as `frontend_prompt.md` in the repository root and also output it in the Codex response so Member 1 can share it directly with Member 2.

### Instructions to Codex for the generated prompt

The frontend prompt must include:

1. The project objective, general and sports news scope, and current backend implementation status.
2. The actual repository tree, relevant file paths, callable backend interfaces, input/output schemas and short working usage examples.
3. Instructions to check Git status, preserve existing `feature/streamlit-ui` work; combine the completed backend and frontend on an agreed `integration/backend-frontend` branch only after approval. Do not reset or overwrite the frontend branch. Do not push or merge without explicit permission.
4. A clean, attractive, professional Streamlit UI with consistent spacing, clear navigation, responsive layouts, and readable charts and metric cards.
5. All agreed pages: Dashboard, Dataset Management, Model Training, Model Evaluation, News Detection and Model Management.
6. Functional CSV upload and validation, dataset statistics, labelled record addition, manual training and retraining, algorithm selection, configurable train/test split and random state, real metrics and confusion matrix, algorithm comparison, custom headline/article prediction, and local model save/load/delete actions. Use actual backend functions, not fabricated metrics, dummy predictions or pretrained substitutes.
7. Streamlit session state, useful training status indicators, validation and error handling, and model persistence across restarts where supported.
8. Honest prediction wording: probabilities only when supported; decision scores must not be presented as probabilities; the app must not claim to independently verify facts.
9. Local Windows setup and run instructions, required dependencies, automated integration tests, and a complete demonstration checklist. No cloud deployment, external APIs, LLMs or deep learning.
10. A News Detection page with a large pasteable text area (headline or full article), optional headline field, trained-model selector, **Analyse News** and **Clear Input** buttons, predicted Real/Fake label, confidence visualization (only for actual probabilities), and a **Compare All Models** mode showing Logistic Regression, Naive Bayes and Linear SVM results side by side. Missing models must be clearly flagged. Clear Input resets inputs and current results without deleting history.
11. Local prediction history with timestamp, news input or preview, model ID/algorithm, predicted label and optional probability/decision score; persist across app restarts, with a separate clear-history action. Use the agreed local file format without an external database.
12. Explicit instructions to preserve working backend behavior, avoid unnecessary refactoring and report any missing or incompatible interfaces before integrating them. Identify unimplemented features or blockers instead of inventing capabilities.

The handoff prompt must be specific to the **finished backend**, not a generic frontend template. Include actual verified test results and any remaining limitations. Member 1 must not implement the frontend as part of this handoff; only generate and save the prompt for Member 2.

**Handoff deliverable:** `frontend_prompt.md`, ready for Member 2 to paste into Codex after obtaining the completed backend.

## Shared integration contract

Use [interface.md](interface.md) as the shared proposed backend/frontend contract. Agree on exact names, types and schemas together before coding. Update the file when interfaces change; the final handoff must reflect the actual implementation.

## Git workflow

- Member 1: `feature/ml-backend`
- Member 2: `feature/streamlit-ui`
- Integration: `integration/backend-frontend`
- [ ] Review changes through pull requests before merging into `main`; do not push or merge without explicit permission.
- [ ] Do not commit virtual environments, caches or large model files.
- [ ] Coordinate changes to shared interfaces and dependencies.

## Local execution

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Definition of done

- Both general and sports news are supported with documented dataset coverage.
- All three ML algorithms can be trained locally through the UI.
- Real evaluation metrics and predictions come from actual trained models.
- Models can be saved, loaded, deleted and retrained.
- Single-model and three-model predictions work for pasted headlines/articles, with honest confidence display and missing-model handling.
- The frontend handoff prompt covers Analyse News, Clear Input, confidence visualization, model comparison and persistent local prediction history.
- No deployment, paid APIs or deep learning is required.
- The project does not claim to independently verify facts: TF-IDF classifiers learn statistical patterns and can misclassify factually false claims.
