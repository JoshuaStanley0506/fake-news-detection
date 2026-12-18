# Fake News Detection System — Member 2 Tasks

**Course:** 5th Semester ISMLA  
**Team:** Two members  
**Scope:** General and sports news, binary Real/Fake classification  
**Execution:** Local Streamlit application; no deployment, external APIs or GPU required.

## Your assignment

**Member 2:** Streamlit UI, integration and testing  
**Your branch:** `feature/streamlit-ui`

Member 2 is Chiranthan (frontend); Member 1 is your teammate (backend). Member 1 owns the dataset, preprocessing, model training engine and evaluation functions. Start in parallel using the shared proposed [interface.md](interface.md). Develop with clearly marked mock fixtures if necessary, isolated from production code, then replace all mocks with real backend calls before the demo. Do not wait for the backend to be completed. After backend completion, use Member 1’s generated `frontend_prompt.md` to integrate your existing UI rather than rebuild it.

Both members share final documentation, integration review and viva preparation. Update your task checkboxes here as work progresses.

## Part 2 — Member 2: Frontend and Integration

### Phase 6 — Streamlit frontend
- [x] Build a clean, professional dashboard and navigation.
- [x] Create Dataset Management page for CSV upload, preview, statistics and adding labelled records.
- [x] Create Model Training page with algorithm, split ratio and random state controls.
- [x] Create Model Evaluation page with metric cards, confusion matrix and comparison charts.
- [x] Create News Detection page with a large multiline text box for pasting a headline or full news article, plus an optional separate headline field.
- [x] Add a trained-model selector, **Analyse News** button and **Clear Input** button. Clear Input resets inputs and current results, not stored history.
- [x] Show the predicted Real/Fake label, selected model and confidence percentage with a readable visual bar only when a real predicted-class probability is available. Otherwise show an explicitly labelled decision score or “Confidence unavailable”.
- [x] Add **Compare All Models** mode showing predictions for Logistic Regression, Multinomial Naive Bayes and Linear SVM side by side, with separate scores where supported. Clearly mark untrained/unavailable models; never fabricate results or silently train during prediction.
- [x] Add a local Prediction History section with timestamp, news input/preview, algorithm/model ID, predicted label and optional confidence/score. Allow viewing and clearing history separately from clearing the input.
- [x] Create Model Management page with local model listing and actions.

### Phase 7 — Manual training and model management integration
- [ ] Connect dataset upload and validation to the backend.
- [ ] Connect Train Model button to actual ML training (not a pretrained model).
- [ ] Display progress/status, errors and real evaluation results.
- [ ] Connect Analyse News and Compare All Models to the actual fitted pipelines using the agreed backend contract. Validate that at least one text field is non-empty.
- [ ] Persist prediction history locally (JSON Lines is the proposed format) across app restarts. Keep history files out of Git, handle missing/corrupt files gracefully and confirm before clearing history. Store only genuine results, one per successful model prediction; comparison results share a request ID.
- [ ] Preserve Streamlit session state for the selected dataset, models and current prediction results. Do not retrain on ordinary UI reruns.
- [ ] Implement saving, loading, deleting and retraining local models.
- [ ] Persist model metadata and metrics for comparison.
- [ ] Handle missing models, invalid datasets and incompatible inputs gracefully.

### Phase 8 — Testing and bug fixes
- [ ] Test the complete workflow from CSV upload to prediction.
- [ ] Test all three algorithms and configurable train/test splits.
- [ ] Verify retraining and saved-model loading work after restarting the app.
- [ ] Test invalid CSVs, empty inputs and missing labels.
- [ ] Test genuine and fabricated headlines and full articles not included in training, covering both general and sports news. Record actual predictions, including any mistakes.
- [ ] Test Analyse News, model selection and Clear Input (history remains intact).
- [ ] Test confidence visualization and SVM fallback; ensure scores are not mislabelled as percentages.
- [ ] Test Compare All Models with all three fitted models and with one or more missing models.
- [ ] Test local prediction history persistence after restart, comparison grouping and separate clear-history action.
- [ ] Confirm no mock predictions, dummy metrics or placeholder results appear in the final app.
- [ ] Ensure the UI clearly distinguishes ML predictions from factual verification.
- [ ] Run backend and integration tests with Member 1 and resolve issues.

### Phase 9 — Documentation and demonstration
- [ ] Complete README with installation and local execution instructions.
- [ ] Document algorithms, architecture, datasets and limitations.
- [ ] Include actual model evaluation results and screenshots.
- [ ] Prepare final demonstration: upload dataset → train each model → evaluate → paste real/fake headlines and articles → Analyse News → Compare All Models → Clear Input → view history → save/load models → restart and verify persistence.
- [ ] Both members review the complete project and prepare for viva questions.

**Part 2 deliverable:** Fully functional local Streamlit application integrated with the ML backend, tested and documented.

## Parallel development and backend handoff

- [ ] Agree on the proposed [interface.md](interface.md) with Member 1 before implementing integrations.
- [ ] Build page layouts and interaction flows independently on `feature/streamlit-ui`; keep mock fixtures clearly separated from production code.
- [ ] When Member 1 finishes, obtain the completed backend and generated `frontend_prompt.md`.
- [ ] Give Codex the handoff prompt and this file; ask it to inspect and preserve the existing frontend and use the actual verified backend functions.
- [ ] Combine branches on `integration/backend-frontend` only with approval; run backend and UI tests together. Do not reset, overwrite, push or merge existing work without permission.

## Git workflow

- Member 1: `feature/ml-backend`
- Member 2: `feature/streamlit-ui`
- Integration: `integration/backend-frontend`
- [ ] Check `git status` before changes; create or switch to your feature branch safely.
- [ ] Review changes through pull requests before merging into `main`. Do not push or merge without explicit permission.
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
- News Detection accepts pasted headlines/full articles; Analyse News and Clear Input work.
- Confidence visualization is honest and simultaneous three-model comparison is functional.
- Local prediction history survives app restarts and can be cleared independently.
- Final UI contains no mocks, fabricated metrics or dummy predictions.
- No deployment, paid APIs or deep learning is required.
- The project does not claim to independently verify facts: TF-IDF classifiers learn statistical patterns and can misclassify factually false claims.
