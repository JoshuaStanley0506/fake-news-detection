# Fake News Detection System — Shared Backend/Frontend Contract

**Status:** Proposed contract; both members must agree before coding. This is not a claim that the backend already exists. Member 1 (teammate) implements the ML backend; Member 2 (Chiranthan) implements the Streamlit UI. Both develop in parallel and update this document together when an interface changes.

## Common project rules

- Python, Pandas, NumPy, scikit-learn, TF-IDF, Streamlit, Joblib, Matplotlib/Seaborn; local Windows execution (`streamlit run app.py`). No deployment, external APIs, pretrained classifiers, LLMs or deep learning.
- General and sports news; binary classification. Canonical labels: integer `1` = Real, integer `0` = Fake. Check original dataset label definitions before conversion.
- ML predictions are not independent fact verification. Do not promise factual accuracy or fabricate results.
- Agree on package/import paths in the initial shared setup. Proposed backend package: `src/`; frontend entry: `app.py`. Keep frontend-specific files separate from backend modules. Use `feature/ml-backend` and `feature/streamlit-ui`; coordinate changes to shared files. Integrate on `integration/backend-frontend` after approval. No push or merge without explicit permission.

## Dataset contract

CSV columns: `title`, `text`, `category`, `label`. Category is `general` or `sports`; at least one of title/text must be non-empty. Both classes should be represented in both categories; report insufficient coverage. Preserve raw datasets, source and licence information. Reject invalid labels and report missing data/duplicates/conflicting labels. Remove duplicate or near-duplicate records before evaluation splitting. Fit TF-IDF only on the training split. Use the same held-out split for fair algorithm comparison.

## Proposed Python functions

Names and paths may be changed by mutual agreement, not unilaterally. Expose plain Python functions independent of Streamlit. The UI may use test fixtures matching these shapes until actual implementations are available.

| Function | Input | Expected return |
|---|---|---|
| `validate_dataset(data)` | Pandas DataFrame | Clean DataFrame, validation report |
| `train_model(data, algorithm, test_size, random_state)` | Validated DataFrame, algorithm key, test fraction, seed | Fitted pipeline, metrics dict, metadata dict |
| `predict_news(pipeline, title, text)` | Fitted pipeline, title string, article string | Prediction dict (below) |
| `compare_predictions(models, title, text)` | Map of algorithm keys to selected fitted models, same text | Per-algorithm predictions or explicit missing/error statuses |
| `save_model(pipeline, metadata, path)` | Fitted pipeline, metadata, approved local path | Saved artifact path |
| `load_model(path)` | Trusted local artifact path | Fitted pipeline, metadata |
| `list_models()` | None (agreed local model directory) | List of available model metadata |
| `delete_model(model_id)` | Valid existing model identifier | Success or clear error |

`algorithm` keys: `logistic_regression`, `naive_bayes` (MultinomialNB), `linear_svm` (LinearSVC). Test fractions: 0.30, 0.20, 0.10. Use a configurable integer random seed. Report impossible splits instead of silently changing parameters.

Metrics dict: `accuracy`, `precision`, `recall`, `f1` (0–1), `confusion_matrix` (2×2 with label order `[0, 1]`), `training_duration_seconds`; optional per-category metrics when enough samples exist. Document metric averaging (binary with positive label 1, or another agreed choice) consistently. Metadata includes model ID, algorithm key, dataset version, test fraction, random seed, training timestamp and metrics. Save the fitted TF-IDF and classifier together in one pipeline. Only load trusted local Joblib artifacts; do not accept arbitrary uploaded serialized models.

## Prediction result contract

A headline-only or article-only submission is valid. Reject both fields empty or whitespace-only. No retraining should occur during prediction or Streamlit reruns.

Example shape (illustrative values, not actual results):

```json
{
  "status": "ok",
  "model_id": "example-model",
  "algorithm": "logistic_regression",
  "label": 1,
  "label_text": "Real",
  "probability": 0.82,
  "decision_score": null
}
```

- `probability` is the probability of the predicted class if supported, otherwise null. A percentage/bar is allowed only for a genuine predicted-class probability. Probability is not factual certainty.
- `decision_score` is an optional raw classifier score (document its direction); do not label it a probability or a percentage. Linear SVM may have no probability.
- Compare mode returns one result per algorithm using already-trained models. Example missing entry: `{"algorithm":"linear_svm","status":"missing","message":"Train or load this model first."}`. Errors are isolated per model. Never fabricate absent results. Member 2 supplies selected model IDs/metadata to display and log if needed.

## Frontend behavior and local prediction history

Member 2 owns persistence of prediction history and UI session state. Use `data/local/prediction_history.jsonl` (or another mutually agreed local file path); exclude it from Git. Store one record per successful prediction with: `request_id`, `timestamp` (ISO 8601), `news_title`, `news_text` or preview, `model_id`, `algorithm`, `label`, `probability`, `decision_score`. Use the same request ID for comparison results. Handle missing/corrupt files gracefully. Do not record dummy results or missing models. History must persist across app restart; clear-history requires a distinct action and confirmation. No database or cloud service required.

News Detection: large multiline paste box, optional headline field, model selector, Analyse News, Clear Input, Compare All Models, Real/Fake result and honest confidence visualization, local prediction history. Clear Input resets text and current results without deleting history. Display helpful validation errors. Show model-comparison results side by side; allow training/loading missing models through the corresponding pages.

Other pages: Dashboard, Dataset Management, Model Training, Model Evaluation and Model Management. Upload/preview/validate CSV, add labelled records, train/retrain manually, display actual metrics and comparisons, save/load/delete models. Preserve selected dataset and models in session state.

## Parallel handoff and integration

1. Agree on this contract and initial shared repository structure before independent coding.
2. Member 1 develops and tests backend; Member 2 builds UI with clearly marked isolated mock fixtures if needed.
3. Member 1's Codex inspects completed backend and tests, updates this contract as agreed, and generates `frontend_prompt.md` with actual function paths, schemas, examples, limitations and test results; shares it with Member 2.
4. Member 2 uses that prompt to integrate the existing UI, preserving work. Remove mock execution paths from the final app.
5. Test the whole flow: CSV upload → train all three models → evaluate → paste unseen real/fake general and sports headlines/articles → analyse → compare → clear input → view history → save/load/delete models → restart and check persistence. Verify invalid input, missing models and probability/score handling.
6. Review integration together before approved merge. Update `progress.md` with actual results; do not claim tests or features passed without evidence.

## Phase 1 examples for review

One CSV row shows the proposed field names and types. It is a fictional fixture for discussing the interface.

```csv
title,text,category,label
City League posts Saturday fixtures,,sports,1
```

The same headline could be submitted with `title="City League posts Saturday fixtures"` and `text=""`. For article-only input, set `title=""` and pass the body in `text`. Whitespace-only input in both fields should raise a validation error.

An example `compare_predictions` return shows the three algorithm keys, a predicted-class probability, an unavailable model, and an SVM score. Model IDs, labels, and scores are illustrative fixtures.

```json
{
  "logistic_regression": {
    "status": "ok",
    "model_id": "example-lr",
    "algorithm": "logistic_regression",
    "label": 1,
    "label_text": "Real",
    "probability": 0.82,
    "decision_score": null
  },
  "naive_bayes": {
    "algorithm": "naive_bayes",
    "status": "missing",
    "message": "Train or load this model first."
  },
  "linear_svm": {
    "status": "ok",
    "model_id": "example-svm",
    "algorithm": "linear_svm",
    "label": 1,
    "label_text": "Real",
    "probability": null,
    "decision_score": 0.71
  }
}
```

## Phase 1 decisions for Chiranthan

| Decision | Proposal for review |
| --- | --- |
| Backend imports | Use `src.dataset` for dataset validation, `src.training` for training, `src.prediction` for single and comparison predictions, and `src.model_store` for model persistence. Keep `app.py` at the repository root. |
| Validation feedback | Confirm which fields the UI needs in the dataset validation report and how it should display row-level errors, duplicates, conflicting labels, and missing category/class coverage. |
| Model identity | Confirm how the UI passes the selected model ID alongside the fitted pipeline so the result and history entry refer to the same saved or newly trained model. |
| Prediction errors | Reject a blank submission before running any model. Confirm the per-model `status` and `message` fields the UI will read if a selected model fails during comparison. |
| Prediction history | Use `data/local/prediction_history.jsonl`. Confirm whether to save the article body or a preview and how long that preview should be. |
