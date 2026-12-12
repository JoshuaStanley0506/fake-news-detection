# Backend and frontend interface

The Python interfaces below are implemented on `feature/ml-backend`. Chiranthan owns the Streamlit interface and history persistence. The backend interface and proposed history format are ready for joint review.

## Dataset and training

| Import | Call and result |
| --- | --- |
| `src.dataset` | `validate_dataset(data)` returns a clean DataFrame and a validation report. |
| `src.splitting` | `split_news(data, *, test_size=0.20, random_state=42, story_groups=None)` returns a `NewsSplit` with `train`, `test`, and `report`. |
| `src.training` | `train_model(data, algorithm, test_size=0.20, random_state=42, *, story_groups=None)` returns `(pipeline, metrics, metadata)`. |
| `src.training` | `train_all_models(data, test_size=0.20, random_state=42, *, story_groups=None)` returns a dictionary of those tuples by algorithm, all using the same split. |

Pass a pandas DataFrame with `title`, `text`, `category` and `label`. Supply at least one text field, category `general` or `sports`, and label `0` (Fake) or `1` (Real). The validator raises `ValueError` for missing or duplicate column names. It returns counts for invalid, blank, duplicate and conflicting records, `class_counts` by category and label, and `missing_category_labels`. The cleaned frame index gives zero-based positions in the original input, so align any provenance or story groups to those positions.

Use `logistic_regression`, `naive_bayes` (MultinomialNB), or `linear_svm` (LinearSVC) as the algorithm key. Supported test fractions are 0.10, 0.20 and 0.30. The seed is an integer from 0 through 4294967295. Pass the aligned `story_group` values from `fakenewsamt_provenance.csv` whenever training on FakeNewsAMT. The splitter groups related records and checks label and category coverage in both sets. It raises `ValueError` if it cannot construct a qualifying split. Grouped row counts may round away from the requested ratio. Training expects validated data and fits TF-IDF on training rows only.

Metrics include `accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`, `sample_count`, `training_duration_seconds`, and `per_category`. Binary metrics use positive label 1. Confusion matrices use actual rows and predicted columns, both ordered `[0, 1]`. The `per_category` dictionary includes categories that have both labels in the test set and omits training duration. Metadata contains `model_id`, `algorithm`, `dataset_version` (SHA-256 of the canonical input CSV), `test_size`, `random_state`, `trained_at` (UTC ISO 8601), `split`, and `metrics`. The split report includes requested and actual test fraction, train/test rows and groups, and duplicate counts.

## Prediction

Import `predict_news(pipeline, title="", text="")` and `compare_predictions(models, title="", text="")` from `src.prediction`. For comparison, pass a dictionary keyed by algorithm whose values are the selected fitted pipelines. The functions accept a headline, article, or both, and raise `ValueError` for blank input. Model IDs come from the fitted pipelines.

A successful result is a dictionary of this shape. The values are illustrative.

```json
{
  "status": "ok",
  "model_id": "logistic_regression-example",
  "algorithm": "logistic_regression",
  "label": 1,
  "label_text": "Real",
  "probability": 0.82,
  "decision_score": null
}
```

Logistic Regression and Naive Bayes return the fitted estimator’s probability for the predicted class. Linear SVM returns a raw decision score where positive values favor Real, and `probability` is null. Only use a confidence bar or percentage when `probability` has a value. Model confidence describes the model’s output and does not establish factual accuracy.

Compare mode returns one result per algorithm. An unavailable or invalid pipeline produces an isolated entry such as `{"algorithm":"linear_svm","status":"missing","message":"Train or load this model first."}` or `{"algorithm":"linear_svm","status":"error","message":"..."}`. Prediction never trains a model.

## Local model storage

Import these functions from `src.model_store`.

| Call | Result |
| --- | --- |
| `save_model(pipeline, metadata, path=None)` | `Path` to the signed Joblib artifact, defaulting to `models/<model_id>.joblib`. Optional paths must identify that filename in the local model directory. |
| `load_model(path)` | `(pipeline, metadata)` from an authenticated local artifact. Accepts a filename or a path in the local model directory. |
| `list_models()` | List of saved model metadata, newest first. Invalid or unauthenticated artifacts are skipped. |
| `delete_model(model_id)` | Returns `None` after deleting an authenticated local artifact. |

Handle `ValueError` for invalid paths, metadata, or signatures, and `OSError` for filesystem errors such as missing files. Build the selector from `list_models()` and keep the saved filename derived from `model_id`. The signer's key is created locally in `models/` and is needed to access those artifacts after a restart. Use the same Python and dependencies for saved models and offer retraining when a version change makes a model incompatible. The application should accept CSV uploads only for datasets and load models through the local selector.

## History and UI behavior

Chiranthan owns Streamlit state and persistence. Proposed history path is `data/local/prediction_history.jsonl`. Store one record per successful prediction with `request_id`, ISO 8601 `timestamp`, `news_title`, `news_text` or a preview, `model_id`, `algorithm`, `label`, `probability` and `decision_score`. Share a request ID across successful comparisons. The team still needs to agree on whether to save full article bodies or previews.

Use an optional headline field and a multiline input on News Detection. **Analyse News** calls a selected fitted model or compares the three fitted models. **Clear Input** resets only fields and the current result. A separate confirmed **Clear History** action clears the persisted history. Display validation and model errors in the UI. See [frontend_prompt.md](frontend_prompt.md) for the integration handoff and [evaluation.md](evaluation.md) for the measured backend results.
