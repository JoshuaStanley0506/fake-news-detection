# Codex handoff for Chiranthan

Integrate my existing Streamlit frontend with the completed Python backend at [JoshuaStanley0506/fake-news-detection](https://github.com/JoshuaStanley0506/fake-news-detection). The course project classifies English general and sports news as Real or Fake using locally trained TF-IDF models. Check `git status` first and preserve my work on `feature/streamlit-ui`. Inspect `feature/ml-backend` and ask before combining branches on `integration/backend-frontend`. Ask before pushing or merging. Review the [backend contract](interface.md), [dataset documentation](datasets.md), and [measured evaluation](evaluation.md). Identify interface gaps or missing files before changing behavior. Keep working frontend pages and replace any test fixtures used at runtime with actual backend calls.

## Repository and callable API

The backend branch contains `src/dataset.py`, `src/preprocessing.py`, `src/splitting.py`, `src/prepare_datasets.py`, `src/prepare_features.py`, `src/training.py`, `src/prediction.py`, `src/model_store.py`, `src/evaluate.py`, `tests/`, `requirements.txt`, and the documentation above. `app.py` is the frontend entry point. The directories `data/raw/`, `data/processed/`, `data/local/`, and `models/` hold local files outside Git.

- `src.dataset.validate_dataset(data)` takes a pandas DataFrame with `title,text,category,label` and returns `(clean_frame, report)`. Require at least one populated text field, `general` or `sports`, and `0` (Fake) or `1` (Real). Show report fields such as `class_counts`, `missing_category_labels`, and counts for invalid, duplicate, and conflicting rows. The cleaned frame index is the original zero-based input position. Missing or duplicate column names raise `ValueError`.
- `src.training.train_model(data, algorithm, test_size=0.20, random_state=42, *, story_groups=None)` returns `(pipeline, metrics, metadata)`. Use `logistic_regression`, `naive_bayes` or `linear_svm`. Supported test fractions are 0.10, 0.20 and 0.30 with a seed from 0 through 4294967295. Align FakeNewsAMT's sidecar `story_group` to validated row positions and pass it to training. Show `ValueError` for impossible splits and report actual test fraction from `metadata["split"]`. `src.training.train_all_models(data, test_size=0.20, random_state=42, *, story_groups=None)` returns those tuples by algorithm, with identical held-out data for a fair evaluation.
- Metrics contain `accuracy`, `precision`, `recall`, `f1`, `sample_count`, `confusion_matrix`, `training_duration_seconds`, and `per_category`. Real is the positive label. Matrices use actual label rows, predicted label columns, order Fake then Real. Per-category metrics appear when both labels are represented. Metadata includes `model_id`, `algorithm`, `dataset_version`, `test_size`, `random_state`, `trained_at`, `split`, and `metrics`.
- `src.prediction.predict_news(pipeline, title="", text="")` returns a dictionary with `status`, `model_id`, `algorithm`, `label`, `label_text`, `probability`, and `decision_score`. At least one text field is required. `src.prediction.compare_predictions(models, title="", text="")` takes a map of algorithm keys to selected fitted pipelines and returns per-algorithm results. A missing or failing model returns its own `missing` or `error` status and `message`. Predictions run without fitting models.
- `src.model_store.save_model(pipeline, metadata, path=None)` returns a `Path` for a local model, `load_model(path)` returns `(pipeline, metadata)`, `list_models()` returns saved metadata, and `delete_model(model_id)` deletes the authenticated model. The filename is `<model_id>.joblib`. Use the local selector and preserve the local store key across app restarts. Treat invalid and missing artifacts as errors with a retraining path. Accept CSV uploads for datasets and use only this model store for loading models.

Example from the repository root after preparing the datasets.

```python
import pandas as pd
from src.dataset import validate_dataset
from src.training import train_model
from src.prediction import compare_predictions, predict_news
from src.model_store import save_model, load_model

raw = pd.read_csv("data/processed/fakenewsamt.csv", keep_default_na=False)
provenance = pd.read_csv("data/processed/fakenewsamt_provenance.csv")
data, validation = validate_dataset(raw)
pipeline, metrics, metadata = train_model(
    data, "logistic_regression", 0.20, 42,
    story_groups=provenance.iloc[data.index]["story_group"],
)
path = save_model(pipeline, metadata)
loaded, saved_metadata = load_model(path)
result = predict_news(loaded, title="The local league posted its weekend fixtures")
comparison = compare_predictions({"logistic_regression": loaded}, text="Full article text")
```

## Streamlit integration

Create or complete Dashboard, Dataset Management, Model Training, Model Evaluation, News Detection, and Model Management. Keep layout responsive, navigation clear, and charts and cards readable. Show CSV preview, category/class counts, upload validation, and labelled record addition. Include algorithm, test fraction and seed controls. Fit and retrain only on explicit actions, with a clear progress indicator and validation errors. Preserve validated data, selected models, and current output in session state. Show real test metrics, confusion matrices and model comparisons. Add local save, load, delete and retrain actions.

On News Detection, provide an optional headline, multiline article field, model selector, **Analyse News**, **Clear Input**, and **Compare All Models**. Compare fitted Logistic Regression, Multinomial Naive Bayes and Linear SVM side by side and show missing models. Show a bar or percentage only when `probability` is present. Show Linear SVM's `decision_score` as a raw score favoring Real when positive. Explain that the classifier estimates a label from language patterns and cannot verify factual claims.

Persist history across restarts in `data/local/prediction_history.jsonl` once we confirm whether to store full article bodies or previews. A history record should have `request_id`, ISO 8601 `timestamp`, `news_title`, `news_text` or preview, `model_id`, `algorithm`, `label`, `probability`, and `decision_score`. Use one request ID for successful results from a comparison and skip missing/error entries. Handle a missing or corrupt history file. **Clear Input** resets only the fields and current result. Add a separately confirmed **Clear History** action.

## Verify and demonstrate locally

On Windows PowerShell, run `py -3.14 -m venv .venv`, `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, and `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. Prepare the local corpora using [datasets.md](datasets.md) if needed, then run `.\.venv\Scripts\python.exe -m streamlit run app.py` after integration. Use local Python, pandas, NumPy, scikit-learn, Joblib, Streamlit, and charting dependencies in `requirements.txt`. The project runs without cloud services, external inference, GPU, or LLMs.

The Linux backend run passed 15 tests. On the same 96-record FakeNewsAMT holdout, Logistic Regression and Naive Bayes reached 79.17% accuracy and Linear SVM reached 81.25%. The sports holdout has 16 articles and the fake examples are commissioned rewrites. Treat these results as benchmark performance. See `evaluation.md` for measured category metrics and unseen prediction mistakes.

Extend tests to cover CSV upload and errors, manual training and retraining, evaluation, both text-input modes, all-model comparison including missing models, clear input with preserved history, save/load/delete, and history/model persistence after restart. For the demo, upload a CSV, train the three models, inspect the metrics, classify unseen general and sports news, compare the models, clear the input, inspect history, then save a model and restart to verify persisted state.
