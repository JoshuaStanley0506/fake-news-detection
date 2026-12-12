# Fake News Detection System

A local ISMLA course project for classifying general and sports news as Real or Fake. The planned backend uses TF-IDF with Logistic Regression, Multinomial Naive Bayes and Linear SVM. Chiranthan owns the Streamlit frontend. Classifier outputs reflect patterns in the training data and cannot independently verify facts.

## Phase 1 setup

Use Python 3.14. Run these commands from the repository root.

**Linux or macOS**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import src, numpy, pandas, sklearn, joblib, streamlit, matplotlib, seaborn"
```

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import src, numpy, pandas, sklearn, joblib, streamlit, matplotlib, seaborn"
```

## Project layout

| Path | Purpose |
| --- | --- |
| `src/` | Python backend package |
| `tests/` | Future automated tests |
| `data/raw/` | Local source datasets |
| `data/processed/` | Local prepared datasets |
| `data/local/` | Local prediction history and app data |
| `models/` | Local fitted models |
| [interface.md](interface.md) | Proposed backend/frontend contract and example payloads |
| [datasets.md](datasets.md) | Phase 2 dataset sources, validation results, and reproduction steps |
| [progress.md](progress.md) | Project phase tracker |

The backend uses `feature/ml-backend`. The frontend branch is planned as `feature/streamlit-ui`, with `app.py` as its eventual entry point. Phase 2 adds `src.dataset.validate_dataset` and an offline preparation command. See [datasets.md](datasets.md) for the source files and commands.
