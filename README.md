# Fake News Detection System

A local ISMLA course project for classifying general and sports news as Real or Fake. The Python backend uses TF-IDF with Logistic Regression, Multinomial Naive Bayes and Linear SVM. Chiranthan owns the Streamlit frontend. Classifier outputs reflect patterns in the training data and cannot independently verify facts.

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
| `tests/` | Automated backend tests |
| `data/raw/` | Local source datasets |
| `data/processed/` | Local prepared datasets |
| `data/local/` | Local prediction history and app data |
| `models/` | Local fitted models |
| [interface.md](interface.md) | Implemented backend API and integration contract |
| [datasets.md](datasets.md) | Phase 2 dataset sources, validation results, and reproduction steps |
| [evaluation.md](evaluation.md) | Measured holdout results and unseen prediction checks |
| [frontend_prompt.md](frontend_prompt.md) | Copy-paste integration prompt for Member 2 |
| [progress.md](progress.md) | Project phase tracker |

## Run the backend

From the repository root, use the virtual environment to run the automated tests. After downloading the raw files described in [datasets.md](datasets.md), prepare the data and evaluate all three algorithms on the same held-out split.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.prepare_datasets
.venv/bin/python -m src.evaluate --test-size 0.20 --random-state 42
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe` with the same arguments. For application code, use the functions listed in [interface.md](interface.md) to validate data, train or retrain, predict, and store models locally.
