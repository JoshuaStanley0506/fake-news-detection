# Phase 5 backend evaluation

The three algorithms used the same FakeNewsAMT v1.1 split (20% requested test fraction, seed 42). Of 480 validated rows, one redundant near-duplicate was removed. The split had 383 training articles from 191 groups and 96 test articles from 48 groups. No source story group crossed the split. The 96 test articles included 48 Real and 48 Fake, with 80 general and 16 sports examples. TF-IDF learned its vocabulary and weights on the training set. See [dataset sources and limitations](datasets.md).

## Overall test results

| Algorithm | Accuracy | Precision | Recall | F1 | Fit time (s) | Confusion matrix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.7917 | 0.7917 | 0.7917 | 0.7917 | 0.8192 | `[[38, 10], [10, 38]]` |
| Multinomial Naive Bayes | 0.7917 | 0.8043 | 0.7708 | 0.7872 | 0.0806 | `[[39, 9], [11, 37]]` |
| Linear SVM | 0.8125 | 0.8000 | 0.8333 | 0.8163 | 0.0665 | `[[38, 10], [8, 40]]` |

Precision, recall and F1 use Real as the positive class. Matrices have actual labels on rows and predicted labels on columns in order `[Fake, Real]`. Fit times include TF-IDF and classifier fitting and were measured in a single Linux run. Timing varies by machine. This run used Python 3.14.4, pandas 3.1.2, scikit-learn 1.10.0 and Joblib 1.6.0.

## Results by category

| Algorithm | General accuracy | General F1 | Sports accuracy | Sports F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8000 | 0.7949 | 0.7500 | 0.7778 |
| Multinomial Naive Bayes | 0.8000 | 0.7949 | 0.7500 | 0.7500 |
| Linear SVM | 0.8000 | 0.8000 | 0.8750 | 0.8889 |

Linear SVM correctly classified 78 of 96 cases. The 16-example sports result is sensitive to individual errors. The FakeNewsAMT fake examples are commissioned rewrites, so these numbers describe performance on that benchmark. No result from the separate PolitiFact dataset is included.

## Unseen prediction smoke check

One held-out record with both text fields was selected for each category and label. All three models were saved, reloaded, and used to predict from the headline alone, body alone and both fields. Each result column lists Logistic Regression, Naive Bayes, and Linear SVM in that order.

| Record | Headline | Body | Both |
| --- | --- | --- | --- |
| General Fake | Fake / Fake / Fake | Fake / Fake / Fake | Fake / Fake / Fake |
| General Real | Real / Real / Real | Real / Real / Real | Real / Real / Real |
| Sports Fake | Fake / Fake / Fake | Real / Real / Real | Real / Real / Real |
| Sports Real | Fake / Fake / Fake | Fake / Fake / Real | Fake / Fake / Real |

The smoke check verifies that all input modes work on unseen data and shows where their predictions differed. The main evaluation uses the full combined inputs.

## Reproduce

Prepare the local corpora as described in [datasets.md](datasets.md), then run from the project root.

```sh
.venv/bin/python -m src.evaluate --test-size 0.20 --random-state 42
.venv/bin/python -m unittest discover -s tests -v
```

On Windows PowerShell, use `.\.venv\Scripts\python.exe` for the same modules. The evaluation command emits JSON with the dataset fingerprint, split counts, and overall and per-category metrics. The audited dataset fingerprint was `sha256:9dcda44136a5f09df38f8e2f3e616dd444d5ed0c0c9b10a302c0579b539d8f5c`.
