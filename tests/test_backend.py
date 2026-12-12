import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src import model_store
from src.prediction import compare_predictions, predict_news
from src.preprocessing import make_feature_pipeline
from src.splitting import split_news
from src.training import ALGORITHMS, train_all_models, train_model


def fixture():
    return pd.DataFrame([
        {
            "title": f"{category} {word} unique{group}",
            "text": f"{word} detail{group} example{group} item{group} ending{group}",
            "label": label,
            "category": category,
            "group": group,
        }
        for group, category in enumerate(["general", "sports"] * 10)
        for label, word in ((0, "rumour"), (1, "confirmed"))
    ])


class PreprocessingTests(unittest.TestCase):
    def test_supported_splits_keep_story_pairs_and_strata_together(self):
        data = fixture()
        for fraction in (0.10, 0.20, 0.30):
            with self.subTest(fraction=fraction):
                split = split_news(data, test_size=fraction, story_groups=data["group"])
                self.assertFalse(set(split.train["group"]) & set(split.test["group"]))
                self.assertEqual(len(split.test), len(data) * fraction)
                self.assertEqual(split.test.groupby(["category", "label"]).ngroups, 4)
                repeat = split_news(data, test_size=fraction, story_groups=data["group"])
                self.assertTrue(split.test.equals(repeat.test))

    def test_near_duplicates_are_removed_and_related_groups_stay_together(self):
        data = fixture()
        first = data.index[0]
        duplicate = data.loc[[first]].copy()
        content = "orchard forest lake river coast field valley cloud meadow creek garden"
        data.loc[first, "text"] = content
        duplicate["text"] = content + " delta"
        duplicate["group"] = 1
        combined = pd.concat([data, duplicate], ignore_index=True)
        split = split_news(combined, story_groups=combined["group"])
        self.assertEqual(split.report["duplicate_rows_removed"], 1)
        self.assertNotIn(len(data), set(split.train.index) | set(split.test.index))
        self.assertEqual(first in split.test.index, 2 in split.test.index)

    def test_tfidf_never_learns_test_words(self):
        features = make_feature_pipeline()
        features.fit(pd.DataFrame({"title": ["Cities &amp; clubs"], "text": ["score"]}))
        transformed = features.transform(pd.DataFrame({"title": ["zzheldout"], "text": ["zzunique"]}))
        self.assertEqual(transformed.nnz, 0)
        self.assertNotIn("zzheldout", features.steps[-1][1].vocabulary_)

    def test_impossible_split_raises(self):
        data = fixture().iloc[:4]
        with self.assertRaisesRegex(ValueError, "at least two story groups"):
            split_news(data, story_groups=data["group"])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = fixture()
        cls.trained = train_all_models(data, story_groups=data["group"])

    def test_all_algorithms_use_one_split_and_return_serializable_metrics(self):
        self.assertEqual(tuple(self.trained), ALGORITHMS)
        first_split = self.trained[ALGORITHMS[0]][2]["split"]
        for _, metrics, metadata in self.trained.values():
            self.assertEqual(metadata["split"], first_split)
            self.assertEqual(metrics["sample_count"], sum(map(sum, metrics["confusion_matrix"])))
            self.assertEqual(set(metrics["per_category"]), {"general", "sports"})
            self.assertGreaterEqual(metrics["training_duration_seconds"], 0)
            json.dumps(metadata, allow_nan=False)

    def test_manual_training_retrains_and_retains_requested_parameters(self):
        data = fixture()
        algorithm = "naive_bayes"
        _, _, metadata = train_model(data, algorithm, 0.30, 7, story_groups=data["group"])
        self.assertEqual(metadata["test_size"], 0.30)
        self.assertEqual(metadata["random_state"], 7)
        self.assertNotEqual(metadata["model_id"], self.trained[algorithm][2]["model_id"])

    def test_unseen_headline_and_article_use_classifier_probability_or_raw_score(self):
        unseen = (
            {"title": "Council confirmed a new park"},
            {"text": "The club denied the rumour and published a match update."},
        )
        for algorithm, (pipeline, _, metadata) in self.trained.items():
            for fields in unseen:
                with self.subTest(algorithm=algorithm, fields=fields):
                    result = predict_news(pipeline, **fields)
                    self.assertEqual(result["model_id"], metadata["model_id"])
                    self.assertIn(result["label"], (0, 1))
                    frame = pd.DataFrame({"title": [fields.get("title", "")], "text": [fields.get("text", "")]})
                    if algorithm == "linear_svm":
                        self.assertIsNone(result["probability"])
                        self.assertAlmostEqual(result["decision_score"], pipeline.decision_function(frame)[0])
                    else:
                        column = pipeline.classes_.tolist().index(result["label"])
                        self.assertAlmostEqual(result["probability"], pipeline.predict_proba(frame)[0, column])
                        self.assertIsNone(result["decision_score"])

    def test_comparison_isolates_mismatched_and_unavailable_models(self):
        models = {algorithm: result[0] for algorithm, result in self.trained.items()}
        all_results = compare_predictions(models, title="Local league update")
        self.assertTrue(all(item["status"] == "ok" for item in all_results.values()))
        partial = compare_predictions({
            "naive_bayes": models["naive_bayes"], "linear_svm": models["logistic_regression"],
        }, title="Local league update")
        self.assertEqual(partial["naive_bayes"]["status"], "ok")
        self.assertEqual(partial["logistic_regression"]["status"], "missing")
        self.assertEqual(partial["linear_svm"]["status"], "error")

    def test_blank_input_is_rejected_before_prediction(self):
        with self.assertRaisesRegex(ValueError, "Enter a headline"):
            predict_news(self.trained["linear_svm"][0], title=" \t")
        with self.assertRaisesRegex(ValueError, "Enter a headline"):
            compare_predictions({}, text="<p>&nbsp;</p>")

    def test_store_round_trip_for_all_classifiers(self):
        with TemporaryDirectory() as temp, patch.object(model_store, "MODEL_DIR", Path(temp)):
            for pipeline, _, metadata in self.trained.values():
                path = model_store.save_model(pipeline, metadata)
                loaded, saved_metadata = model_store.load_model(path.name)
                self.assertEqual(saved_metadata, metadata)
                headline = "Council official confirmed the news"
                self.assertEqual(predict_news(loaded, headline), predict_news(pipeline, headline))
            self.assertEqual({m["algorithm"] for m in model_store.list_models()}, set(ALGORITHMS))
            for _, _, metadata in self.trained.values():
                model_store.delete_model(metadata["model_id"])
            self.assertEqual(model_store.list_models(), [])
            with self.assertRaises(FileNotFoundError):
                model_store.load_model(path)

    def test_store_rejects_invalid_paths_and_tampered_files_before_deserialization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "models"
            with patch.object(model_store, "MODEL_DIR", root):
                pipeline, _, metadata = self.trained["linear_svm"]
                with self.assertRaises(ValueError):
                    model_store.save_model(pipeline, metadata, Path(temp) / "outside.joblib")
                with self.assertRaises(ValueError):
                    model_store.delete_model("../outside")
                path = model_store.save_model(pipeline, metadata)
                content = path.read_bytes()
                path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
                foreign = root / "foreign.joblib"
                foreign.write_bytes(b"foreign serialized data")
                with patch.object(model_store.joblib, "load") as load:
                    for artifact in (path, foreign):
                        with self.assertRaises(ValueError):
                            model_store.load_model(artifact)
                    self.assertEqual(model_store.list_models(), [])
                    load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
