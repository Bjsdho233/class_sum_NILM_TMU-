"""TMU adapter 测试。"""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np

from class_sum_rtm_nilm.config import make_config
from class_sum_rtm_nilm.tmu_adapter import TMUThreeClassAdapter


class RecordingTMClassifier:
    """记录 TMU 调用的测试替身。"""

    instances: list["RecordingTMClassifier"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.fit_calls: list[tuple[np.ndarray, np.ndarray, bool]] = []
        self.predict_calls: list[dict] = []
        type(self).instances.append(self)

    def fit(self, X: np.ndarray, y: np.ndarray, *, shuffle: bool) -> None:
        self.fit_calls.append((X, y, shuffle))

    def predict(
        self,
        X: np.ndarray,
        *,
        clip_class_sum: bool,
        return_class_sums: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.predict_calls.append(
            {
                "clip_class_sum": clip_class_sum,
                "return_class_sums": return_class_sums,
            }
        )
        template = np.asarray([-31, 7, 46], dtype=np.int32)
        sums = np.tile(template, (len(X), 1))
        return np.argmax(sums, axis=1).astype(np.uint32), sums


class TMUAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        RecordingTMClassifier.instances.clear()
        self.tm_config = make_config()["tm"]
        self.X = np.zeros((3, 240), dtype=np.uint32)
        self.y = np.asarray([0, 1, 2], dtype=np.uint32)

    def make_adapter(self) -> TMUThreeClassAdapter:
        return TMUThreeClassAdapter(
            self.tm_config,
            seed=4001,
            model_factory=RecordingTMClassifier,
        )

    def test_constructs_exactly_one_three_class_training_model(self) -> None:
        adapter = self.make_adapter()
        history = adapter.fit_epochs(self.X, self.y, epochs=1)

        self.assertEqual(len(RecordingTMClassifier.instances), 1)
        model = RecordingTMClassifier.instances[0]
        self.assertIs(adapter.model, model)
        self.assertEqual(
            model.kwargs,
            {
                "number_of_clauses": 100,
                "T": 20,
                "s": 6.0,
                "platform": "CPU",
                "feature_negation": True,
                "weighted_clauses": False,
                "seed": 4001,
            },
        )
        self.assertEqual(len(model.fit_calls), 1)
        np.testing.assert_array_equal(model.fit_calls[0][1], self.y)
        self.assertEqual(set(model.fit_calls[0][1].tolist()), {0, 1, 2})
        self.assertTrue(model.fit_calls[0][2])
        self.assertEqual(len(history), 1)

    def test_fit_calls_tmu_once_per_epoch_with_shuffle_true(self) -> None:
        adapter = self.make_adapter()
        history = adapter.fit_epochs(self.X, self.y, epochs=3)
        model = RecordingTMClassifier.instances[0]

        self.assertEqual(len(model.fit_calls), 3)
        self.assertTrue(all(call[2] is True for call in model.fit_calls))
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3])

    def test_predict_returns_unclipped_signed_raw_sums_with_n_by_3_shape(self) -> None:
        adapter = self.make_adapter()

        prediction, class_sums = adapter.predict_raw(self.X)

        self.assertEqual(prediction.shape, (3,))
        self.assertEqual(prediction.dtype, np.uint32)
        self.assertEqual(class_sums.shape, (3, 3))
        self.assertEqual(class_sums.dtype, np.int32)
        np.testing.assert_array_equal(class_sums[0], [-31, 7, 46])
        self.assertLess(int(class_sums.min()), -20)
        self.assertGreater(int(class_sums.max()), 20)
        self.assertEqual(
            RecordingTMClassifier.instances[0].predict_calls,
            [{"clip_class_sum": False, "return_class_sums": True}],
        )

    def test_tmu_input_dtypes_and_shapes_are_enforced(self) -> None:
        adapter = self.make_adapter()

        with self.assertRaises(TypeError):
            adapter.fit_epochs(self.X.astype(np.uint8), self.y, epochs=1)
        with self.assertRaises(TypeError):
            adapter.fit_epochs(self.X, self.y.astype(np.int64), epochs=1)
        with self.assertRaises(ValueError):
            adapter.fit_epochs(np.zeros((3, 239), dtype=np.uint32), self.y, epochs=1)
        with self.assertRaises(ValueError):
            adapter.fit_epochs(self.X, self.y.reshape(3, 1), epochs=1)
        with self.assertRaises(ValueError):
            adapter.fit_epochs(
                self.X,
                np.asarray([0, 1, 3], dtype=np.uint32),
                epochs=1,
            )
        with self.assertRaises(ValueError):
            adapter.fit_epochs(
                self.X,
                np.asarray([0, 1, 1], dtype=np.uint32),
                epochs=1,
            )

    def test_feature_width_is_set_per_encoding(self) -> None:
        config = dict(self.tm_config)
        config["n_features"] = 900
        adapter = TMUThreeClassAdapter(
            config,
            seed=4001,
            model_factory=RecordingTMClassifier,
        )
        X = np.zeros((3, 900), dtype=np.uint32)

        adapter.fit_epochs(X, self.y, epochs=1)
        with self.assertRaises(ValueError):
            adapter.predict_raw(self.X)

    def test_saved_model_keeps_raw_class_sums(self) -> None:
        adapter = self.make_adapter()
        adapter.fit_epochs(self.X, self.y, epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            result = adapter.save_model(Path(directory) / "model.pkl", self.X)

            self.assertTrue(result["reload_raw_class_sums_equal"])
            self.assertEqual(len(result["sha256"]), 64)

    def test_real_tmu_accepts_900_features_and_reloads(self) -> None:
        config = dict(self.tm_config)
        config["n_features"] = 900
        adapter = TMUThreeClassAdapter(config, seed=4001)
        rng = np.random.RandomState(41)
        X = rng.randint(0, 2, size=(6, 900)).astype(np.uint32)
        y = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.uint32)

        adapter.fit_epochs(X, y, epochs=1)
        _, class_sums = adapter.predict_raw(X)
        with tempfile.TemporaryDirectory() as directory:
            saved = adapter.save_model(Path(directory) / "model.pkl", X)

        self.assertEqual(class_sums.shape, (6, 3))
        self.assertTrue(np.issubdtype(class_sums.dtype, np.signedinteger))
        self.assertTrue(saved["reload_raw_class_sums_equal"])


if __name__ == "__main__":
    unittest.main()
