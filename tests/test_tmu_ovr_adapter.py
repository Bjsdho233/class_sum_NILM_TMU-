"""独立二分类 TMU adapter 测试。"""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from class_sum_rtm_nilm.config import make_config
from class_sum_rtm_nilm.tmu_ovr_adapter import TMUBinaryDetectorAdapter


class FakeWeightBanks:
    def classes(self) -> list[int]:
        return [0, 1]


class RecordingBinaryTM:
    """记录二分类 TMU 调用。"""

    instances: list["RecordingBinaryTM"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.number_of_classes = 2
        self.weight_banks = FakeWeightBanks()
        self.train_encoder_cache = SimpleNamespace(array_hash="train", encoded_data=1)
        self.test_encoder_cache = SimpleNamespace(array_hash="test", encoded_data=1)
        self.fit_calls = []
        self.predict_calls = []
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
        template = np.asarray([[-50, 50], [0, 0], [17, -8]], dtype=np.int32)
        raw = template[np.arange(len(X)) % len(template)]
        return np.argmax(raw, axis=1).astype(np.uint32), raw


class BadClassCountTM(RecordingBinaryTM):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.number_of_classes = 3


class ReversedClassOrderTM(RecordingBinaryTM):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.weight_banks = SimpleNamespace(classes=lambda: [1, 0])


class OutOfRangeTM(RecordingBinaryTM):
    def predict(self, X: np.ndarray, **kwargs) -> tuple[np.ndarray, np.ndarray]:
        raw = np.tile(np.asarray([-51, 0], dtype=np.int32), (len(X), 1))
        return np.ones(len(X), dtype=np.uint32), raw


class TMUBinaryDetectorAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        RecordingBinaryTM.instances.clear()
        BadClassCountTM.instances.clear()
        self.config = make_config()["tm"]
        self.X = np.zeros((3, 240), dtype=np.uint32)
        self.y = np.asarray([0, 1, 0], dtype=np.uint32)

    def make_adapter(self, **kwargs) -> TMUBinaryDetectorAdapter:
        return TMUBinaryDetectorAdapter(
            self.config,
            seed=12345,
            model_factory=kwargs.get("model_factory", RecordingBinaryTM),
        )

    def test_constructs_one_binary_tm_with_frozen_parameters(self) -> None:
        adapter = self.make_adapter()
        adapter.fit_epochs(self.X, self.y, epochs=1)

        self.assertEqual(len(RecordingBinaryTM.instances), 1)
        self.assertEqual(
            adapter.model.kwargs,
            {
                "number_of_clauses": 100,
                "T": 20,
                "s": 6.0,
                "platform": "CPU",
                "feature_negation": True,
                "weighted_clauses": False,
                "seed": 12345,
            },
        )
        self.assertEqual(adapter.raw_score_limit, 50)

    def test_fit_calls_once_per_epoch_and_requires_two_classes(self) -> None:
        adapter = self.make_adapter()
        history = adapter.fit_epochs(self.X, self.y, epochs=3)

        self.assertEqual(len(adapter.model.fit_calls), 3)
        self.assertTrue(all(call[2] is True for call in adapter.model.fit_calls))
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3])

        bad = self.make_adapter(model_factory=BadClassCountTM)
        with self.assertRaises(RuntimeError):
            bad.fit_epochs(self.X, self.y, epochs=1)
        reversed_order = self.make_adapter(model_factory=ReversedClassOrderTM)
        with self.assertRaises(RuntimeError):
            reversed_order.fit_epochs(self.X, self.y, epochs=1)

    def test_labels_are_uint32_zero_one_and_both_present(self) -> None:
        adapter = self.make_adapter()
        with self.assertRaises(TypeError):
            adapter.fit_epochs(self.X, self.y.astype(np.int64), epochs=1)
        with self.assertRaises(ValueError):
            adapter.fit_epochs(self.X, self.y.reshape(3, 1), epochs=1)
        with self.assertRaises(ValueError):
            adapter.fit_epochs(
                self.X, np.asarray([0, 0, 0], dtype=np.uint32), epochs=1
            )
        with self.assertRaises(ValueError):
            adapter.fit_epochs(
                self.X, np.asarray([0, 1, 2], dtype=np.uint32), epochs=1
            )

    def test_X_is_contiguous_uint32_boolean_with_fixed_width(self) -> None:
        adapter = self.make_adapter()
        with self.assertRaises(TypeError):
            adapter.predict_raw(self.X.astype(np.uint8))
        with self.assertRaises(ValueError):
            adapter.predict_raw(np.zeros((3, 239), dtype=np.uint32))
        non_contiguous = np.zeros((3, 480), dtype=np.uint32)[:, ::2]
        self.assertFalse(non_contiguous.flags.c_contiguous)
        with self.assertRaises(ValueError):
            adapter.predict_raw(non_contiguous)
        non_boolean = self.X.copy()
        non_boolean[0, 0] = 2
        with self.assertRaises(ValueError):
            adapter.predict_raw(non_boolean)

    def test_raw_columns_margin_unclipped_and_tie_behavior(self) -> None:
        adapter = self.make_adapter()
        scores = adapter.predict_scores(self.X)

        np.testing.assert_array_equal(scores["S_absent"], [-50, 0, 17])
        np.testing.assert_array_equal(scores["S_present"], [50, 0, -8])
        np.testing.assert_array_equal(scores["margin"], [100, 0, -25])
        np.testing.assert_array_equal(scores["native_prediction"], [1, 0, 0])
        self.assertEqual(scores["raw_class_sums"].shape, (3, 2))
        self.assertEqual(scores["raw_class_sums"].dtype, np.int32)
        self.assertEqual(
            adapter.model.predict_calls[-1],
            {"clip_class_sum": False, "return_class_sums": True},
        )

    def test_ovr50_has_half_scale_raw_range(self) -> None:
        config = dict(self.config)
        config["number_of_clauses"] = 50
        adapter = TMUBinaryDetectorAdapter(
            config, seed=12345, model_factory=RecordingBinaryTM
        )
        self.assertEqual(adapter.raw_score_limit, 25)

    def test_rejects_raw_sums_outside_clause_bound(self) -> None:
        adapter = self.make_adapter(model_factory=OutOfRangeTM)
        with self.assertRaises(RuntimeError):
            adapter.predict_raw(self.X)

    def test_rejects_odd_or_weighted_clause_configuration(self) -> None:
        odd = dict(self.config)
        odd["number_of_clauses"] = 99
        with self.assertRaises(ValueError):
            TMUBinaryDetectorAdapter(odd, seed=1)
        weighted = dict(self.config)
        weighted["weighted_clauses"] = True
        with self.assertRaises(ValueError):
            TMUBinaryDetectorAdapter(weighted, seed=1)

    def test_save_reload_checks_complete_validation_and_test(self) -> None:
        adapter = self.make_adapter()
        adapter.fit_epochs(self.X, self.y, epochs=1)
        validation = self.X.copy()
        test = self.X.copy()
        test[0, 0] = 1

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            result = adapter.save_model(
                path, {"validation": validation, "test": test}
            )
            with path.open("rb") as handle:
                restored = pickle.load(handle)

        self.assertTrue(result["reload_raw_class_sums_equal"])
        self.assertEqual(set(result["reload_checks"]), {"validation", "test"})
        self.assertGreater(result["bytes"], 0)
        self.assertEqual(len(result["sha256"]), 64)
        self.assertIsNone(restored.train_encoder_cache.array_hash)
        self.assertIsNone(restored.test_encoder_cache.array_hash)

    def test_save_requires_both_check_sets(self) -> None:
        adapter = self.make_adapter()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                adapter.save_model(
                    Path(directory) / "model.pkl", {"validation": self.X}
                )

    def test_real_tmu_binary_shape_range_and_reload(self) -> None:
        config = dict(self.config)
        config.update({"n_features": 8, "number_of_clauses": 10, "epochs": 1})
        adapter = TMUBinaryDetectorAdapter(config, seed=701)
        X = np.asarray(
            [
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [1, 1, 1, 0, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.uint32,
        )
        y = np.asarray([0, 0, 1, 1], dtype=np.uint32)
        adapter.fit_epochs(X, y)
        prediction, raw = adapter.predict_raw(X)

        with tempfile.TemporaryDirectory() as directory:
            result = adapter.save_model(
                Path(directory) / "model.pkl",
                {"validation": X, "test": X[::-1].copy()},
            )

        self.assertEqual(adapter.model.number_of_classes, 2)
        self.assertEqual(prediction.shape, (4,))
        self.assertEqual(raw.shape, (4, 2))
        self.assertLessEqual(int(np.abs(raw).max()), 5)
        self.assertTrue(result["reload_raw_class_sums_equal"])


if __name__ == "__main__":
    unittest.main()
