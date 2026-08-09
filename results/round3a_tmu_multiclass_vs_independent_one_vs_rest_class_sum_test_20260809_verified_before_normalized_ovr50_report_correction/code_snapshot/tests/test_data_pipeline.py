"""Phase 2 数据处理测试。"""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from class_sum_rtm_nilm.config import CLASS_NAMES, CLASS_TO_ID, make_config
from class_sum_rtm_nilm.data import (
    build_dataset,
    fit_encoder,
    pool_trace,
    prepare_data,
    snapshot_arrays,
    transform_encoder,
)
from simulator import generate_train_traces


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_REFERENCE = (
    PROJECT_ROOT / "temp" / "class_sum_tmu" / "source_reference_arrays.npz"
)


def _minimal_trace(
    split: str,
    active_set: tuple[str, ...],
    aggregate: np.ndarray,
    *,
    group: str,
) -> dict:
    """构造最小合法 trace。"""

    aggregate = np.asarray(aggregate, dtype=np.float64)
    mask = np.zeros((len(aggregate), len(CLASS_NAMES)), dtype=bool)
    anchor = len(aggregate) // 2
    for name in active_set:
        mask[anchor, CLASS_TO_ID[name]] = True
    focus = active_set[0] if active_set else "fridge"
    partner = next(name for name in CLASS_NAMES if name != focus)
    return {
        "aggregate_power_w": aggregate.copy(),
        "electrical_active_mask": mask,
        "metadata": {
            "anchor_index": anchor,
            "active_set": active_set,
            "split": split,
            "variant": "isolated" if len(active_set) == 1 else "background",
            "counterfactual_group_id": group,
            "focus_appliance": focus,
            "overlap_appliance": partner,
        },
    }


class DataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = make_config()
        self.window = self.config["window"]

    def test_fixed_class_mapping(self) -> None:
        self.assertEqual(CLASS_NAMES, ("fridge", "microwave", "dishwasher"))
        self.assertEqual(
            CLASS_TO_ID,
            {"fridge": 0, "microwave": 1, "dishwasher": 2},
        )

    def test_pooling_maps_300_raw_samples_to_60_contiguous_means(self) -> None:
        aggregate = np.arange(300, dtype=np.float64)
        trace = {"aggregate_power_w": aggregate, "metadata": {"anchor_index": 150}}

        pooled, start, end = pool_trace(trace, self.window)

        self.assertEqual((start, end), (0, 300))
        self.assertEqual(pooled.shape, (60,))
        np.testing.assert_array_equal(
            pooled,
            aggregate.reshape(60, 5).mean(axis=1),
        )

    def test_features_read_aggregate_only(self) -> None:
        aggregate = np.linspace(100.0, 999.0, 300, dtype=np.float64)
        original = {
            "aggregate_power_w": aggregate,
            "metadata": {"anchor_index": 150},
            "truth_debug": np.zeros((300, 3), dtype=np.float64),
        }
        changed = copy.deepcopy(original)
        changed["truth_debug"][:] = 1e12
        changed["device_power_w"] = np.full((300, 3), -1e12)
        changed["electrical_active_mask"] = np.ones((300, 3), dtype=bool)

        before = pool_trace(original, self.window)[0]
        after = pool_trace(changed, self.window)[0]
        encoder = {"mean": np.zeros(60), "std": np.ones(60), "n_bit": 4}

        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(
            transform_encoder(before[None, :], encoder),
            transform_encoder(after[None, :], encoder),
        )

    def test_encoder_is_fit_on_train_only(self) -> None:
        base = np.arange(300, dtype=np.float64)
        traces = {
            "train": [
                _minimal_trace("train", (name,), base + index, group=f"train-{index}")
                for index, name in enumerate(CLASS_NAMES)
            ],
            "validation": [
                _minimal_trace("validation", (), base + 10.0, group="validation-0")
            ],
            "test": [_minimal_trace("test", (), base + 20.0, group="test-0")],
        }
        changed = copy.deepcopy(traces)
        changed["validation"][0]["aggregate_power_w"] += 1e9
        changed["test"][0]["aggregate_power_w"] -= 1e9

        datasets, encoder = prepare_data(traces, self.config)
        changed_datasets, changed_encoder = prepare_data(changed, self.config)
        expected = fit_encoder(datasets["train"]["continuous"], n_bit=4)

        np.testing.assert_array_equal(encoder["mean"], expected["mean"])
        np.testing.assert_array_equal(encoder["std"], expected["std"])
        np.testing.assert_array_equal(encoder["mean"], changed_encoder["mean"])
        np.testing.assert_array_equal(encoder["std"], changed_encoder["std"])
        np.testing.assert_array_equal(
            datasets["train"]["X"], changed_datasets["train"]["X"]
        )
        self.assertFalse(
            np.array_equal(
                datasets["validation"]["continuous"],
                changed_datasets["validation"]["continuous"],
            )
        )

    def test_zero_std_is_one_and_bits_are_time_major_msb_first(self) -> None:
        constant = np.zeros((2, 60), dtype=np.float64)
        fitted = fit_encoder(constant, n_bit=4)
        np.testing.assert_array_equal(fitted["std"], np.ones(60))

        row = np.zeros((1, 60), dtype=np.float64)
        row[0, :3] = (-1.0, 0.0, 1.0)
        encoded = transform_encoder(
            row,
            {"mean": np.zeros(60), "std": np.ones(60), "n_bit": 4},
        )

        self.assertEqual(encoded.dtype, np.uint32)
        self.assertEqual(encoded.shape, (1, 240))
        # 源 Booleanizer 的固定结果：z=-1 -> 2，z=0 -> 8，z=1 -> 13。
        np.testing.assert_array_equal(
            encoded[0, :12],
            np.asarray(
                [0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1], dtype=np.uint32
            ),
        )
        np.testing.assert_array_equal(
            transform_encoder(constant[:1], fitted)[0, :8],
            np.asarray([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint32),
        )

    def test_boolean_features_match_source_reference_elementwise(self) -> None:
        self.assertTrue(
            SOURCE_REFERENCE.is_file(),
            "run scripts/export_source_reference.py before the parity test",
        )
        with np.load(SOURCE_REFERENCE, allow_pickle=False) as reference:
            encoder = {
                "mean": reference["encoder_mean"],
                "std": reference["encoder_std"],
                "n_bit": 4,
            }
            for split in ("train", "validation", "test"):
                with self.subTest(split=split):
                    actual = transform_encoder(
                        reference[f"{split}_continuous"], encoder
                    )
                    np.testing.assert_array_equal(actual, reference[f"X_{split}"])

    def test_train_dataset_is_entirely_isolated_k1(self) -> None:
        traces = generate_train_traces(n_per_class=2, seed=1001)
        dataset = build_dataset(traces, self.window, require_isolated=True)

        self.assertEqual(dataset["labels"].dtype, np.uint32)
        self.assertTrue(np.all(dataset["labels"].sum(axis=1) == 1))
        self.assertEqual(set(dataset["class_ids"].tolist()), {0, 1, 2})
        self.assertTrue(all(row["split"] == "train" for row in dataset["info"]))
        self.assertTrue(all(row["variant"] == "isolated" for row in dataset["info"]))

    def test_snapshot_tmu_arrays_have_uint32_dtypes_and_frozen_shapes(self) -> None:
        base = np.arange(300, dtype=np.float64)
        traces = {
            "train": [
                _minimal_trace("train", (name,), base + index, group=f"train-{index}")
                for index, name in enumerate(CLASS_NAMES)
            ],
            "validation": [
                _minimal_trace("validation", (), base + 10.0, group="validation-0")
            ],
            "test": [_minimal_trace("test", (), base + 20.0, group="test-0")],
        }
        datasets, encoder = prepare_data(traces, self.config)
        arrays = snapshot_arrays(datasets, encoder)

        for name in ("X_train", "X_validation", "X_test"):
            self.assertEqual(arrays[name].dtype, np.uint32)
            self.assertEqual(arrays[name].ndim, 2)
            self.assertEqual(arrays[name].shape[1], 240)
            self.assertTrue(arrays[name].flags.c_contiguous)
        self.assertEqual(arrays["y_train"].dtype, np.uint32)
        self.assertEqual(arrays["y_train"].shape, (3,))
        for name in ("Y_train", "Y_validation", "Y_test"):
            self.assertEqual(arrays[name].dtype, np.uint32)
            self.assertEqual(arrays[name].shape[1], 3)


if __name__ == "__main__":
    unittest.main()
