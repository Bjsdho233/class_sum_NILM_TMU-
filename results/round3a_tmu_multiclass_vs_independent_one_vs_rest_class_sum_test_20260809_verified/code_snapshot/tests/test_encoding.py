"""Encoding-only 消融的数据测试。"""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from class_sum_rtm_nilm.config import make_config
from class_sum_rtm_nilm.data import (
    ENCODINGS,
    binary4_bits,
    encode_cdf,
    encoding_audit,
    generate_traces,
    load_shared_snapshot,
    prepare_data,
    quantize_q16,
    quantize_q5,
    snapshot_arrays,
    thermometer_bits,
    transform_encoder,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_REFERENCE = PROJECT_ROOT / "temp" / "class_sum_tmu" / "source_reference_arrays.npz"


class EncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = make_config(
            {
                "simulator": {
                    "train_n_per_class": 1,
                    "validation_groups_per_route": 1,
                    "test_groups_per_route": 1,
                }
            }
        )
        cls.traces = generate_traces(cls.config)

    def test_binary4_matches_source_reference(self) -> None:
        with np.load(SOURCE_REFERENCE, allow_pickle=False) as reference:
            encoder = {
                "mean": reference["encoder_mean"],
                "std": reference["encoder_std"],
                "n_bit": 4,
            }
            for split in ("train", "validation", "test"):
                actual = transform_encoder(
                    reference[f"{split}_continuous"],
                    encoder,
                    "binary4_reference",
                )
                np.testing.assert_array_equal(actual, reference[f"X_{split}"])

    def test_q16_uses_python_round(self) -> None:
        cdf = np.asarray([[0.5, 1.5, 2.5, 3.5]], dtype=np.float64) / 15
        np.testing.assert_array_equal(
            quantize_q16(cdf),
            np.asarray([[0, 2, 2, 4]], dtype=np.uint32),
        )

    def test_q5_boundaries(self) -> None:
        cdf = np.asarray([[0.0, 0.199, 0.2, 0.4, 0.6, 0.8, 1.0]])
        np.testing.assert_array_equal(
            quantize_q5(cdf),
            np.asarray([[0, 0, 1, 2, 3, 4, 4]], dtype=np.uint32),
        )

    def test_thermometer_bits_are_binary_and_monotonic(self) -> None:
        levels = np.arange(16, dtype=np.uint32)
        bits = thermometer_bits(levels, 15)

        self.assertTrue(np.isin(bits, (0, 1)).all())
        self.assertTrue(np.all(bits[:, :-1] >= bits[:, 1:]))
        np.testing.assert_array_equal(bits.sum(axis=1), levels)

    def test_higher_value_keeps_lower_thresholds_open(self) -> None:
        cdf = np.linspace(0.0, 1.0, 101, dtype=np.float64)[:, None]
        for encoding in (
            "thermometer4_feature_matched",
            "thermometer15_level_matched",
        ):
            bits = encode_cdf(cdf, encoding)
            self.assertTrue(np.all(np.diff(bits, axis=0) >= 0))

    def test_feature_shapes_and_dtype(self) -> None:
        continuous = np.linspace(-2.0, 2.0, 120).reshape(2, 60)
        encoder = {"mean": np.zeros(60), "std": np.ones(60), "n_bit": 4}
        expected_widths = {
            "binary4_reference": 240,
            "thermometer4_feature_matched": 240,
            "thermometer15_level_matched": 900,
        }

        for encoding, width in expected_widths.items():
            X = transform_encoder(continuous, encoder, encoding)
            self.assertEqual(X.shape, (2, width))
            self.assertEqual(X.dtype, np.uint32)
            self.assertTrue(X.flags.c_contiguous)
            self.assertTrue(np.isin(X, (0, 1)).all())

    def test_flatten_is_time_major(self) -> None:
        cdf = np.zeros((1, 60), dtype=np.float64)
        cdf[0, 0] = 1.0
        cdf[0, 1] = 0.4

        binary = encode_cdf(cdf, "binary4_reference")
        thermo4 = encode_cdf(cdf, "thermometer4_feature_matched")
        thermo15 = encode_cdf(cdf, "thermometer15_level_matched")

        np.testing.assert_array_equal(binary[0, :8], [1, 1, 1, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(thermo4[0, :8], [1, 1, 1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(thermo15[0, :30].sum(), 21)
        np.testing.assert_array_equal(thermo15[0, :15], np.ones(15))
        np.testing.assert_array_equal(thermo15[0, 15:30], [1] * 6 + [0] * 9)

    def test_train_statistics_ignore_validation_and_test(self) -> None:
        changed = copy.deepcopy(self.traces)
        for split, offset in (("validation", 1e9), ("test", -1e9)):
            for trace in changed[split]:
                trace["aggregate_power_w"] += offset

        _, original = prepare_data(self.traces, self.config)
        _, shifted = prepare_data(changed, self.config)

        np.testing.assert_array_equal(original["mean"], shifted["mean"])
        np.testing.assert_array_equal(original["std"], shifted["std"])

    def test_variants_share_data_labels_and_metadata(self) -> None:
        prepared = {
            encoding: prepare_data(self.traces, self.config, encoding)[0]
            for encoding in ENCODINGS
        }
        reference = prepared["binary4_reference"]

        for encoding in ENCODINGS[1:]:
            for split in ("train", "validation", "test"):
                candidate = prepared[encoding][split]
                np.testing.assert_array_equal(
                    candidate["raw_windows"], reference[split]["raw_windows"]
                )
                np.testing.assert_array_equal(
                    candidate["continuous"], reference[split]["continuous"]
                )
                np.testing.assert_array_equal(candidate["labels"], reference[split]["labels"])
                np.testing.assert_array_equal(
                    candidate["class_ids"], reference[split]["class_ids"]
                )
                self.assertEqual(candidate["info"], reference[split]["info"])

    def test_snapshot_keeps_raw_windows(self) -> None:
        datasets, encoder = prepare_data(self.traces, self.config)
        arrays = snapshot_arrays(datasets, encoder)

        for split in ("train", "validation", "test"):
            raw = arrays[f"{split}_raw_windows"]
            self.assertEqual(raw.shape[1], 300)
            self.assertEqual(raw.dtype, np.float64)
            np.testing.assert_array_equal(raw, datasets[split]["raw_windows"])

    def test_binary_bit_order_is_msb_first(self) -> None:
        np.testing.assert_array_equal(
            binary4_bits(np.asarray([2, 8, 13], dtype=np.uint32)),
            np.asarray(
                [[0, 0, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1]],
                dtype=np.uint32,
            ),
        )

    def test_audit_records_boundaries_and_widths(self) -> None:
        thermo4 = encoding_audit("thermometer4_feature_matched")
        thermo15 = encoding_audit("thermometer15_level_matched")

        self.assertEqual(thermo4["quantization_boundaries"], [0.2, 0.4, 0.6, 0.8])
        self.assertEqual(thermo4["feature_count"], 240)
        self.assertEqual(thermo15["feature_count"], 900)
        self.assertEqual(thermo15["boundary_rule"], "ties-to-even")

    def test_old_baseline_snapshot_still_loads(self) -> None:
        arrays, metadata = load_shared_snapshot(PROJECT_ROOT / "temp" / "class_sum_tmu")

        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(arrays["X_train"].shape, (150, 240))


if __name__ == "__main__":
    unittest.main()
