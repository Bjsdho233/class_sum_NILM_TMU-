"""Round 3A objective 消融测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from class_sum_rtm_nilm.config import CLASS_NAMES, MODEL_SEEDS
from class_sum_rtm_nilm.objective_ablation import (
    CONDITIONS,
    EXPERIMENT_ID,
    EXPERIMENT_NAME,
    FROZEN_ARCHIVE,
    PRIMARY_GROUP_PAIRED_METRICS,
    _capacity_comparison_metric,
    _clean_paired_delta,
    _paired_delta_is_positive,
    apply_background_constrained,
    assemble_detector_scores,
    calibrate_background_constrained,
    child_seed,
    conditional_retention,
    cross_talk_rows,
    detector_worker_command,
    experiment_design,
    launch_detector,
    load_frozen_data,
    run_detector_worker,
    summarize_cross_talk,
    validate_data_contract,
    verify_multiclass_references,
)


EXPECTED_CHILD_SEEDS = {
    4001: (3128901855, 599029896, 2139074655),
    4002: (2377668939, 4017247776, 3593098656),
    4003: (3765266615, 1022361706, 885602160),
    4004: (2148852609, 214607173, 2608344546),
    4005: (116107519, 1339091913, 1256756794),
}

EXPECTED_X_HASHES = {
    "binary4": {
        "X_train": "1acf9ae501ec34961b00c524aaa8780e5523ca1876d20b477b1d00f424783a34",
        "X_validation": "b19e69c81dec50ffcf9c69d65a4e3594bba98ef9fc224a7fe4b966f2c0d523d1",
        "X_test": "317ddbf30bf9bcfe89caa884e5b8453eb5d17749d1ebc548a4ad1625c8686d1a",
    },
    "thermometer4": {
        "X_train": "72168b197456147e24e027720c6ba102d6f5be2cdd053be4b2d3644e3182c9f6",
        "X_validation": "79d66027817ed3d917a53c9de0b461c54ee2a24aa6d858705a68c0b0b397dc98",
        "X_test": "951ce337c805052d62acd0575b46b1084271f94a723834c9dd365d2571073b1c",
    },
}


class PairedSchemaTests(unittest.TestCase):
    def test_all_group_comparison_fields_share_one_numeric_schema(self) -> None:
        self.assertEqual(
            len(PRIMARY_GROUP_PAIRED_METRICS),
            len(set(PRIMARY_GROUP_PAIRED_METRICS)),
        )
        self.assertIn("focus_triple_minus_pair", PRIMARY_GROUP_PAIRED_METRICS)
        self.assertIn(
            "focus_triple_minus_pair_normalized", PRIMARY_GROUP_PAIRED_METRICS
        )

    def test_cross_capacity_E_uses_normalized_scores(self) -> None:
        self.assertEqual(
            _capacity_comparison_metric("ovr50", "E_pair"),
            "E_pair_normalized",
        )
        self.assertEqual(
            _capacity_comparison_metric("ovr100", "E_pair"),
            "E_pair",
        )

    def test_floating_zero_is_not_a_positive_paired_delta(self) -> None:
        self.assertEqual(_clean_paired_delta(1.7e-19), 0.0)
        self.assertFalse(_paired_delta_is_positive(1.7e-19))
        self.assertTrue(_paired_delta_is_positive(1e-6))


class FrozenDataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.binary, cls.binary_record = load_frozen_data("binary4")
        cls.thermometer, cls.thermometer_record = load_frozen_data("thermometer4")

    def test_frozen_files_and_encoded_hashes(self) -> None:
        expected_files = {
            "common_file_sha256": (
                "4d3ba606a575f3989da4f1ab943f363bfe557202fb17141299c7cd0e133f0da9"
            ),
            "metadata_file_sha256": (
                "7968b287bca0eee2a2bb15613c212600baba985d655d674ce8fd005e51588e82"
            ),
        }
        for record in (self.binary_record, self.thermometer_record):
            for key, value in expected_files.items():
                self.assertEqual(record[key], value)

        self.assertEqual(
            self.binary_record["encoded_file_sha256"],
            "debf0d3beedae60a0ae36942dcfd24fb555e7d982c47ce177124df8d7143e849",
        )
        self.assertEqual(
            self.thermometer_record["encoded_file_sha256"],
            "a2bfd7f08b7de990dbe03444fb0909999a8c05118665e6ab1ff79a9a333f5c38",
        )
        for encoding, record in (
            ("binary4", self.binary_record),
            ("thermometer4", self.thermometer_record),
        ):
            for name, expected in EXPECTED_X_HASHES[encoding].items():
                self.assertEqual(record["encoded_arrays"][name]["sha256"], expected)

    def test_frozen_X_shapes_dtype_and_binary_reference(self) -> None:
        expected_shapes = {
            "train": (150, 240),
            "validation": (240, 240),
            "test": (240, 240),
        }
        for datasets in (self.binary, self.thermometer):
            for split, shape in expected_shapes.items():
                X = datasets[split]["X"]
                self.assertEqual(X.shape, shape)
                self.assertEqual(X.dtype, np.uint32)
                self.assertTrue(X.flags.c_contiguous)
                self.assertTrue(np.isin(X, (0, 1)).all())

        with np.load(
            FROZEN_ARCHIVE / "binary4_reference" / "encoded_dataset.npz",
            allow_pickle=False,
        ) as frozen, np.load(
            Path("temp/class_sum_tmu/shared_phase2_dataset.npz"),
            allow_pickle=False,
        ) as baseline:
            for split in ("train", "validation", "test"):
                np.testing.assert_array_equal(
                    frozen[f"X_{split}"], baseline[f"X_{split}"]
                )

    def test_shared_labels_metadata_and_train_scope(self) -> None:
        for split in ("train", "validation", "test"):
            np.testing.assert_array_equal(
                self.binary[split]["labels"], self.thermometer[split]["labels"]
            )
            self.assertEqual(
                self.binary[split]["info"], self.thermometer[split]["info"]
            )

        train = self.binary["train"]
        self.assertTrue(np.all(train["labels"].sum(axis=1) == 1))
        self.assertEqual(
            [int(train["labels"][:, index].sum()) for index in range(3)],
            [50, 50, 50],
        )
        self.assertTrue(
            all(row["variant"] == "isolated" and row["k"] == 1 for row in train["info"])
        )
        for device_id in range(3):
            target = train["labels"][:, device_id]
            self.assertEqual((int(target.sum()), int(np.sum(target == 0))), (50, 100))

        contract = validate_data_contract()
        self.assertTrue(contract["passed"])
        self.assertFalse(contract["train_contains_background"])
        self.assertFalse(contract["train_contains_overlap"])
        self.assertEqual(contract["rows"], {"train": 150, "validation": 240, "test": 240})
        with self.assertRaises(ValueError):
            load_frozen_data("thermometer15")


class ExperimentDesignTests(unittest.TestCase):
    def test_six_conditions_are_complete_and_human_readable(self) -> None:
        self.assertEqual(len(CONDITIONS), 6)
        self.assertEqual(len({item["condition_id"] for item in CONDITIONS}), 6)
        self.assertEqual(
            {(item["encoding"], item["number_of_clauses"]) for item in CONDITIONS},
            {
                ("binary4", 50),
                ("binary4", 100),
                ("thermometer4", 50),
                ("thermometer4", 100),
            },
        )
        self.assertEqual(
            sum(item["architecture"] == "one_three_class_multiclass_tm" for item in CONDITIONS),
            2,
        )
        self.assertEqual(
            sum(
                item["architecture"] == "three_independent_one_vs_rest_binary_tms"
                for item in CONDITIONS
            ),
            4,
        )
        for item in CONDITIONS:
            display = item["condition_display_name"]
            self.assertNotEqual(display, item["condition_id"])
            self.assertIn("encoding", display)
            self.assertIn("TM", display)
            self.assertIn(str(item["number_of_clauses"]), display)

        design = experiment_design()
        self.assertEqual(design["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(design["experiment_name"], EXPERIMENT_NAME)
        self.assertEqual(design["model_root_seeds"], list(MODEL_SEEDS))
        self.assertEqual(design["training"]["background_rows"], 0)
        self.assertEqual(design["training"]["overlap_rows"], 0)

    def test_child_seed_mapping_is_frozen_and_condition_independent(self) -> None:
        actual = {
            root_seed: tuple(child_seed(root_seed, device_id) for device_id in range(3))
            for root_seed in MODEL_SEEDS
        }
        self.assertEqual(actual, EXPECTED_CHILD_SEEDS)
        self.assertEqual(len({seed for values in actual.values() for seed in values}), 15)

        mapping = experiment_design()["child_seed_mapping"]
        for root_seed, values in EXPECTED_CHILD_SEEDS.items():
            self.assertEqual(
                tuple(mapping[str(root_seed)][device] for device in CLASS_NAMES),
                values,
            )


class ScoreAssemblyTests(unittest.TestCase):
    @staticmethod
    def _write_detector(path: Path, raw: np.ndarray) -> None:
        path.mkdir(parents=True)
        native = np.argmax(raw, axis=1).astype(np.uint32)
        np.savez_compressed(
            path / "raw_scores.npz",
            validation_native_prediction=native,
            validation_class_sums=raw,
            validation_S_absent=raw[:, 0],
            validation_S_present=raw[:, 1],
            validation_margin=raw[:, 1] - raw[:, 0],
        )

    def test_device_columns_raw_semantics_and_tie_to_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_by_device = {
                "fridge": np.asarray([[-3, 4], [2, 2], [5, -1]], dtype=np.int32),
                "microwave": np.asarray([[-2, 5], [1, 1], [4, 0]], dtype=np.int32),
                "dishwasher": np.asarray([[-1, 6], [0, 0], [3, 1]], dtype=np.int32),
            }
            for device, raw in raw_by_device.items():
                self._write_detector(root / device, raw)

            detector_dirs = {
                device: root / device for device in reversed(CLASS_NAMES)
            }
            assembled = assemble_detector_scores(detector_dirs, "validation")
            for device_id, device in enumerate(CLASS_NAMES):
                raw = raw_by_device[device]
                np.testing.assert_array_equal(
                    assembled["raw_binary_class_sums"][:, device_id], raw
                )
                np.testing.assert_array_equal(assembled["S_absent"][:, device_id], raw[:, 0])
                np.testing.assert_array_equal(assembled["S_present"][:, device_id], raw[:, 1])
                np.testing.assert_array_equal(
                    assembled["margin"][:, device_id], raw[:, 1] - raw[:, 0]
                )
                self.assertEqual(int(assembled["native_prediction"][1, device_id]), 0)


class MetricExtensionTests(unittest.TestCase):
    def test_background_constrained_threshold_maximizes_recall(self) -> None:
        labels = np.zeros((22, 3), dtype=np.uint32)
        labels[:2] = 1
        scores = np.empty((22, 3), dtype=np.int32)
        scores[:2] = np.asarray([[18, 18, 18], [21, 21, 21]], dtype=np.int32)
        scores[2:] = np.arange(20, dtype=np.int32)[:, None]

        calibration = calibrate_background_constrained(scores, labels)
        self.assertEqual(calibration["selected_on"], "validation only")
        self.assertEqual(calibration["thresholds"], [19, 19, 19])
        for detail in calibration["per_device"].values():
            self.assertEqual(detail["validation_absent_fpr"], 0.05)
            self.assertEqual(detail["validation_recall"], 0.5)
        prediction = apply_background_constrained(scores, calibration)
        self.assertEqual(prediction.dtype, np.uint32)
        self.assertTrue(np.all(prediction[:2].sum(axis=0) == 1))

    @staticmethod
    def _group_info(split: str) -> list[dict]:
        variants = (
            ("background", []),
            ("isolated", ["fridge"]),
            ("pair", ["fridge", "microwave"]),
            ("triple", list(CLASS_NAMES)),
        )
        return [
            {
                "split": split,
                "counterfactual_group_id": f"{split}-g0",
                "variant": variant,
                "focus_appliance": "fridge",
                "overlap_appliance": "microwave",
                "active_set": active_set,
                "k": len(active_set),
            }
            for variant, active_set in variants
        ]

    def test_cross_talk_and_conditional_retention(self) -> None:
        scores = np.asarray(
            [[0, 0, 0], [3, 2, -1], [4, 5, 2], [6, 7, 8]], dtype=np.int32
        )
        datasets = {
            split: {"info": self._group_info(split)} for split in ("validation", "test")
        }
        rows = cross_talk_rows(
            datasets,
            {"validation": scores, "test": scores},
            normalization_bound=50,
        )
        self.assertEqual(len(rows), 18)
        summary = summarize_cross_talk(rows, "validation")
        self.assertEqual(summary["isolated"]["inactive_positive_rate"], 0.5)
        self.assertEqual(summary["pair"]["inactive_positive_rate"], 1.0)
        self.assertEqual(summary["pair"]["active_minus_max_inactive"]["mean"], 2.5)
        self.assertIsNone(summary["triple"]["inactive_positive_rate"])

        delta_rows = [
            {
                "split": "validation",
                "focus_appliance": "fridge",
                "overlap_appliance": "microwave",
                "E_iso": 2,
                "E_pair": 1,
                "E_triple": -1,
            },
            {
                "split": "validation",
                "focus_appliance": "fridge",
                "overlap_appliance": "dishwasher",
                "E_iso": 0,
                "E_pair": 10,
                "E_triple": 10,
            },
            {
                "split": "validation",
                "focus_appliance": "microwave",
                "overlap_appliance": "fridge",
                "E_iso": -1,
                "E_pair": 2,
                "E_triple": 3,
            },
            {
                "split": "validation",
                "focus_appliance": "dishwasher",
                "overlap_appliance": "microwave",
                "E_iso": 4,
                "E_pair": 8,
                "E_triple": 4,
            },
        ]
        retention = conditional_retention(delta_rows, "validation")
        overall = retention["overall"]
        self.assertEqual(overall["n_groups"], 4)
        self.assertEqual(overall["n_E_iso_positive"], 2)
        self.assertEqual(overall["P_E_pair_positive_given_E_iso_positive"], 1.0)
        self.assertEqual(overall["P_E_triple_positive_given_E_iso_positive"], 0.5)
        self.assertEqual(overall["pair_retention_E_iso_positive_only"]["median"], 1.25)
        self.assertEqual(overall["triple_retention_E_iso_positive_only"]["median"], 0.25)


class WorkerAndParityTests(unittest.TestCase):
    def test_multiclass_frozen_reference_parity(self) -> None:
        report = verify_multiclass_references()
        self.assertTrue(report["passed"])
        self.assertTrue(report["prior_encoding_ablation_gate_passed"])
        self.assertTrue(
            all(report["binary4_equals_original_multiclass_baseline"].values())
        )
        for encoding in ("binary4", "thermometer4"):
            condition = report["conditions"][encoding]
            self.assertTrue(condition["all_condition_files_equal"])
            self.assertTrue(condition["summary_json_equal"])
            self.assertTrue(condition["summary_csv_equal"])
            self.assertEqual(set(condition["seed_arrays"]), {str(seed) for seed in MODEL_SEEDS})

    def test_detector_worker_command_is_one_python_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = [
                detector_worker_command(
                    root / device,
                    "binary4_ovr100",
                    4001,
                    device,
                )
                for device in CLASS_NAMES
            ]
        self.assertEqual(len({tuple(command) for command in commands}), 3)
        for device, command in zip(CLASS_NAMES, commands):
            self.assertEqual(command[0], sys.executable)
            self.assertEqual(
                command[1:4], ["-B", "-m", "class_sum_rtm_nilm.objective_ablation"]
            )
            self.assertIn("--detector-worker", command)
            self.assertEqual(command[command.index("--device") + 1], device)
            self.assertEqual(command[command.index("--root-seed") + 1], "4001")

    def test_launch_detector_records_independent_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fridge"

            def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
                output.mkdir(parents=True)
                (output / "detector_result.json").write_text(
                    json.dumps({"child_seed": EXPECTED_CHILD_SEEDS[4001][0]}),
                    encoding="utf-8",
                )
                self.assertEqual(kwargs["cwd"], Path(__file__).resolve().parents[1])
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch(
                "class_sum_rtm_nilm.objective_ablation.subprocess.run",
                side_effect=fake_run,
            ) as mocked:
                result = launch_detector(
                    output, "binary4_ovr100", 4001, "fridge"
                )

            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(result["child_seed"], EXPECTED_CHILD_SEEDS[4001][0])
            process = json.loads(
                (output / "worker_process.json").read_text(encoding="utf-8")
            )
            self.assertTrue(process["independent_python_process"])


class RecordingAdapter:
    instances: list["RecordingAdapter"] = []

    def __init__(self, config: dict, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.fit_X = None
        self.predict_X = []
        self.reload_sets = None
        type(self).instances.append(self)

    def fit_epochs(self, X: np.ndarray, y: np.ndarray) -> list[dict]:
        self.fit_X = X
        self.fit_y = y
        return [{"epoch": 1, "train_accuracy": 1.0, "seconds": 0.0}]

    def predict_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        self.predict_X.append(X)
        raw = np.zeros((len(X), 2), dtype=np.int32)
        native = np.zeros(len(X), dtype=np.uint32)
        return {
            "native_prediction": native,
            "raw_class_sums": raw,
            "S_absent": raw[:, 0],
            "S_present": raw[:, 1],
            "margin": raw[:, 1] - raw[:, 0],
        }

    def save_model(self, path: Path, check_sets: dict[str, np.ndarray]) -> dict:
        path.write_bytes(b"model")
        self.reload_sets = check_sets
        return {
            "file": path.name,
            "sha256": "0" * 64,
            "bytes": 5,
            "reload_checks": {name: True for name in check_sets},
            "reload_raw_class_sums_equal": True,
        }


class FitScopeTests(unittest.TestCase):
    def test_detector_fit_sees_train_only(self) -> None:
        train_X = np.zeros((150, 240), dtype=np.uint32)
        validation_X = np.ones((4, 240), dtype=np.uint32)
        test_X = np.full((4, 240), 1, dtype=np.uint32)
        train_labels = np.eye(3, dtype=np.uint32)[np.arange(150) % 3]
        eval_labels = np.asarray(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.uint32
        )

        def info(split: str) -> list[dict]:
            return [
                {
                    "split": split,
                    "counterfactual_group_id": f"{split}-g{index}",
                    "variant": "isolated",
                    "focus_appliance": CLASS_NAMES[int(np.argmax(label))],
                    "overlap_appliance": "microwave",
                    "active_set": [CLASS_NAMES[int(np.argmax(label))]],
                    "k": 1,
                }
                for index, label in enumerate(eval_labels)
            ]

        datasets = {
            "train": {"X": train_X, "labels": train_labels, "info": []},
            "validation": {
                "X": validation_X,
                "labels": eval_labels,
                "info": info("validation"),
            },
            "test": {"X": test_X, "labels": eval_labels, "info": info("test")},
        }
        RecordingAdapter.instances.clear()
        with tempfile.TemporaryDirectory() as temporary, patch(
            "class_sum_rtm_nilm.objective_ablation.load_frozen_data",
            return_value=(datasets, {"source": "test"}),
        ), patch(
            "class_sum_rtm_nilm.objective_ablation.TMUBinaryDetectorAdapter",
            RecordingAdapter,
        ):
            output = Path(temporary) / "detector"
            result = run_detector_worker(
                output, "binary4_ovr100", 4001, "fridge", Path(temporary)
            )

        adapter = RecordingAdapter.instances[0]
        self.assertIs(adapter.fit_X, train_X)
        self.assertEqual((int(adapter.fit_y.sum()), int(np.sum(adapter.fit_y == 0))), (50, 100))
        self.assertEqual(adapter.predict_X, [validation_X, test_X])
        self.assertEqual(adapter.reload_sets, {"validation": validation_X, "test": test_X})
        self.assertEqual(result["training_label_counts"], {"0": 100, "1": 50})


if __name__ == "__main__":
    unittest.main()
