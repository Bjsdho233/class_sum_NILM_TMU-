"""Encoding 消融 runner 测试。"""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from class_sum_rtm_nilm.config import MODEL_SEEDS, make_config
from class_sum_rtm_nilm.data import sha256_array
from class_sum_rtm_nilm.encoding_ablation import (
    _paired_summary_rows,
    _safe_new_dir,
    build_paired_rows,
    check_baseline_parity,
    launch_worker,
    save_common_snapshot,
    summarize_existing,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _record(array: np.ndarray) -> dict:
    return {
        "sha256": sha256_array(array),
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }


class OutputSafetyTests(unittest.TestCase):
    def test_nonempty_output_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline"
            baseline.mkdir()
            output = root / "output"
            output.mkdir()
            (output / "old.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _safe_new_dir(output, baseline)

    def test_baseline_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            baseline = Path(temporary) / "baseline"
            baseline.mkdir()
            with self.assertRaises(ValueError):
                _safe_new_dir(baseline, baseline)


class PairedRowsTests(unittest.TestCase):
    @staticmethod
    def _row(encoding: str, group_id: str, value: float) -> dict:
        return {
            "encoding": encoding,
            "seed": 4001,
            "split": "test",
            "level": "group",
            "group_id": group_id,
            "focus": "fridge",
            "route": "fridge->microwave",
            "method": "",
            "device": "fridge",
            "metric": "pair_retention_ratio",
            "value": value,
        }

    def test_pairs_by_seed_and_group(self) -> None:
        base = {
            "seed": 4001,
            "split": "test",
            "level": "group",
            "group_id": "g1",
            "focus": "fridge",
            "route": "fridge->microwave",
            "method": "",
            "device": "fridge",
            "metric": "E_pair",
        }
        rows = [
            {**base, "encoding": "binary4_reference", "value": -2.0},
            {**base, "encoding": "thermometer4_feature_matched", "value": 1.0},
            {**base, "encoding": "thermometer15_level_matched", "value": 4.0},
        ]
        paired = build_paired_rows(rows)
        self.assertEqual(len(paired), 2)
        self.assertEqual([row["delta"] for row in paired], [3.0, 6.0])

    def test_duplicate_identity_is_rejected(self) -> None:
        rows = [
            self._row("binary4_reference", "g1", 1.0),
            self._row("binary4_reference", "g1", 1.0),
            self._row("thermometer4_feature_matched", "g1", 2.0),
            self._row("thermometer15_level_matched", "g1", 3.0),
        ]
        with self.assertRaises(RuntimeError):
            build_paired_rows(rows)

    def test_missing_identity_is_rejected(self) -> None:
        rows = [
            self._row("binary4_reference", "g1", 1.0),
            self._row("thermometer15_level_matched", "g1", 3.0),
        ]
        with self.assertRaises(RuntimeError):
            build_paired_rows(rows)

    def test_nonfinite_retention_uses_common_groups_only(self) -> None:
        rows = []
        for encoding, finite in (
            ("binary4_reference", 1.0),
            ("thermometer4_feature_matched", 3.0),
            ("thermometer15_level_matched", 4.0),
        ):
            rows.append(self._row(encoding, "g1", finite))
            rows.append(self._row(encoding, "g2", math.nan))

        paired = build_paired_rows(rows)
        summary = _paired_summary_rows(paired)
        row = next(
            item
            for item in summary
            if item["comparison"].startswith("thermometer4")
            and item["level"] == "overall_group"
        )
        self.assertEqual(row["n_pairs"], 1)
        self.assertEqual(row["seed_4001_n_pairs"], 1)
        self.assertEqual(row["mean_delta"], 2.0)


class WorkerIsolationTests(unittest.TestCase):
    def test_launches_python_module_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "variant"

            def fake_run(command: list[str], **_: object) -> SimpleNamespace:
                _write_json(output / "multiseed_summary.json", {"ok": True})
                self.assertEqual(command[1:4], ["-B", "-m", "class_sum_rtm_nilm.encoding_ablation"])
                self.assertIn("--worker", command)
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch(
                "class_sum_rtm_nilm.encoding_ablation.subprocess.run",
                side_effect=fake_run,
            ):
                result = launch_worker(
                    "binary4_reference",
                    output,
                    root / "common.npz",
                    root / "metadata.json",
                    (4001,),
                    make_plots=False,
                )
            self.assertTrue(result["ok"])
            process = json.loads((output / "worker_process.json").read_text(encoding="utf-8"))
            self.assertEqual(process["returncode"], 0)

    def test_real_worker_order_keeps_same_seed_raw_sums(self) -> None:
        config = make_config(
            {
                "simulator": {
                    "train_n_per_class": 1,
                    "validation_groups_per_route": 1,
                    "test_groups_per_route": 1,
                },
                "tm": {"epochs": 1},
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            common_npz, metadata, _ = save_common_snapshot(root, config)
            first = root / "thermometer4_first"
            middle = root / "thermometer15"
            repeat = root / "thermometer4_repeat"
            launch_worker(
                "thermometer4_feature_matched",
                first,
                common_npz,
                metadata,
                (4001,),
                make_plots=False,
            )
            launch_worker(
                "thermometer15_level_matched",
                middle,
                common_npz,
                metadata,
                (4001,),
                make_plots=False,
            )
            launch_worker(
                "thermometer4_feature_matched",
                repeat,
                common_npz,
                metadata,
                (4001,),
                make_plots=False,
            )
            with np.load(
                first / "seed_4001" / "raw_class_sums.npz", allow_pickle=False
            ) as left, np.load(
                repeat / "seed_4001" / "raw_class_sums.npz", allow_pickle=False
            ) as right:
                self.assertEqual(set(left.files), set(right.files))
                for name in left.files:
                    np.testing.assert_array_equal(left[name], right[name])


class ExistingReportTests(unittest.TestCase):
    def test_rebuilds_only_derived_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_json(root / "run_complete.json", {"ok": True})
            _write_json(root / "baseline_parity.json", {"passed": True})
            _write_json(root / "rng_reproducibility.json", {"passed": True})
            _write_json(root / "baseline_audit.json", {"ok": True})
            manifest = {"binary4_reference/seed_4001/model.pkl": "abc"}
            with (
                patch("class_sum_rtm_nilm.encoding_ablation.load_common_snapshot"),
                patch(
                    "class_sum_rtm_nilm.encoding_ablation._encoding_manifest",
                    side_effect=(manifest, manifest),
                ),
                patch(
                    "class_sum_rtm_nilm.encoding_ablation._write_derived_outputs",
                    return_value=([{"row": 1}], [{"row": 2}]),
                ),
                patch("class_sum_rtm_nilm.encoding_ablation.launch_worker") as worker,
            ):
                result = summarize_existing(root)
            worker.assert_not_called()
            revision = json.loads(
                (root / "report_revision.json").read_text(encoding="utf-8")
            )
            self.assertFalse(revision["training_repeated"])
            self.assertEqual(revision["frozen_file_count"], 1)
            self.assertEqual(result["summary_rows"], 1)


class BaselineParityTests(unittest.TestCase):
    def _seed_result(self, seed: int, *, extra: bool = False) -> dict:
        result = {
            "model_seed": seed,
            "runtime_seconds": 1.0,
            "training_history": [
                {"epoch": 1, "train_accuracy": 1.0, "seconds": 0.1}
            ],
            "validation_metrics": {"score": 1.0},
            "test_metrics": {"score": 2.0},
            "thresholds": {"fixed": [0, 0, 0]},
            "raw_class_sum_semantics": {"clip_class_sum": False},
            "array_hashes": {"test": "abc"},
        }
        if extra:
            result["test_metrics"]["new_metric"] = 3.0
            result["model_artifact"] = {"path": "model.pkl"}
        return result

    def test_full_parity_accepts_new_result_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline"
            binary = root / "binary"
            baseline.mkdir()
            binary.mkdir()
            continuous = {
                "train": np.zeros((2, 60), dtype=np.float64),
                "validation": np.ones((2, 60), dtype=np.float64),
                "test": np.full((2, 60), 2.0, dtype=np.float64),
            }
            X = {split: np.zeros((2, 240), dtype=np.uint32) for split in continuous}
            Y = {split: np.zeros((2, 3), dtype=np.uint32) for split in continuous}
            y_train = np.zeros(2, dtype=np.uint32)
            mean = np.zeros(60, dtype=np.float64)
            std = np.ones(60, dtype=np.float64)
            baseline_arrays = {
                **{f"{split}_continuous": value for split, value in continuous.items()},
                **{f"X_{split}": value for split, value in X.items()},
                **{f"Y_{split}": value for split, value in Y.items()},
                "y_train": y_train,
                "encoder_mean": mean,
                "encoder_std": std,
            }
            np.savez_compressed(baseline / "shared_phase2_dataset.npz", **baseline_arrays)
            common_arrays = {
                **{f"{split}_continuous": value for split, value in continuous.items()},
                **{f"Y_{split}": value for split, value in Y.items()},
                "y_train": y_train,
                "encoder_mean": mean,
                "encoder_std": std,
            }
            common_npz = root / "common.npz"
            np.savez_compressed(common_npz, **common_arrays)
            np.savez_compressed(binary / "encoded_dataset.npz", **{f"X_{k}": v for k, v in X.items()})
            hashes = {
                name: _record(value)
                for name, value in baseline_arrays.items()
                if name
                in {
                    "train_continuous",
                    "validation_continuous",
                    "test_continuous",
                    "X_train",
                    "X_validation",
                    "X_test",
                    "y_train",
                    "Y_train",
                    "Y_validation",
                    "Y_test",
                    "encoder_mean",
                    "encoder_std",
                }
            }
            _write_json(baseline / "data_hashes.json", {"target_hashes": hashes})
            metadata = {"counterfactual_metadata": {split: [] for split in continuous}}
            _write_json(baseline / "shared_phase2_metadata.json", metadata)
            common_metadata = root / "metadata.json"
            _write_json(common_metadata, metadata)
            raw = {
                "validation_prediction": np.zeros(2, dtype=np.uint32),
                "validation_class_sums": np.zeros((2, 3), dtype=np.int32),
                "test_prediction": np.zeros(2, dtype=np.uint32),
                "test_class_sums": np.zeros((2, 3), dtype=np.int32),
            }
            for seed in MODEL_SEEDS:
                old_dir = baseline / f"seed_{seed}"
                new_dir = binary / f"seed_{seed}"
                old_dir.mkdir()
                new_dir.mkdir()
                np.savez_compressed(old_dir / "raw_class_sums.npz", **raw)
                np.savez_compressed(new_dir / "raw_class_sums.npz", **raw)
                _write_json(old_dir / "seed_result.json", self._seed_result(seed))
                _write_json(new_dir / "seed_result.json", self._seed_result(seed, extra=True))
            summary_row = {
                "metric": "model_seed",
                "n_seeds": 5,
                "mean": 4003.0,
                "std": 1.0,
                "min": 4001.0,
                "max": 4005.0,
                **{f"seed_{seed}": float(seed) for seed in MODEL_SEEDS},
            }
            for directory in (baseline, binary):
                _write_json(directory / "multiseed_summary.json", {"summary_rows": [summary_row]})
                with (directory / "multiseed_summary.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(summary_row))
                    writer.writeheader()
                    writer.writerow(summary_row)
            report = check_baseline_parity(
                baseline, binary, common_npz, common_metadata
            )
            self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
