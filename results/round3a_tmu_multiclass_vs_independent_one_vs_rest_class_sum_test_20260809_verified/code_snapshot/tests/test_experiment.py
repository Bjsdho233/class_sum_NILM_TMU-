"""TMU 实验流程测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from class_sum_rtm_nilm import experiment
from class_sum_rtm_nilm.config import CLASS_NAMES, CLASS_TO_ID, MODEL_SEEDS, make_config
from class_sum_rtm_nilm.metrics import calibrate_thresholds as real_calibrate_thresholds


SOURCE_ROOT = Path(r"D:\projects\class_sum_NILM")


class FakeAdapter:
    """返回固定三分类 class sum 的测试替身。"""

    instances: list["FakeAdapter"] = []

    def __init__(self, tm_config: dict, seed: int) -> None:
        self.tm_config = dict(tm_config)
        self.seed = int(seed)
        self.fit_inputs: tuple[np.ndarray, np.ndarray, int] | None = None
        type(self).instances.append(self)

    def fit_epochs(self, X: np.ndarray, y: np.ndarray, epochs: int) -> list[dict]:
        if X.dtype != np.uint32 or X.ndim != 2 or X.shape[1] != 240:
            raise AssertionError("experiment did not provide TMU-compatible X")
        if y.dtype != np.uint32 or y.ndim != 1 or set(y.tolist()) != {0, 1, 2}:
            raise AssertionError("experiment did not provide three-class uint32 y")
        self.fit_inputs = (X, y, int(epochs))
        return [
            {"epoch": epoch, "train_accuracy": 1.0, "seconds": 0.0}
            for epoch in range(1, int(epochs) + 1)
        ]

    def predict_raw(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if X.dtype != np.uint32 or X.ndim != 2 or X.shape[1] != 240:
            raise AssertionError("experiment did not provide TMU-compatible X")
        # 每组依次是 background、isolated、pair、triple，分数保持在 [-50, 50]。
        path = np.asarray(
            [
                [-6, -5, -4],
                [9, -4, -3],
                [8, 7, -2],
                [7, 6, 5],
            ],
            dtype=np.int32,
        )
        sums = path[np.arange(len(X)) % 4].copy()
        prediction = np.argmax(sums, axis=1).astype(np.uint32)
        return prediction, sums


def _counterfactual_info(
    split: str,
    focus: str,
    partner: str,
    group_id: str,
) -> tuple[list[dict], np.ndarray]:
    third = next(name for name in CLASS_NAMES if name not in (focus, partner))
    active_sets = (
        (),
        (focus,),
        (focus, partner),
        (focus, partner, third),
    )
    variants = ("background", "isolated", "pair", "triple")
    info = [
        {
            "split": split,
            "counterfactual_group_id": group_id,
            "variant": variant,
            "focus_appliance": focus,
            "overlap_appliance": partner,
            "active_set": list(active_set),
            "k": len(active_set),
            "window_start": 0,
            "window_end": 300,
        }
        for variant, active_set in zip(variants, active_sets)
    ]
    labels = np.zeros((4, 3), dtype=np.uint32)
    for row, active_set in enumerate(active_sets):
        for name in active_set:
            labels[row, CLASS_TO_ID[name]] = 1
    return info, labels


def _tiny_datasets() -> dict:
    train_X = np.zeros((3, 240), dtype=np.uint32)
    train_X[np.arange(3), np.arange(3)] = 1
    train_labels = np.eye(3, dtype=np.uint32)
    validation_info, validation_labels = _counterfactual_info(
        "validation", "fridge", "microwave", "validation-group"
    )
    # test 使用不同 active route，便于发现校准误用了 test 标签。
    test_info, test_labels = _counterfactual_info(
        "test", "dishwasher", "microwave", "test-group"
    )
    validation_X = np.zeros((4, 240), dtype=np.uint32)
    test_X = np.zeros((4, 240), dtype=np.uint32)
    validation_X[:, :3] = validation_labels
    test_X[:, :3] = test_labels
    return {
        "train": {
            "X": train_X,
            "labels": train_labels,
            "class_ids": np.arange(3, dtype=np.uint32),
            "info": [],
        },
        "validation": {
            "X": validation_X,
            "labels": validation_labels,
            "class_ids": np.full(4, np.iinfo(np.uint32).max, dtype=np.uint32),
            "info": validation_info,
        },
        "test": {
            "X": test_X,
            "labels": test_labels,
            "class_ids": np.full(4, np.iinfo(np.uint32).max, dtype=np.uint32),
            "info": test_info,
        },
    }


class ExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeAdapter.instances.clear()

    def test_calibration_receives_validation_labels_only(self) -> None:
        datasets = _tiny_datasets()
        captured: list[np.ndarray] = []

        def calibration_spy(class_sums: np.ndarray, labels: np.ndarray) -> dict:
            captured.append(labels)
            return real_calibrate_thresholds(class_sums, labels)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(
                experiment,
                "calibrate_thresholds",
                side_effect=calibration_spy,
            ):
                experiment.run_single_seed(
                    output,
                    datasets,
                    make_config({"tm": {"epochs": 1}}),
                    4001,
                    adapter_factory=FakeAdapter,
                    make_plots=False,
                )

            self.assertEqual(len(captured), 1)
            self.assertIs(captured[0], datasets["validation"]["labels"])
            self.assertIsNot(captured[0], datasets["test"]["labels"])
            self.assertFalse(
                np.array_equal(captured[0], datasets["test"]["labels"]),
                "test fixture must remain distinguishable from validation labels",
            )
            run_config = json.loads(
                (output / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                run_config["threshold_calibration"],
                "overlap validation labels; disclosed",
            )
            self.assertFalse(run_config["test_labels_used_for_selection"])

    def test_tiny_five_seed_end_to_end_writes_complete_seed_directories(self) -> None:
        tiny_config = make_config(
            {
                "simulator": {
                    "train_n_per_class": 1,
                    "validation_groups_per_route": 1,
                    "test_groups_per_route": 1,
                },
                "tm": {"epochs": 1},
            }
        )
        required_seed_files = {
            "training_history.csv",
            "thresholds.json",
            "validation_metrics.json",
            "test_metrics.json",
            "validation_raw_class_sums.csv",
            "test_raw_class_sums.csv",
            "counterfactual_deltas.csv",
            "raw_class_sums.npz",
            "seed_result.json",
            "run_config.json",
        }
        required_root_files = {
            "audit_snapshot.json",
            "tmu_api_audit.json",
            "shared_phase2_dataset.npz",
            "shared_phase2_metadata.json",
            "data_hashes.json",
            "multiseed_summary.csv",
            "multiseed_summary.json",
            "tmu_vs_han_context.json",
        }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = experiment.run_multiseed(
                output,
                config=tiny_config,
                seeds=MODEL_SEEDS,
                adapter_factory=FakeAdapter,
                require_source_reference=False,
                source_root=SOURCE_ROOT,
                formal=False,
                make_plots=False,
            )

            self.assertEqual(summary["model_seeds"], list(MODEL_SEEDS))
            self.assertEqual([item.seed for item in FakeAdapter.instances], list(MODEL_SEEDS))
            self.assertEqual(len(FakeAdapter.instances), 5)
            self.assertTrue(required_root_files.issubset({path.name for path in output.iterdir()}))
            for seed in MODEL_SEEDS:
                with self.subTest(seed=seed):
                    seed_dir = output / f"seed_{seed}"
                    self.assertTrue(seed_dir.is_dir())
                    self.assertTrue(
                        required_seed_files.issubset(
                            {path.name for path in seed_dir.iterdir()}
                        )
                    )
                    metrics = json.loads(
                        (seed_dir / "test_metrics.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(
                        set(metrics["methods"]),
                        {
                            "argmax_one_hot",
                            "fixed_per_class",
                            "dynamic_mvp",
                            "always_off",
                            "always_on",
                        },
                    )
                    self.assertEqual(metrics["methods"]["always_off"]["k0_fpr"], 0.0)
                    self.assertEqual(metrics["methods"]["always_on"]["k0_fpr"], 1.0)


if __name__ == "__main__":
    unittest.main()
