"""Round 3A：multiclass 与独立 one-vs-rest 对照。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import tmu

from .config import CLASS_NAMES, CLASS_TO_ID, MODEL_SEEDS
from .data import sha256_array, write_json
from .metrics import (
    apply_methods,
    calibrate_thresholds,
    counterfactual_delta_rows,
    multilabel_metrics,
    split_metrics,
    summarize_counterfactual,
)
from .tmu_ovr_adapter import TMUBinaryDetectorAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = "round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test"
EXPERIMENT_NAME = (
    "Round 3A — TMU multiclass versus independent one-vs-rest class-sum test"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "temp"
    / "round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809"
)
DEFAULT_ARCHIVE_DIR = (
    PROJECT_ROOT
    / "results"
    / "round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809_verified"
)
FROZEN_ARCHIVE = (
    PROJECT_ROOT / "results" / "phase2_tmu_encoding_ablation_20260809_verified"
)
LIVE_ENCODING_RESULTS = PROJECT_ROOT / "temp" / "class_sum_tmu_encoding_ablation"
LIVE_BINARY_BASELINE = PROJECT_ROOT / "temp" / "class_sum_tmu"
SPLITS = ("train", "validation", "test")
ENCODING_PATHS = {
    "binary4": "binary4_reference",
    "thermometer4": "thermometer4_feature_matched",
}
PAIRED_DELTA_ATOL = 1e-12


def _clean_paired_delta(value: float) -> float:
    value = float(value)
    return 0.0 if abs(value) <= PAIRED_DELTA_ATOL else value


def _paired_delta_is_positive(value: float) -> bool:
    return float(value) > PAIRED_DELTA_ATOL


def condition_matrix() -> tuple[dict, ...]:
    return (
        {
            "condition_id": "binary4_multiclass100",
            "condition_display_name": (
                "Ordinary binary 4-bit encoding with one three-class multiclass TM, "
                "100 clauses per class"
            ),
            "encoding": "binary4",
            "architecture": "one_three_class_multiclass_tm",
            "number_of_clauses": 100,
            "model_count": 1,
            "total_class_clauses": 300,
            "clauses_per_target_class": 100,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 150,
            "source": "strictly_reused_frozen_five_seed_reference",
        },
        {
            "condition_id": "thermometer4_multiclass100",
            "condition_display_name": (
                "Thermometer 4-bit feature-matched encoding with one three-class "
                "multiclass TM, 100 clauses per class"
            ),
            "encoding": "thermometer4",
            "architecture": "one_three_class_multiclass_tm",
            "number_of_clauses": 100,
            "model_count": 1,
            "total_class_clauses": 300,
            "clauses_per_target_class": 100,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 150,
            "source": "strictly_reused_frozen_five_seed_reference",
        },
        {
            "condition_id": "binary4_ovr100",
            "condition_display_name": (
                "Ordinary binary 4-bit encoding with three independent one-vs-rest "
                "TMs, 100 clauses per class"
            ),
            "encoding": "binary4",
            "architecture": "three_independent_one_vs_rest_binary_tms",
            "number_of_clauses": 100,
            "model_count": 3,
            "total_class_clauses": 600,
            "clauses_per_target_class": 100,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 450,
            "source": "new_independent_binary_training",
        },
        {
            "condition_id": "thermometer4_ovr100",
            "condition_display_name": (
                "Thermometer 4-bit feature-matched encoding with three independent "
                "one-vs-rest TMs, 100 clauses per class"
            ),
            "encoding": "thermometer4",
            "architecture": "three_independent_one_vs_rest_binary_tms",
            "number_of_clauses": 100,
            "model_count": 3,
            "total_class_clauses": 600,
            "clauses_per_target_class": 100,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 450,
            "source": "new_independent_binary_training",
        },
        {
            "condition_id": "binary4_ovr50_total_capacity_matched",
            "condition_display_name": (
                "Ordinary binary 4-bit encoding with total-capacity-matched three "
                "independent one-vs-rest TMs, 50 clauses per class"
            ),
            "encoding": "binary4",
            "architecture": "three_independent_one_vs_rest_binary_tms",
            "number_of_clauses": 50,
            "model_count": 3,
            "total_class_clauses": 300,
            "clauses_per_target_class": 50,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 450,
            "source": "new_independent_binary_training",
        },
        {
            "condition_id": "thermometer4_ovr50_total_capacity_matched",
            "condition_display_name": (
                "Thermometer 4-bit feature-matched encoding with total-capacity-matched "
                "three independent one-vs-rest TMs, 50 clauses per class"
            ),
            "encoding": "thermometer4",
            "architecture": "three_independent_one_vs_rest_binary_tms",
            "number_of_clauses": 50,
            "model_count": 3,
            "total_class_clauses": 300,
            "clauses_per_target_class": 50,
            "training_rows_per_model_per_epoch": 150,
            "training_rows_per_ensemble_per_epoch": 450,
            "source": "new_independent_binary_training",
        },
    )


CONDITIONS = condition_matrix()
CONDITION_BY_ID = {item["condition_id"]: item for item in CONDITIONS}


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def nested_subset_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and nested_subset_equal(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(
            nested_subset_equal(left, right)
            for left, right in zip(expected, actual)
        )
    return expected == actual


def array_record(array: np.ndarray) -> dict:
    value = np.asarray(array)
    return {
        "sha256": sha256_array(value),
        "dtype": value.dtype.str,
        "shape": list(value.shape),
    }


def file_records(root: Path) -> dict[str, dict]:
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): {
            "size": path.stat().st_size,
            "sha256": file_hash(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else [])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: ""
                    if isinstance(value, float) and not math.isfinite(value)
                    else value
                    for key, value in row.items()
                }
            )


def child_seed(root_seed: int, device_id: int) -> int:
    return int(
        np.random.SeedSequence([int(root_seed), int(device_id)]).generate_state(
            1, dtype=np.uint32
        )[0]
    )


def frozen_tm_config(number_of_clauses: int, n_features: int) -> dict:
    return {
        "number_of_clauses": int(number_of_clauses),
        "T": 20,
        "s": 6.0,
        "epochs": 10,
        "platform": "CPU",
        "feature_negation": True,
        "weighted_clauses": False,
        "n_features": int(n_features),
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_frozen_data(
    encoding: str, frozen_dir: Path = FROZEN_ARCHIVE
) -> tuple[dict, dict]:
    if encoding not in ENCODING_PATHS:
        raise ValueError(f"unsupported encoding: {encoding}")
    frozen_dir = Path(frozen_dir)
    recorded = read_json(frozen_dir / "data_hashes.json")
    common_path = frozen_dir / "shared_continuous_dataset.npz"
    metadata_path = frozen_dir / "shared_continuous_metadata.json"
    if file_hash(common_path) != recorded["files"][common_path.name]:
        raise RuntimeError("frozen common NPZ hash mismatch")
    if file_hash(metadata_path) != recorded["files"][metadata_path.name]:
        raise RuntimeError("frozen metadata hash mismatch")
    common = _load_npz(common_path)
    actual_common = {name: array_record(value) for name, value in common.items()}
    if actual_common != recorded["common_arrays"]:
        raise RuntimeError("frozen common arrays changed")
    metadata = read_json(metadata_path)
    if metadata["class_mapping"] != CLASS_TO_ID:
        raise RuntimeError("frozen class mapping changed")
    if canonical_hash(metadata["counterfactual_metadata"]) != recorded[
        "counterfactual_metadata_sha256"
    ]:
        raise RuntimeError("frozen counterfactual metadata changed")

    encoded_path = frozen_dir / ENCODING_PATHS[encoding] / "encoded_dataset.npz"
    encoded = _load_npz(encoded_path)
    expected_encoded = recorded["encoded_arrays"][ENCODING_PATHS[encoding]]
    if {name: array_record(value) for name, value in encoded.items()} != expected_encoded:
        raise RuntimeError(f"frozen {encoding} arrays changed")

    datasets = {}
    for split in SPLITS:
        X = np.ascontiguousarray(encoded[f"X_{split}"], dtype=np.uint32)
        labels = np.ascontiguousarray(common[f"Y_{split}"], dtype=np.uint32)
        info = metadata["counterfactual_metadata"][split]
        if X.shape != (len(labels), 240) or not np.isin(X, (0, 1)).all():
            raise RuntimeError(f"{encoding} {split} Boolean contract failed")
        if len(info) != len(labels):
            raise RuntimeError(f"{split} metadata is not aligned")
        datasets[split] = {
            "X": X,
            "labels": labels,
            "class_ids": np.ascontiguousarray(
                common[f"class_ids_{split}"], dtype=np.uint32
            ),
            "info": info,
        }
    train = datasets["train"]
    if not np.all(train["labels"].sum(axis=1) == 1):
        raise RuntimeError("frozen train contains background or overlap")
    if [int(train["labels"][:, index].sum()) for index in range(3)] != [50, 50, 50]:
        raise RuntimeError("frozen train class counts changed")
    return datasets, {
        "frozen_dir": str(frozen_dir.resolve()),
        "common_file_sha256": file_hash(common_path),
        "metadata_file_sha256": file_hash(metadata_path),
        "encoded_file_sha256": file_hash(encoded_path),
        "common_arrays": actual_common,
        "encoded_arrays": {name: array_record(value) for name, value in encoded.items()},
        "counterfactual_metadata_sha256": recorded[
            "counterfactual_metadata_sha256"
        ],
        "group_ids_sha256": recorded["group_ids_sha256"],
        "active_sets_sha256": recorded["active_sets_sha256"],
    }


def validate_data_contract(frozen_dir: Path = FROZEN_ARCHIVE) -> dict:
    binary, binary_record = load_frozen_data("binary4", frozen_dir)
    thermometer, thermometer_record = load_frozen_data("thermometer4", frozen_dir)
    shared_equal = True
    for split in SPLITS:
        shared_equal &= np.array_equal(
            binary[split]["labels"], thermometer[split]["labels"]
        )
        shared_equal &= binary[split]["info"] == thermometer[split]["info"]
    train = binary["train"]
    train_all_k1_isolated = all(
        row["k"] == 1
        and row["variant"] == "isolated"
        and len(row["active_set"]) == 1
        for row in train["info"]
    )
    train_contains_background = any(row["k"] == 0 for row in train["info"])
    train_contains_overlap = any(row["k"] > 1 for row in train["info"])
    counts = {
        name: {
            "positive": int(train["labels"][:, index].sum()),
            "negative": int((train["labels"][:, index] == 0).sum()),
        }
        for index, name in enumerate(CLASS_NAMES)
    }
    group_contract = {}
    for split in ("validation", "test"):
        grouped = defaultdict(list)
        for row in binary[split]["info"]:
            grouped[row["counterfactual_group_id"]].append(row["variant"])
        group_contract[split] = {
            "groups": len(grouped),
            "four_variants_each": all(
                sorted(items) == ["background", "isolated", "pair", "triple"]
                for items in grouped.values()
            ),
        }
    passed = bool(
        shared_equal
        and train_all_k1_isolated
        and not train_contains_background
        and not train_contains_overlap
        and counts == {
            name: {"positive": 50, "negative": 100} for name in CLASS_NAMES
        }
        and all(item["groups"] == 60 and item["four_variants_each"] for item in group_contract.values())
    )
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "source": str(Path(frozen_dir).resolve()),
        "passed": passed,
        "shared_labels_and_metadata_equal": bool(shared_equal),
        "rows": {"train": 150, "validation": 240, "test": 240},
        "train_all_k1_isolated": train_all_k1_isolated,
        "train_contains_background": train_contains_background,
        "train_contains_overlap": train_contains_overlap,
        "detector_label_counts": counts,
        "counterfactual_groups": group_contract,
        "binary4": binary_record,
        "thermometer4": thermometer_record,
    }


def _condition_dir_name(encoding: str) -> str:
    return ENCODING_PATHS[encoding]


def verify_multiclass_references(
    live_dir: Path = LIVE_ENCODING_RESULTS,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    live_dir = Path(live_dir)
    frozen_dir = Path(frozen_dir)
    report = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "conditions": {},
        "binary4_equals_original_multiclass_baseline": {},
    }
    passed = True
    for encoding in ENCODING_PATHS:
        name = _condition_dir_name(encoding)
        left = live_dir / name
        right = frozen_dir / name
        left_records = file_records(left)
        right_records = file_records(right)
        condition = {
            "display_name": next(
                item["condition_display_name"]
                for item in CONDITIONS
                if item["encoding"] == encoding
                and item["architecture"] == "one_three_class_multiclass_tm"
            ),
            "live_path": str(left.resolve()),
            "frozen_path": str(right.resolve()),
            "all_condition_files_equal": left_records == right_records,
            "file_count": len(left_records),
            "seed_arrays": {},
        }
        passed &= condition["all_condition_files_equal"]
        for seed in MODEL_SEEDS:
            left_raw = _load_npz(left / f"seed_{seed}" / "raw_class_sums.npz")
            right_raw = _load_npz(right / f"seed_{seed}" / "raw_class_sums.npz")
            arrays = {
                key: {
                    "equal": np.array_equal(left_raw[key], right_raw[key]),
                    "record": array_record(left_raw[key]),
                }
                for key in left_raw
            }
            argmax_equal = all(
                np.array_equal(
                    left_raw[f"{split}_prediction"],
                    np.argmax(left_raw[f"{split}_class_sums"], axis=1).astype(np.uint32),
                )
                for split in ("validation", "test")
            )
            condition["seed_arrays"][str(seed)] = {
                "arrays": arrays,
                "native_argmax_equal": argmax_equal,
                "counterfactual_metrics_file_equal": file_hash(
                    left / f"seed_{seed}" / "counterfactual_deltas.csv"
                )
                == file_hash(right / f"seed_{seed}" / "counterfactual_deltas.csv"),
                "seed_result_equal": read_json(left / f"seed_{seed}" / "seed_result.json")
                == read_json(right / f"seed_{seed}" / "seed_result.json"),
            }
            passed &= argmax_equal and all(item["equal"] for item in arrays.values())
            passed &= condition["seed_arrays"][str(seed)][
                "counterfactual_metrics_file_equal"
            ]
            passed &= condition["seed_arrays"][str(seed)]["seed_result_equal"]
        condition["summary_json_equal"] = read_json(left / "multiseed_summary.json") == read_json(
            right / "multiseed_summary.json"
        )
        condition["summary_csv_equal"] = file_hash(left / "multiseed_summary.csv") == file_hash(
            right / "multiseed_summary.csv"
        )
        passed &= condition["summary_json_equal"] and condition["summary_csv_equal"]
        report["conditions"][encoding] = condition

    for seed in MODEL_SEEDS:
        current = _load_npz(
            live_dir / "binary4_reference" / f"seed_{seed}" / "raw_class_sums.npz"
        )
        original = _load_npz(
            LIVE_BINARY_BASELINE / f"seed_{seed}" / "raw_class_sums.npz"
        )
        equal = set(current) == set(original) and all(
            np.array_equal(current[name], original[name]) for name in current
        )
        report["binary4_equals_original_multiclass_baseline"][str(seed)] = equal
        passed &= equal
    old_gate = read_json(frozen_dir / "baseline_parity.json")
    report["prior_encoding_ablation_gate_passed"] = bool(old_gate["passed"])
    passed &= report["prior_encoding_ablation_gate_passed"]
    report["passed"] = bool(passed)
    return report


def protected_manifests() -> dict:
    roots = {
        "original_multiclass_baseline": LIVE_BINARY_BASELINE,
        "encoding_ablation_formal_results": LIVE_ENCODING_RESULTS,
        "verified_encoding_ablation_archive": FROZEN_ARCHIVE,
    }
    return {
        name: {
            "path": str(path.resolve()),
            "files": file_records(path),
        }
        for name, path in roots.items()
    }


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.uint32)
    present = scores[labels == 1]
    absent = scores[labels == 0]
    if not len(present) or not len(absent):
        return None
    difference = present[:, None] - absent[None, :]
    return float(np.mean(difference > 0) + 0.5 * np.mean(difference == 0))


def _auprc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.uint32)
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        return None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    boundaries = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(scores)]
    tp = np.cumsum(sorted_labels)[boundaries - 1].astype(np.float64)
    fp = boundaries.astype(np.float64) - tp
    recall = tp / positives
    precision = tp / (tp + fp)
    recall_before = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_before) * precision))


def score_discrimination(scores: np.ndarray, labels: np.ndarray) -> dict:
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=np.uint32)
    true_k = labels.sum(axis=1)
    result = {}
    for device_id, device in enumerate(CLASS_NAMES):
        target = labels[:, device_id]
        k0_or_present = (true_k == 0) | (target == 1)
        values = {
            "present_vs_absent_auroc": _auroc(scores[:, device_id], target),
            "present_vs_absent_auprc": _auprc(scores[:, device_id], target),
            "present_vs_k0_auroc": _auroc(
                scores[k0_or_present, device_id], target[k0_or_present]
            ),
            "present_vs_k0_auprc": _auprc(
                scores[k0_or_present, device_id], target[k0_or_present]
            ),
        }
        for k in (1, 2):
            selected = true_k == k
            values[f"k{k}_present_vs_absent_auroc"] = _auroc(
                scores[selected, device_id], target[selected]
            )
            values[f"k{k}_present_vs_absent_auprc"] = _auprc(
                scores[selected, device_id], target[selected]
            )
        result[device] = values
    return result


def calibrate_background_constrained(
    validation_scores: np.ndarray,
    validation_labels: np.ndarray,
    max_absent_fpr: float = 0.05,
) -> dict:
    scores = np.asarray(validation_scores, dtype=np.int32)
    labels = np.asarray(validation_labels, dtype=np.uint32)
    if scores.shape != labels.shape or scores.shape[1] != len(CLASS_NAMES):
        raise ValueError("validation scores and labels must have shape (N, 3)")
    thresholds = []
    details = {}
    for device_id, device in enumerate(CLASS_NAMES):
        values = scores[:, device_id]
        absent = labels[:, device_id] == 0
        present = labels[:, device_id] == 1
        candidates = range(int(values.min()), int(values.max()) + 2)
        valid = []
        for threshold in candidates:
            fpr = float(np.mean(values[absent] >= threshold))
            recall = float(np.mean(values[present] >= threshold))
            if fpr <= max_absent_fpr:
                valid.append((recall, -threshold, threshold, fpr))
        if not valid:
            raise RuntimeError(f"no background-constrained threshold for {device}")
        recall, _, threshold, fpr = max(valid)
        thresholds.append(int(threshold))
        details[device] = {
            "threshold": int(threshold),
            "validation_absent_fpr": fpr,
            "validation_recall": recall,
        }
    return {
        "selected_on": "validation only",
        "constraint": "per-device absent FPR <= 0.05",
        "objective": "maximize recall; lowest threshold breaks recall ties",
        "max_absent_fpr": max_absent_fpr,
        "thresholds": thresholds,
        "comparison": ">=",
        "per_device": details,
    }


def apply_background_constrained(scores: np.ndarray, calibration: dict) -> np.ndarray:
    thresholds = np.asarray(calibration["thresholds"], dtype=np.int32)
    if thresholds.shape != (len(CLASS_NAMES),):
        raise ValueError("background thresholds must have shape (3,)")
    return (np.asarray(scores) >= thresholds).astype(np.uint32)


def k0_predicted_k_distribution(labels: np.ndarray, prediction: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.uint32)
    prediction = np.asarray(prediction, dtype=np.uint32)
    selected = labels.sum(axis=1) == 0
    predicted_k = prediction[selected].sum(axis=1)
    return {
        str(k): {
            "n": int(np.sum(predicted_k == k)),
            "rate": float(np.mean(predicted_k == k)),
        }
        for k in range(4)
    }


def _distribution(values: Iterable[float]) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "q1": None,
            "q3": None,
            "min": None,
            "max": None,
        }
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "q1": float(np.quantile(array, 0.25)),
        "q3": float(np.quantile(array, 0.75)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def cross_talk_rows(
    datasets: dict,
    scores_by_split: dict[str, np.ndarray],
    normalization_bound: float,
) -> list[dict]:
    rows = []
    for split in ("validation", "test"):
        grouped = defaultdict(dict)
        for index, info in enumerate(datasets[split]["info"]):
            grouped[info["counterfactual_group_id"]][info["variant"]] = (
                info,
                scores_by_split[split][index],
            )
        for group_id, variants in grouped.items():
            if set(variants) != {"background", "isolated", "pair", "triple"}:
                raise RuntimeError("cross-talk group is incomplete")
            background = variants["background"][1]
            for variant in ("isolated", "pair", "triple"):
                info, score = variants[variant]
                evidence = np.asarray(score - background, dtype=np.int32)
                active_ids = {CLASS_TO_ID[name] for name in info["active_set"]}
                inactive_values = [
                    int(evidence[index])
                    for index in range(len(CLASS_NAMES))
                    if index not in active_ids
                ]
                max_inactive = max(inactive_values) if inactive_values else None
                for device_id, device in enumerate(CLASS_NAMES):
                    active = device_id in active_ids
                    selectivity = (
                        int(evidence[device_id]) - max_inactive
                        if active and max_inactive is not None
                        else None
                    )
                    rows.append(
                        {
                            "split": split,
                            "counterfactual_group_id": group_id,
                            "variant": variant,
                            "focus_appliance": info["focus_appliance"],
                            "overlap_appliance": info["overlap_appliance"],
                            "device": device,
                            "is_active": int(active),
                            "evidence": int(evidence[device_id]),
                            "normalized_evidence": float(
                                evidence[device_id] / normalization_bound
                            ),
                            "evidence_positive": int(evidence[device_id] > 0),
                            "max_inactive_evidence": max_inactive,
                            "active_minus_max_inactive": selectivity,
                        }
                    )
    return rows


def summarize_cross_talk(rows: list[dict], split: str) -> dict:
    selected = [row for row in rows if row["split"] == split]
    result = {}
    for variant in ("isolated", "pair", "triple"):
        items = [row for row in selected if row["variant"] == variant]
        active = [row for row in items if row["is_active"]]
        inactive = [row for row in items if not row["is_active"]]
        selectivity = [
            row["active_minus_max_inactive"]
            for row in active
            if row["active_minus_max_inactive"] is not None
        ]
        result[variant] = {
            "active_evidence": _distribution(row["evidence"] for row in active),
            "inactive_evidence": _distribution(row["evidence"] for row in inactive),
            "active_positive_rate": float(
                np.mean([row["evidence_positive"] for row in active])
            ),
            "inactive_positive_rate": float(
                np.mean([row["evidence_positive"] for row in inactive])
            )
            if inactive
            else None,
            "active_minus_max_inactive": _distribution(selectivity),
            "selectivity_positive_rate": float(np.mean(np.asarray(selectivity) > 0))
            if selectivity
            else None,
        }
    return result


def conditional_retention(delta_rows: list[dict], split: str) -> dict:
    selected = [row for row in delta_rows if row["split"] == split]

    def summarize(items: list[dict]) -> dict:
        valid = [row for row in items if row["E_iso"] > 0]
        return {
            "n_groups": len(items),
            "n_E_iso_positive": len(valid),
            "P_E_pair_positive_given_E_iso_positive": float(
                np.mean([row["E_pair"] > 0 for row in valid])
            )
            if valid
            else None,
            "P_E_triple_positive_given_E_iso_positive": float(
                np.mean([row["E_triple"] > 0 for row in valid])
            )
            if valid
            else None,
            "pair_retention_E_iso_positive_only": _distribution(
                row["E_pair"] / row["E_iso"] for row in valid
            ),
            "triple_retention_E_iso_positive_only": _distribution(
                row["E_triple"] / row["E_iso"] for row in valid
            ),
        }

    return {
        "validity_rule": "retention ratios use groups with E_iso > 0 only",
        "overall": summarize(selected),
        "by_device": {
            device: summarize(
                [row for row in selected if row["focus_appliance"] == device]
            )
            for device in CLASS_NAMES
        },
        "by_route": {
            route: summarize(
                [
                    row
                    for row in selected
                    if f"{row['focus_appliance']}->{row['overlap_appliance']}" == route
                ]
            )
            for route in sorted(
                {
                    f"{row['focus_appliance']}->{row['overlap_appliance']}"
                    for row in selected
                }
            )
        },
    }


def add_counterfactual_field(
    summary: dict, rows: list[dict], split: str, field: str
) -> None:
    selected = [row for row in rows if row["split"] == split]

    def value(items: list[dict]) -> dict:
        numbers = np.asarray([row[field] for row in items], dtype=np.float64)
        numbers = numbers[np.isfinite(numbers)]
        return {
            "mean": float(numbers.mean()) if len(numbers) else None,
            "median": float(np.median(numbers)) if len(numbers) else None,
            "n_valid": int(len(numbers)),
            "n_nan": int(len(items) - len(numbers)),
        }

    summary["overall"][field] = value(selected)
    for device in CLASS_NAMES:
        summary["by_focus"][device][field] = value(
            [row for row in selected if row["focus_appliance"] == device]
        )
    for route in summary["by_route"]:
        summary["by_route"][route][field] = value(
            [
                row
                for row in selected
                if f"{row['focus_appliance']}->{row['overlap_appliance']}" == route
            ]
        )


def _prediction_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict:
    result = {}
    for method, prediction in predictions.items():
        metrics = multilabel_metrics(labels, prediction, scores)
        metrics["k0_predicted_k_distribution"] = k0_predicted_k_distribution(
            labels, prediction
        )
        result[method] = metrics
    return result


def analyze_score_view(
    score_view: str,
    datasets: dict,
    validation_scores: np.ndarray,
    test_scores: np.ndarray,
    normalization_bound: float,
    *,
    validation_native: np.ndarray | None = None,
    test_native: np.ndarray | None = None,
) -> tuple[dict, dict[str, np.ndarray], list[dict], list[dict]]:
    validation_scores = np.asarray(validation_scores, dtype=np.int32)
    test_scores = np.asarray(test_scores, dtype=np.int32)
    validation_labels = datasets["validation"]["labels"]
    test_labels = datasets["test"]["labels"]
    legacy = calibrate_thresholds(validation_scores, validation_labels)
    constrained = calibrate_background_constrained(
        validation_scores, validation_labels
    )
    validation_predictions = apply_methods(
        validation_scores, validation_labels, legacy
    )
    test_predictions = apply_methods(test_scores, test_labels, legacy)
    validation_predictions["background_constrained"] = apply_background_constrained(
        validation_scores, constrained
    )
    test_predictions["background_constrained"] = apply_background_constrained(
        test_scores, constrained
    )
    if validation_native is not None or test_native is not None:
        if validation_native is None or test_native is None:
            raise ValueError("native predictions must be provided for both splits")
        validation_predictions["native_independent_binary"] = np.asarray(
            validation_native, dtype=np.uint32
        )
        test_predictions["native_independent_binary"] = np.asarray(
            test_native, dtype=np.uint32
        )
        validation_predictions["margin_gt_zero"] = (
            validation_scores > 0
        ).astype(np.uint32)
        test_predictions["margin_gt_zero"] = (test_scores > 0).astype(np.uint32)
        if not np.array_equal(
            validation_predictions["native_independent_binary"],
            validation_predictions["margin_gt_zero"],
        ) or not np.array_equal(
            test_predictions["native_independent_binary"],
            test_predictions["margin_gt_zero"],
        ):
            raise RuntimeError("native binary prediction and margin > 0 disagree")

    scores_by_split = {
        "validation": validation_scores,
        "test": test_scores,
    }
    delta_rows = counterfactual_delta_rows(datasets, scores_by_split)
    for row in delta_rows:
        row["score_view"] = score_view
        row["E_iso_positive"] = int(row["E_iso"] > 0)
        row["focus_triple_minus_pair"] = row["E_triple"] - row["E_pair"]
        for field in (
            "E_iso",
            "E_pair",
            "E_triple",
            "focus_pair_minus_iso",
            "focus_triple_minus_iso",
            "focus_triple_minus_pair",
            "partner_pair_minus_iso",
            "third_triple_minus_pair",
        ):
            row[f"{field}_normalized"] = float(row[field] / normalization_bound)
    cross_rows = cross_talk_rows(datasets, scores_by_split, normalization_bound)
    for row in cross_rows:
        row["score_view"] = score_view
    validation_counter = summarize_counterfactual(delta_rows, "validation")
    test_counter = summarize_counterfactual(delta_rows, "test")
    add_counterfactual_field(
        validation_counter, delta_rows, "validation", "focus_triple_minus_pair"
    )
    add_counterfactual_field(
        test_counter, delta_rows, "test", "focus_triple_minus_pair"
    )
    analysis = {
        "score_view": score_view,
        "score_semantics": (
            "primary raw positive class sum"
            if score_view == "S_present"
            else "secondary binary margin S_present - S_absent"
        ),
        "normalization_bound": normalization_bound,
        "calibration": {
            "legacy": legacy,
            "background_constrained": constrained,
        },
        "validation": {
            "score_discrimination": score_discrimination(
                validation_scores, validation_labels
            ),
            "counterfactual": validation_counter,
            "conditional_retention": conditional_retention(
                delta_rows, "validation"
            ),
            "cross_talk": summarize_cross_talk(cross_rows, "validation"),
            "methods": _prediction_metrics(
                validation_labels, validation_scores, validation_predictions
            ),
        },
        "test": {
            "score_discrimination": score_discrimination(test_scores, test_labels),
            "counterfactual": test_counter,
            "conditional_retention": conditional_retention(delta_rows, "test"),
            "cross_talk": summarize_cross_talk(cross_rows, "test"),
            "methods": _prediction_metrics(
                test_labels, test_scores, test_predictions
            ),
        },
    }
    prediction_arrays = {
        f"validation_{name}": value
        for name, value in validation_predictions.items()
    }
    prediction_arrays.update(
        {f"test_{name}": value for name, value in test_predictions.items()}
    )
    return analysis, prediction_arrays, delta_rows, cross_rows


def _raw_detector_rows(
    split: str,
    info_rows: list[dict],
    raw: np.ndarray,
    native: np.ndarray,
) -> list[dict]:
    rows = []
    for info, scores, prediction in zip(info_rows, raw, native):
        rows.append(
            {
                "split": split,
                "counterfactual_group_id": info["counterfactual_group_id"],
                "variant": info["variant"],
                "focus_appliance": info["focus_appliance"],
                "overlap_appliance": info["overlap_appliance"],
                "true_active_set": "+".join(info["active_set"]) or "none",
                "true_k": info["k"],
                "S_absent": int(scores[0]),
                "S_present": int(scores[1]),
                "margin": int(scores[1] - scores[0]),
                "native_prediction": int(prediction),
            }
        )
    return rows


def run_detector_worker(
    output_dir: Path,
    condition_id: str,
    root_seed: int,
    device: str,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    condition = CONDITION_BY_ID[condition_id]
    if condition["architecture"] != "three_independent_one_vs_rest_binary_tms":
        raise ValueError("detector worker requires an OVR condition")
    if device not in CLASS_TO_ID:
        raise ValueError(f"unknown device: {device}")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"detector output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets, data_record = load_frozen_data(condition["encoding"], frozen_dir)
    device_id = CLASS_TO_ID[device]
    y_train = np.ascontiguousarray(
        datasets["train"]["labels"][:, device_id], dtype=np.uint32
    )
    counts = {str(value): int(np.sum(y_train == value)) for value in (0, 1)}
    if counts != {"0": 100, "1": 50}:
        raise RuntimeError("OVR detector labels must be 100 absent and 50 present")
    seed = child_seed(root_seed, device_id)
    tm_config = frozen_tm_config(
        condition["number_of_clauses"], datasets["train"]["X"].shape[1]
    )
    adapter = TMUBinaryDetectorAdapter(tm_config, seed)
    started = time.perf_counter()
    history = adapter.fit_epochs(datasets["train"]["X"], y_train)
    validation = adapter.predict_scores(datasets["validation"]["X"])
    test = adapter.predict_scores(datasets["test"]["X"])
    model = adapter.save_model(
        output_dir / "model.pkl",
        {
            "validation": datasets["validation"]["X"],
            "test": datasets["test"]["X"],
        },
    )
    runtime = time.perf_counter() - started
    raw_arrays = {
        "validation_native_prediction": validation["native_prediction"],
        "validation_class_sums": validation["raw_class_sums"],
        "validation_S_absent": validation["S_absent"],
        "validation_S_present": validation["S_present"],
        "validation_margin": validation["margin"],
        "test_native_prediction": test["native_prediction"],
        "test_class_sums": test["raw_class_sums"],
        "test_S_absent": test["S_absent"],
        "test_S_present": test["S_present"],
        "test_margin": test["margin"],
    }
    raw_path = output_dir / "raw_scores.npz"
    np.savez_compressed(raw_path, **raw_arrays)
    write_csv(output_dir / "training_history.csv", history)
    write_csv(
        output_dir / "validation_raw_scores.csv",
        _raw_detector_rows(
            "validation",
            datasets["validation"]["info"],
            validation["raw_class_sums"],
            validation["native_prediction"],
        ),
    )
    write_csv(
        output_dir / "test_raw_scores.csv",
        _raw_detector_rows(
            "test",
            datasets["test"]["info"],
            test["raw_class_sums"],
            test["native_prediction"],
        ),
    )
    validation_labels = datasets["validation"]["labels"]
    validation_k1 = validation_labels.sum(axis=1) == 1
    target = validation_labels[validation_k1, device_id]
    isolated_margin_auroc = _auroc(validation["margin"][validation_k1], target)
    isolated_present_auroc = _auroc(
        validation["S_present"][validation_k1], target
    )
    result = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition_id,
        "condition_display_name": condition["condition_display_name"],
        "root_seed": int(root_seed),
        "device": device,
        "device_id": device_id,
        "child_seed": seed,
        "class_mapping": {"absent_or_rest": 0, "target_present": 1},
        "training_label_counts": counts,
        "training_rows_per_epoch": len(y_train),
        "epochs": tm_config["epochs"],
        "runtime_seconds": runtime,
        "final_train_accuracy": history[-1]["train_accuracy"],
        "validation_k1_target_vs_other_margin_auroc": isolated_margin_auroc,
        "validation_k1_target_vs_other_S_present_auroc": isolated_present_auroc,
        "implementation_gate_margin_auroc_at_least_0_95": bool(
            isolated_margin_auroc is not None and isolated_margin_auroc >= 0.95
        ),
        "raw_score_semantics": {
            "class_0": "S_absent",
            "class_1": "S_present",
            "primary_mechanism_score": "S_present",
            "secondary_decision_score": "margin=S_present-S_absent",
            "raw_class_sum_range": [
                -condition["number_of_clauses"] // 2,
                condition["number_of_clauses"] // 2,
            ],
            "margin_range": [
                -condition["number_of_clauses"],
                condition["number_of_clauses"],
            ],
            "tie_prediction": "class 0 absent",
            "clip_class_sum": False,
        },
        "model_artifact": model,
        "data_record": data_record,
        "raw_scores_file_sha256": file_hash(raw_path),
        "array_hashes": {
            name: array_record(value) for name, value in raw_arrays.items()
        },
    }
    config = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition_id,
        "condition_display_name": condition["condition_display_name"],
        "encoding": condition["encoding"],
        "architecture": condition["architecture"],
        "target_device": device,
        "root_seed": int(root_seed),
        "child_seed": seed,
        "tm": tm_config,
        "training_scope": "same 150 isolated windows; no background or overlap",
        "class_mapping": {"absent_or_rest": 0, "target_present": 1},
        "fit_uses_validation_or_test": False,
    }
    write_json(output_dir / "detector_config.json", config)
    write_json(output_dir / "detector_result.json", result)
    return result


def detector_worker_command(
    output_dir: Path,
    condition_id: str,
    root_seed: int,
    device: str,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> list[str]:
    return [
        sys.executable,
        "-B",
        "-m",
        "class_sum_rtm_nilm.objective_ablation",
        "--detector-worker",
        "--output-dir",
        str(output_dir),
        "--condition-id",
        condition_id,
        "--root-seed",
        str(root_seed),
        "--device",
        device,
        "--frozen-dir",
        str(frozen_dir),
    ]


def launch_detector(
    output_dir: Path,
    condition_id: str,
    root_seed: int,
    device: str,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    command = detector_worker_command(
        output_dir, condition_id, root_seed, device, frozen_dir
    )
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"detector worker failed: {condition_id}/{root_seed}/{device}\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    result_path = Path(output_dir) / "detector_result.json"
    if not result_path.is_file():
        raise RuntimeError("detector worker did not write detector_result.json")
    process = {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "independent_python_process": True,
    }
    write_json(Path(output_dir) / "worker_process.json", process)
    return read_json(result_path)


def assemble_detector_scores(
    detector_dirs: dict[str, Path], split: str
) -> dict[str, np.ndarray]:
    loaded = {device: _load_npz(path / "raw_scores.npz") for device, path in detector_dirs.items()}
    n_rows = len(next(iter(loaded.values()))[f"{split}_native_prediction"])
    absent = np.empty((n_rows, len(CLASS_NAMES)), dtype=np.int32)
    present = np.empty_like(absent)
    margin = np.empty_like(absent)
    native = np.empty((n_rows, len(CLASS_NAMES)), dtype=np.uint32)
    raw = np.empty((n_rows, len(CLASS_NAMES), 2), dtype=np.int32)
    for device_id, device in enumerate(CLASS_NAMES):
        values = loaded[device]
        detector_raw = np.asarray(values[f"{split}_class_sums"], dtype=np.int32)
        if detector_raw.shape != (n_rows, 2):
            raise RuntimeError("binary detector raw shape changed")
        raw[:, device_id, :] = detector_raw
        absent[:, device_id] = values[f"{split}_S_absent"]
        present[:, device_id] = values[f"{split}_S_present"]
        margin[:, device_id] = values[f"{split}_margin"]
        native[:, device_id] = values[f"{split}_native_prediction"]
        if not np.array_equal(present[:, device_id], detector_raw[:, 1]):
            raise RuntimeError("assembled present score is not raw class 1")
        if not np.array_equal(absent[:, device_id], detector_raw[:, 0]):
            raise RuntimeError("assembled absent score is not raw class 0")
        if not np.array_equal(
            margin[:, device_id], present[:, device_id] - absent[:, device_id]
        ):
            raise RuntimeError("assembled margin changed")
        if not np.array_equal(
            native[:, device_id], np.argmax(detector_raw, axis=1).astype(np.uint32)
        ):
            raise RuntimeError("assembled native prediction changed")
    return {
        "raw_binary_class_sums": raw,
        "S_absent": absent,
        "S_present": present,
        "margin": margin,
        "native_prediction": native,
    }


def _assembled_rows(
    split: str,
    info_rows: list[dict],
    scores: dict[str, np.ndarray],
) -> list[dict]:
    rows = []
    for index, info in enumerate(info_rows):
        row = {
            "split": split,
            "row_index": index,
            "counterfactual_group_id": info["counterfactual_group_id"],
            "variant": info["variant"],
            "focus_appliance": info["focus_appliance"],
            "overlap_appliance": info["overlap_appliance"],
            "true_active_set": "+".join(info["active_set"]) or "none",
            "true_k": info["k"],
        }
        for device_id, device in enumerate(CLASS_NAMES):
            row[f"{device}_S_absent"] = int(scores["S_absent"][index, device_id])
            row[f"{device}_S_present"] = int(scores["S_present"][index, device_id])
            row[f"{device}_margin"] = int(scores["margin"][index, device_id])
            row[f"{device}_native_prediction"] = int(
                scores["native_prediction"][index, device_id]
            )
        rows.append(row)
    return rows


def _multiclass_rows(
    split: str,
    info_rows: list[dict],
    scores: np.ndarray,
    prediction: np.ndarray,
) -> list[dict]:
    rows = []
    for index, info in enumerate(info_rows):
        row = {
            "split": split,
            "row_index": index,
            "counterfactual_group_id": info["counterfactual_group_id"],
            "variant": info["variant"],
            "focus_appliance": info["focus_appliance"],
            "overlap_appliance": info["overlap_appliance"],
            "true_active_set": "+".join(info["active_set"]) or "none",
            "true_k": info["k"],
            "native_argmax_class": int(prediction[index]),
        }
        for device_id, device in enumerate(CLASS_NAMES):
            row[f"{device}_S_present"] = int(scores[index, device_id])
        rows.append(row)
    return rows


def _write_seed_analysis(
    seed_dir: Path,
    condition: dict,
    root_seed: int,
    datasets: dict,
    presence: dict[str, np.ndarray],
    *,
    absent: dict[str, np.ndarray] | None = None,
    margin: dict[str, np.ndarray] | None = None,
    native: dict[str, np.ndarray] | None = None,
    runtime_seconds: float,
    model_bytes: int,
    detector_results: dict[str, dict] | None = None,
    reference: dict | None = None,
) -> dict:
    seed_dir.mkdir(parents=True, exist_ok=True)
    primary, primary_predictions, primary_delta, primary_cross = analyze_score_view(
        "S_present",
        datasets,
        presence["validation"],
        presence["test"],
        condition["number_of_clauses"] / 2,
    )
    score_views = {"S_present": primary}
    predictions = {
        f"S_present_{name}": value for name, value in primary_predictions.items()
    }
    delta_rows = list(primary_delta)
    cross_rows = list(primary_cross)
    if margin is not None or native is not None:
        if margin is None or native is None:
            raise ValueError("OVR analysis needs both margin and native predictions")
        secondary, secondary_predictions, secondary_delta, secondary_cross = (
            analyze_score_view(
                "margin",
                datasets,
                margin["validation"],
                margin["test"],
                condition["number_of_clauses"],
                validation_native=native["validation"],
                test_native=native["test"],
            )
        )
        score_views["margin"] = secondary
        predictions.update(
            {f"margin_{name}": value for name, value in secondary_predictions.items()}
        )
        delta_rows.extend(secondary_delta)
        cross_rows.extend(secondary_cross)

    write_json(seed_dir / "thresholds.json", {
        name: analysis["calibration"] for name, analysis in score_views.items()
    })
    write_json(
        seed_dir / "validation_metrics.json",
        {name: analysis["validation"] for name, analysis in score_views.items()},
    )
    write_json(
        seed_dir / "test_metrics.json",
        {name: analysis["test"] for name, analysis in score_views.items()},
    )
    write_csv(seed_dir / "counterfactual_raw_rows.csv", delta_rows)
    write_csv(seed_dir / "inactive_device_cross_talk.csv", cross_rows)
    np.savez_compressed(seed_dir / "predictions.npz", **predictions)
    primary_test = primary["test"]
    implementation_gates = {
        device: detector_results[device][
            "implementation_gate_margin_auroc_at_least_0_95"
        ]
        for device in CLASS_NAMES
    } if detector_results else None
    detector_training = {
        device: {
            "child_seed": detector_results[device]["child_seed"],
            "training_label_counts": detector_results[device][
                "training_label_counts"
            ],
            "final_train_accuracy": detector_results[device][
                "final_train_accuracy"
            ],
            "validation_k1_target_vs_other_margin_auroc": detector_results[
                device
            ]["validation_k1_target_vs_other_margin_auroc"],
            "validation_k1_target_vs_other_S_present_auroc": detector_results[
                device
            ]["validation_k1_target_vs_other_S_present_auroc"],
            "runtime_seconds": detector_results[device]["runtime_seconds"],
            "model_bytes": detector_results[device]["model_artifact"]["bytes"],
            "model_sha256": detector_results[device]["model_artifact"]["sha256"],
            "reload_raw_class_sums_equal": detector_results[device][
                "model_artifact"
            ]["reload_raw_class_sums_equal"],
        }
        for device in CLASS_NAMES
    } if detector_results else None
    result = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition["condition_id"],
        "condition_display_name": condition["condition_display_name"],
        "root_seed": int(root_seed),
        "source": condition["source"],
        "runtime_seconds": runtime_seconds,
        "model_bytes": model_bytes,
        "implementation_gates": implementation_gates,
        "detector_training": detector_training,
        "primary_score": "S_present",
        "secondary_score": "margin" if margin is not None else None,
        "primary_mechanism": {
            "pair_strict": primary_test["counterfactual"]["overall"][
                "pair_strict_all_positive"
            ]["mean"],
            "triple_strict": primary_test["counterfactual"]["overall"][
                "triple_strict_all_positive"
            ]["mean"],
            "inactive_isolated_positive_rate": primary_test["cross_talk"][
                "isolated"
            ]["inactive_positive_rate"],
            "inactive_pair_positive_rate": primary_test["cross_talk"]["pair"][
                "inactive_positive_rate"
            ],
        },
        "reference": reference,
        "score_views": score_views,
    }
    write_json(seed_dir / "seed_result.json", result)
    write_json(
        seed_dir / "condition_config.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            **condition,
            "root_seed": int(root_seed),
            "model_root_seeds": list(MODEL_SEEDS),
            "child_seeds": {
                device: child_seed(root_seed, device_id)
                for device_id, device in enumerate(CLASS_NAMES)
            }
            if detector_results
            else None,
            "training_scope": (
                "same 150 isolated windows for every detector; 50 target and 100 rest"
                if detector_results
                else "strictly reused isolated-only multiclass reference"
            ),
            "background_training": False,
            "overlap_training": False,
            "test_used_for_selection": False,
        },
    )
    return result


def run_ovr_ensemble_seed(
    seed_dir: Path,
    condition: dict,
    root_seed: int,
    detector_dirs: dict[str, Path],
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    seed_dir = Path(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    datasets, _ = load_frozen_data(condition["encoding"], frozen_dir)
    detector_results = {
        device: read_json(path / "detector_result.json")
        for device, path in detector_dirs.items()
    }
    assembled = {
        split: assemble_detector_scores(detector_dirs, split)
        for split in ("validation", "test")
    }
    np.savez_compressed(
        seed_dir / "assembled_scores.npz",
        **{
            f"{split}_{name}": value
            for split, values in assembled.items()
            for name, value in values.items()
        },
    )
    rows = []
    for split in ("validation", "test"):
        rows.extend(_assembled_rows(split, datasets[split]["info"], assembled[split]))
    write_csv(seed_dir / "assembled_score_rows.csv", rows)
    result = _write_seed_analysis(
        seed_dir,
        condition,
        root_seed,
        datasets,
        {
            split: assembled[split]["S_present"]
            for split in ("validation", "test")
        },
        absent={
            split: assembled[split]["S_absent"]
            for split in ("validation", "test")
        },
        margin={
            split: assembled[split]["margin"]
            for split in ("validation", "test")
        },
        native={
            split: assembled[split]["native_prediction"]
            for split in ("validation", "test")
        },
        runtime_seconds=sum(
            value["runtime_seconds"] for value in detector_results.values()
        ),
        model_bytes=sum(
            value["model_artifact"]["bytes"] for value in detector_results.values()
        ),
        detector_results=detector_results,
    )
    return result


def run_multiclass_reference_seed(
    seed_dir: Path,
    condition: dict,
    root_seed: int,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    seed_dir = Path(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    datasets, _ = load_frozen_data(condition["encoding"], frozen_dir)
    reference_dir = (
        Path(frozen_dir)
        / ENCODING_PATHS[condition["encoding"]]
        / f"seed_{root_seed}"
    )
    raw = _load_npz(reference_dir / "raw_class_sums.npz")
    presence = {
        split: np.asarray(raw[f"{split}_class_sums"], dtype=np.int32)
        for split in ("validation", "test")
    }
    predictions = {
        split: np.asarray(raw[f"{split}_prediction"], dtype=np.uint32)
        for split in ("validation", "test")
    }
    if not all(
        np.array_equal(
            predictions[split], np.argmax(presence[split], axis=1).astype(np.uint32)
        )
        for split in ("validation", "test")
    ):
        raise RuntimeError("frozen multiclass prediction is not raw argmax")
    np.savez_compressed(
        seed_dir / "assembled_scores.npz",
        validation_S_present=presence["validation"],
        test_S_present=presence["test"],
        validation_native_argmax=predictions["validation"],
        test_native_argmax=predictions["test"],
    )
    rows = []
    for split in ("validation", "test"):
        rows.extend(
            _multiclass_rows(
                split,
                datasets[split]["info"],
                presence[split],
                predictions[split],
            )
        )
    write_csv(seed_dir / "assembled_score_rows.csv", rows)
    source_result = read_json(reference_dir / "seed_result.json")
    copied_model = seed_dir / "model.pkl"
    copied_raw = seed_dir / "frozen_raw_class_sums.npz"
    shutil.copy2(reference_dir / "model.pkl", copied_model)
    shutil.copy2(reference_dir / "raw_class_sums.npz", copied_raw)
    if file_hash(copied_model) != file_hash(reference_dir / "model.pkl") or file_hash(
        copied_raw
    ) != file_hash(reference_dir / "raw_class_sums.npz"):
        raise RuntimeError("frozen multiclass artifacts changed during copy")
    result = _write_seed_analysis(
        seed_dir,
        condition,
        root_seed,
        datasets,
        presence,
        runtime_seconds=source_result["runtime_seconds"],
        model_bytes=copied_model.stat().st_size,
        reference={
            "path": str(reference_dir.resolve()),
            "raw_scores_file_sha256": file_hash(
                reference_dir / "raw_class_sums.npz"
            ),
            "model_file_sha256": file_hash(reference_dir / "model.pkl"),
            "copied_model_file_sha256": file_hash(copied_model),
            "copied_raw_file_sha256": file_hash(copied_raw),
            "reused_without_retraining": True,
        },
    )
    saved_thresholds = read_json(reference_dir / "thresholds.json")
    threshold_equal = (
        result["score_views"]["S_present"]["calibration"]["legacy"]
        == saved_thresholds
    )
    metric_equal = {}
    for split in ("validation", "test"):
        expected = read_json(reference_dir / f"{split}_metrics.json")
        actual = result["score_views"]["S_present"][split]
        metric_equal[split] = bool(
            nested_subset_equal(expected["counterfactual"], actual["counterfactual"])
            and nested_subset_equal(expected["methods"], actual["methods"])
        )
    result["reference_scientific_parity"] = {
        "raw_arrays_loaded_directly_from_frozen_reference": True,
        "validation_only_thresholds_equal": threshold_equal,
        "validation_metrics_equal": metric_equal["validation"],
        "test_metrics_equal": metric_equal["test"],
        "passed": bool(threshold_equal and all(metric_equal.values())),
    }
    write_json(seed_dir / "seed_result.json", result)
    if not result["reference_scientific_parity"]["passed"]:
        raise RuntimeError("multiclass validation calibration parity failed")
    return result


def experiment_design(frozen_dir: Path = FROZEN_ARCHIVE) -> dict:
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "research_question": (
            "Does replacing one competitive three-class cTM with three independent "
            "one-vs-rest binary cTMs restore fridge and triple raw class-sum response?"
        ),
        "conditions": list(CONDITIONS),
        "model_root_seeds": list(MODEL_SEEDS),
        "child_seed_rule": "SeedSequence([root_seed, device_id]).generate_state(1, uint32)",
        "child_seed_mapping": {
            str(root_seed): {
                device: child_seed(root_seed, device_id)
                for device_id, device in enumerate(CLASS_NAMES)
            }
            for root_seed in MODEL_SEEDS
        },
        "frozen_data_source": str(Path(frozen_dir).resolve()),
        "frozen_model": {
            "class": "tmu.models.classification.vanilla_classifier.TMClassifier",
            "T": 20,
            "s": 6.0,
            "epochs": 10,
            "platform": "CPU",
            "feature_negation": True,
            "weighted_clauses": False,
            "clip_class_sum": False,
            "return_class_sums": True,
        },
        "training": {
            "train_rows": 150,
            "per_detector_labels": "50 target present, 100 other-appliance rest",
            "background_rows": 0,
            "overlap_rows": 0,
            "resampling": False,
            "class_weighting": False,
        },
        "score_semantics": {
            "primary": "binary class 1 S_present assembled in fridge/microwave/dishwasher order",
            "secondary": "margin=S_present-S_absent and native independent binary prediction",
            "OVR100_S_present_range": [-50, 50],
            "OVR100_margin_range": [-100, 100],
            "OVR50_S_present_range": [-25, 25],
            "OVR50_margin_range": [-50, 50],
            "OVR50_normalization": "raw / (number_of_clauses/2); raw integer retained",
        },
        "implementation_gate": (
            "every OVR100 detector validation k=1 target-vs-other margin AUROC >= 0.95"
        ),
        "interpretation": {
            "stable_across_roots": "strictly positive paired delta in at least 4 of 5 root seeds",
            "isolated_evidence_intact": (
                "for every device, E_iso > 0 in at least 80% of groups in at least 4 of 5 roots"
            ),
            "stable_fridge_route": (
                "candidate pair strict is nonzero in at least 4 of 5 roots"
            ),
            "inactive_cross_talk_not_large": (
                "OVR minus multiclass inactive positive-rate delta is <= 0.10 for isolated and pair"
            ),
            "OVR50_same_direction": (
                "mean paired deltas for pair strict, triple strict, and normalized fridge E_pair/E_triple are all positive"
            ),
            "strong_support": [
                "both encodings meet the OVR100 criteria below; thermometer-only improvement remains partial support",
                "OVR100 pair and triple strict improve in at least 4/5 roots",
                "OVR100 triple strict is nonzero in at least 4/5 roots",
                "fridge E_pair and E_triple improve in at least 4/5 roots",
                "at least two fridge routes gain stable joint response",
                "isolated evidence remains intact",
                "inactive positive-rate increase is no larger than 0.10",
                "OVR50 moves in the same direction on all four registered endpoints",
            ],
            "partial_support": (
                "pair-only, route-limited, fridge-limited, capacity-only, margin-only, "
                "or encoding-by-topology improvement"
            ),
            "no_support": "OVR learns isolated discrimination but S_present mechanism does not improve",
        },
        "not_run": [
            "background training",
            "overlap training",
            "thermometer15",
            "REDD",
            "rTM",
            "streaming",
            "Round 3B",
        ],
    }


def tmu_binary_api_audit() -> dict:
    return {
        "tmu_version": tmu.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "binary_labels": "uint32 vector containing exactly class 0 and class 1",
        "number_of_classes_initialization": "first fit uses max(y)+1; adapter asserts exactly 2",
        "class_sum_columns": ["class 0 absent/rest", "class 1 target present"],
        "prediction_api": (
            "predict(X, clip_class_sum=False, return_class_sums=True) -> "
            "native_prediction, signed (N,2) raw sums"
        ),
        "tie": "NumPy argmax returns first maximum, therefore class 0 absent",
        "clauses_semantics": "number_of_clauses is per class bank",
        "unweighted_polarity": "first half +1, second half -1",
        "fit_call": "one complete shuffled epoch",
        "global_rng": (
            "CPU ClauseBank seeds process-global pcg32/xorshift; each detector uses "
            "a fresh Python process and models are never epoch-interleaved"
        ),
        "pickle_cache": (
            "train/test encoder cache hash and encoded_data are both cleared before pickle"
        ),
        "pickle_scope": "reload inference parity only; global C RNG continuation is not saved",
    }


def run_rng_preflight(
    output_dir: Path,
    frozen_dir: Path = FROZEN_ARCHIVE,
) -> dict:
    condition_id = "thermometer4_ovr100"
    root_seed = MODEL_SEEDS[0]
    orders = {
        "forward": tuple(CLASS_NAMES),
        "reverse": tuple(reversed(CLASS_NAMES)),
    }
    results = {}
    for order_name, order in orders.items():
        results[order_name] = {}
        for device in order:
            detector_dir = Path(output_dir) / order_name / device
            results[order_name][device] = launch_detector(
                detector_dir,
                condition_id,
                root_seed,
                device,
                frozen_dir,
            )
    comparisons = {}
    passed = True
    for device in CLASS_NAMES:
        left = _load_npz(Path(output_dir) / "forward" / device / "raw_scores.npz")
        right = _load_npz(Path(output_dir) / "reverse" / device / "raw_scores.npz")
        arrays = {
            name: {
                "equal": np.array_equal(left[name], right[name]),
                "record": array_record(left[name]),
            }
            for name in left
        }
        same = set(left) == set(right) and all(item["equal"] for item in arrays.values())
        reload_ok = all(
            results[order][device]["model_artifact"][
                "reload_raw_class_sums_equal"
            ]
            for order in orders
        )
        gate_ok = all(
            results[order][device][
                "implementation_gate_margin_auroc_at_least_0_95"
            ]
            for order in orders
        )
        comparisons[device] = {
            "same_child_seed": (
                results["forward"][device]["child_seed"]
                == results["reverse"][device]["child_seed"]
            ),
            "all_raw_arrays_equal": same,
            "full_validation_test_reload_equal": reload_ok,
            "preflight_implementation_gate": gate_ok,
            "arrays": arrays,
        }
        passed &= (
            comparisons[device]["same_child_seed"] and same and reload_ok and gate_ok
        )
    report = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition_id,
        "condition_display_name": CONDITION_BY_ID[condition_id][
            "condition_display_name"
        ],
        "root_seed": root_seed,
        "orders": {name: list(order) for name, order in orders.items()},
        "each_detector_in_independent_process": True,
        "no_epoch_round_robin": True,
        "comparisons": comparisons,
        "passed": bool(passed),
    }
    write_json(Path(output_dir).parent / "rng_reproducibility.json", report)
    return report


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float]:
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten_numeric(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child = f"{prefix}[{index}]"
            result.update(_flatten_numeric(item, child))
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        number = float(value)
        if math.isfinite(number):
            result[prefix] = number
    return result


def summarize_seed_results(results: list[dict]) -> list[dict]:
    by_metric = defaultdict(dict)
    for result in results:
        seed = int(result["root_seed"])
        for metric, value in _flatten_numeric(result).items():
            by_metric[metric][seed] = value
    rows = []
    for metric, values_by_seed in sorted(by_metric.items()):
        values = np.asarray(list(values_by_seed.values()), dtype=np.float64)
        row = {
            "metric": metric,
            "n_seeds": len(values),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        for seed in MODEL_SEEDS:
            row[f"seed_{seed}"] = values_by_seed.get(seed, math.nan)
        rows.append(row)
    return rows


def run_condition(
    output_dir: Path,
    condition: dict,
    frozen_dir: Path = FROZEN_ARCHIVE,
    *,
    resume: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "condition_config.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            **condition,
            "model_root_seeds": list(MODEL_SEEDS),
            "child_seed_mapping": {
                str(seed): {
                    device: child_seed(seed, device_id)
                    for device_id, device in enumerate(CLASS_NAMES)
                }
                for seed in MODEL_SEEDS
            }
            if condition["architecture"]
            == "three_independent_one_vs_rest_binary_tms"
            else None,
        },
    )
    started = time.perf_counter()
    results = []
    reused_seeds = []
    for root_seed in MODEL_SEEDS:
        seed_dir = output_dir / f"seed_{root_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        result_path = seed_dir / "seed_result.json"
        if resume and result_path.is_file():
            result = read_json(result_path)
            if (
                result["condition_id"] != condition["condition_id"]
                or int(result["root_seed"]) != root_seed
            ):
                raise RuntimeError("existing seed result identity changed")
            if condition["architecture"] == "three_independent_one_vs_rest_binary_tms":
                detector_results = [
                    read_json(
                        seed_dir
                        / "detectors"
                        / device
                        / "detector_result.json"
                    )
                    for device in CLASS_NAMES
                ]
                if not all(
                    item["model_artifact"]["reload_raw_class_sums_equal"]
                    for item in detector_results
                ):
                    raise RuntimeError("existing detector reload gate failed")
            elif not result["reference_scientific_parity"]["passed"]:
                raise RuntimeError("existing multiclass reference parity failed")
            results.append(result)
            reused_seeds.append(root_seed)
            continue
        if condition["architecture"] == "one_three_class_multiclass_tm":
            result = run_multiclass_reference_seed(
                seed_dir, condition, root_seed, frozen_dir
            )
        else:
            detector_dirs = {
                device: seed_dir / "detectors" / device for device in CLASS_NAMES
            }
            for device in CLASS_NAMES:
                detector_result = detector_dirs[device] / "detector_result.json"
                if resume and detector_result.is_file():
                    continue
                if detector_dirs[device].exists() and any(
                    detector_dirs[device].iterdir()
                ):
                    raise RuntimeError("partial detector directory is not safely reusable")
                launch_detector(
                    detector_dirs[device],
                    condition["condition_id"],
                    root_seed,
                    device,
                    frozen_dir,
                )
            result = run_ovr_ensemble_seed(
                seed_dir, condition, root_seed, detector_dirs, frozen_dir
            )
            if condition["number_of_clauses"] == 100 and not all(
                result["implementation_gates"].values()
            ):
                raise RuntimeError(
                    f"OVR100 isolated implementation gate failed: "
                    f"{condition['condition_id']} seed {root_seed}"
                )
        results.append(result)
    summary_rows = summarize_seed_results(results)
    write_csv(output_dir / "condition_summary.csv", summary_rows)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition["condition_id"],
        "condition_display_name": condition["condition_display_name"],
        "model_root_seeds": list(MODEL_SEEDS),
        "total_runtime_seconds": sum(item["runtime_seconds"] for item in results),
        "runner_wall_seconds_this_invocation": time.perf_counter() - started,
        "resumed_existing_seed_results": reused_seeds,
        "seed_results": results,
        "summary_rows": summary_rows,
    }
    write_json(output_dir / "condition_summary.json", summary)
    return summary


def _long_row(
    condition: dict,
    seed: int,
    score_view: str,
    split: str,
    level: str,
    metric: str,
    value: float | int | None,
    *,
    device: str = "",
    route: str = "",
    method: str = "",
    variant: str = "",
) -> dict:
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "condition_id": condition["condition_id"],
        "condition_display_name": condition["condition_display_name"],
        "encoding": condition["encoding"],
        "architecture": condition["architecture"],
        "number_of_clauses": condition["number_of_clauses"],
        "root_seed": int(seed),
        "score_view": score_view,
        "split": split,
        "level": level,
        "device": device,
        "route": route,
        "method": method,
        "variant": variant,
        "metric": metric,
        "value": value,
    }


def build_objective_long_rows(output_dir: Path) -> list[dict]:
    rows = []
    counter_fields = (
        "E_iso",
        "E_pair",
        "E_triple",
        "focus_pair_minus_iso",
        "focus_triple_minus_iso",
        "focus_triple_minus_pair",
        "E_pair_positive",
        "E_triple_positive",
        "pair_strict_all_positive",
        "triple_strict_all_positive",
        "partner_pair_minus_iso",
        "third_triple_minus_pair",
    )
    method_fields = (
        "isolated_k1_argmax_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "exact_match",
        "concurrency_accuracy",
        "predicted_k_mae",
        "k0_fpr",
    )
    for condition in CONDITIONS:
        condition_dir = Path(output_dir) / condition["condition_id"]
        for seed in MODEL_SEEDS:
            result = read_json(condition_dir / f"seed_{seed}" / "seed_result.json")
            rows.append(
                _long_row(
                    condition,
                    seed,
                    "",
                    "",
                    "run",
                    "runtime_seconds",
                    result["runtime_seconds"],
                )
            )
            rows.append(
                _long_row(
                    condition,
                    seed,
                    "",
                    "",
                    "run",
                    "model_bytes",
                    result["model_bytes"],
                )
            )
            for device, passed in (result.get("implementation_gates") or {}).items():
                rows.append(
                    _long_row(
                        condition,
                        seed,
                        "margin",
                        "validation",
                        "implementation_gate",
                        "target_vs_other_margin_auroc_at_least_0_95",
                        int(passed),
                        device=device,
                    )
                )
            for device, training in (result.get("detector_training") or {}).items():
                for metric in (
                    "final_train_accuracy",
                    "validation_k1_target_vs_other_margin_auroc",
                    "validation_k1_target_vs_other_S_present_auroc",
                    "runtime_seconds",
                    "model_bytes",
                ):
                    rows.append(
                        _long_row(
                            condition,
                            seed,
                            "margin" if "margin" in metric else "",
                            "validation" if "auroc" in metric else "",
                            "detector_training",
                            metric,
                            training[metric],
                            device=device,
                        )
                    )
            for score_view, analysis in result["score_views"].items():
                for split in ("validation", "test"):
                    metrics = analysis[split]
                    counter = metrics["counterfactual"]
                    for field in counter_fields:
                        rows.append(
                            _long_row(
                                condition,
                                seed,
                                score_view,
                                split,
                                "overall",
                                field,
                                counter["overall"][field]["mean"],
                            )
                        )
                        for device in CLASS_NAMES:
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "device",
                                    field,
                                    counter["by_focus"][device][field]["mean"],
                                    device=device,
                                )
                            )
                        for route, values in counter["by_route"].items():
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "route",
                                    field,
                                    values[field]["mean"],
                                    device=route.split("->", 1)[0],
                                    route=route,
                                )
                            )
                    for variant, values in metrics["cross_talk"].items():
                        for field in (
                            "active_positive_rate",
                            "inactive_positive_rate",
                            "selectivity_positive_rate",
                        ):
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "cross_talk",
                                    field,
                                    values[field],
                                    variant=variant,
                                )
                            )
                        for field in (
                            "active_evidence",
                            "inactive_evidence",
                            "active_minus_max_inactive",
                        ):
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "cross_talk",
                                    f"{field}_mean",
                                    values[field]["mean"],
                                    variant=variant,
                                )
                            )
                    for device, values in metrics["score_discrimination"].items():
                        for field, value in values.items():
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "discrimination",
                                    field,
                                    value,
                                    device=device,
                                )
                            )
                    retention = metrics["conditional_retention"]
                    scopes = [("overall", "", "", retention["overall"])]
                    scopes.extend(
                        ("device", device, "", values)
                        for device, values in retention["by_device"].items()
                    )
                    scopes.extend(
                        (
                            "route",
                            route.split("->", 1)[0],
                            route,
                            values,
                        )
                        for route, values in retention["by_route"].items()
                    )
                    for level, device, route, values in scopes:
                        for field in (
                            "P_E_pair_positive_given_E_iso_positive",
                            "P_E_triple_positive_given_E_iso_positive",
                        ):
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    level,
                                    field,
                                    values[field],
                                    device=device,
                                    route=route,
                                )
                            )
                        for kind in ("pair", "triple"):
                            distribution = values[
                                f"{kind}_retention_E_iso_positive_only"
                            ]
                            for statistic in ("median", "q1", "q3"):
                                rows.append(
                                    _long_row(
                                        condition,
                                        seed,
                                        score_view,
                                        split,
                                        level,
                                        f"{kind}_retention_{statistic}_E_iso_positive_only",
                                        distribution[statistic],
                                        device=device,
                                        route=route,
                                    )
                                )
                    for method, values in metrics["methods"].items():
                        for field in method_fields:
                            rows.append(
                                _long_row(
                                    condition,
                                    seed,
                                    score_view,
                                    split,
                                    "method",
                                    field,
                                    values[field],
                                    method=method,
                                )
                            )
                        for k, k_values in values["per_k"].items():
                            for field in (
                                "exact_match",
                                "precision",
                                "recall",
                                "f1",
                                "concurrency_accuracy",
                                "predicted_k_mae",
                            ):
                                if field in k_values:
                                    rows.append(
                                        _long_row(
                                            condition,
                                            seed,
                                            score_view,
                                            split,
                                            "method_per_k",
                                            field,
                                            k_values[field],
                                            method=method,
                                            variant=f"k={k}",
                                        )
                                    )
                        for predicted_k, distribution in values[
                            "k0_predicted_k_distribution"
                        ].items():
                            for field in ("n", "rate"):
                                rows.append(
                                    _long_row(
                                        condition,
                                        seed,
                                        score_view,
                                        split,
                                        "method_k0_predicted_k",
                                        field,
                                        distribution[field],
                                        method=method,
                                        variant=f"predicted_k={predicted_k}",
                                    )
                                )
                        for active_set, active_values in values[
                            "per_active_set"
                        ].items():
                            for field in (
                                "exact_match",
                                "precision",
                                "recall",
                                "f1",
                                "concurrency_accuracy",
                                "predicted_k_mae",
                            ):
                                rows.append(
                                    _long_row(
                                        condition,
                                        seed,
                                        score_view,
                                        split,
                                        "method_per_active_set",
                                        field,
                                        active_values[field],
                                        method=method,
                                        variant=active_set,
                                    )
                                )
                        for device, device_values in values["per_device"].items():
                            for field in (
                                "precision",
                                "recall",
                                "f1",
                                "inactive_response_rate",
                            ):
                                rows.append(
                                    _long_row(
                                        condition,
                                        seed,
                                        score_view,
                                        split,
                                        "method_device",
                                        field,
                                        device_values[field],
                                        device=device,
                                        method=method,
                                    )
                                )
    return rows


def summarize_long_rows(rows: list[dict]) -> list[dict]:
    dimensions = (
        "condition_id",
        "condition_display_name",
        "encoding",
        "architecture",
        "number_of_clauses",
        "score_view",
        "split",
        "level",
        "device",
        "route",
        "method",
        "variant",
        "metric",
    )
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in dimensions)
        seed = int(row["root_seed"])
        if seed in grouped[key]:
            raise RuntimeError("duplicate objective summary identity")
        grouped[key][seed] = (
            None if row["value"] is None else float(row["value"])
        )
    result = []
    for key, values_by_seed in grouped.items():
        values = np.asarray(
            [value for value in values_by_seed.values() if value is not None],
            dtype=np.float64,
        )
        row = dict(zip(dimensions, key))
        row.update(
            {
                "n_seeds": len(values_by_seed),
                "n_valid": len(values),
                "mean": float(values.mean()) if len(values) else None,
                "std": float(values.std()) if len(values) else None,
                "min": float(values.min()) if len(values) else None,
                "max": float(values.max()) if len(values) else None,
            }
        )
        for seed in MODEL_SEEDS:
            row[f"seed_{seed}"] = values_by_seed.get(seed)
        result.append(row)
    return result


def comparison_matrix() -> tuple[dict, ...]:
    comparisons = []
    for encoding in ("binary4", "thermometer4"):
        multiclass = f"{encoding}_multiclass100"
        comparisons.extend(
            (
                {
                    "comparison_id": f"{encoding}_ovr100_minus_multiclass100",
                    "comparison_display_name": (
                        f"{CONDITION_BY_ID[f'{encoding}_ovr100']['condition_display_name']} "
                        f"minus {CONDITION_BY_ID[multiclass]['condition_display_name']}"
                    ),
                    "candidate": f"{encoding}_ovr100",
                    "reference": multiclass,
                },
                {
                    "comparison_id": f"{encoding}_ovr50_minus_multiclass100",
                    "comparison_display_name": (
                        f"{CONDITION_BY_ID[f'{encoding}_ovr50_total_capacity_matched']['condition_display_name']} "
                        f"minus {CONDITION_BY_ID[multiclass]['condition_display_name']}"
                    ),
                    "candidate": f"{encoding}_ovr50_total_capacity_matched",
                    "reference": multiclass,
                },
            )
        )
    for suffix in (
        "multiclass100",
        "ovr100",
        "ovr50_total_capacity_matched",
    ):
        candidate = f"thermometer4_{suffix}"
        reference = f"binary4_{suffix}"
        comparisons.append(
            {
                "comparison_id": f"thermometer4_minus_binary4_{suffix}",
                "comparison_display_name": (
                    f"{CONDITION_BY_ID[candidate]['condition_display_name']} minus "
                    f"{CONDITION_BY_ID[reference]['condition_display_name']}"
                ),
                "candidate": candidate,
                "reference": reference,
            }
        )
    return tuple(comparisons)


COMPARISONS = comparison_matrix()

PRIMARY_GROUP_PAIRED_METRICS = (
    "E_iso_positive",
    "E_iso",
    "E_pair",
    "E_triple",
    "focus_pair_minus_iso",
    "focus_triple_minus_iso",
    "focus_triple_minus_pair",
    "E_pair_positive",
    "E_triple_positive",
    "pair_strict_all_positive",
    "triple_strict_all_positive",
    "E_iso_normalized",
    "E_pair_normalized",
    "E_triple_normalized",
    "focus_pair_minus_iso_normalized",
    "focus_triple_minus_iso_normalized",
    "focus_triple_minus_pair_normalized",
    "partner_pair_minus_iso",
    "third_triple_minus_pair",
    "partner_pair_minus_iso_normalized",
    "third_triple_minus_pair_normalized",
)


def _load_primary_group_rows(output_dir: Path, condition_id: str, seed: int) -> dict:
    path = Path(output_dir) / condition_id / f"seed_{seed}" / "counterfactual_raw_rows.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["split"] == "test" and row["score_view"] == "S_present"
        ]
    result = {}
    for row in rows:
        group_id = row["counterfactual_group_id"]
        if group_id in result:
            raise RuntimeError("duplicate primary counterfactual group")
        result[group_id] = {
            **row,
            **{field: float(row[field]) for field in PRIMARY_GROUP_PAIRED_METRICS},
        }
    if len(result) != 60:
        raise RuntimeError("primary counterfactual group count changed")
    return result


def build_paired_rows(output_dir: Path, long_rows: list[dict]) -> list[dict]:
    rows = []
    metric_identity = (
        "root_seed",
        "score_view",
        "split",
        "level",
        "device",
        "route",
        "method",
        "variant",
        "metric",
    )
    by_condition = defaultdict(dict)
    for row in long_rows:
        key = tuple(row[field] for field in metric_identity)
        if key in by_condition[row["condition_id"]]:
            raise RuntimeError("duplicate seed-level metric identity")
        by_condition[row["condition_id"]][key] = row["value"]
    for comparison in COMPARISONS:
        candidate_id = comparison["candidate"]
        reference_id = comparison["reference"]
        common_keys = set(by_condition[candidate_id]) & set(by_condition[reference_id])
        for key in sorted(common_keys, key=lambda value: tuple(map(str, value))):
            candidate = by_condition[candidate_id][key]
            reference = by_condition[reference_id][key]
            if candidate is None or reference is None:
                continue
            if not np.isfinite(float(candidate)) or not np.isfinite(float(reference)):
                continue
            identity = dict(zip(metric_identity, key))
            device = identity["device"]
            direction = (
                "lower"
                if identity["metric"]
                in (
                    "predicted_k_mae",
                    "k0_fpr",
                    "inactive_response_rate",
                    "runtime_seconds",
                    "model_bytes",
                )
                else "higher"
            )
            delta = _clean_paired_delta(float(candidate) - float(reference))
            rows.append(
                {
                    "experiment_id": EXPERIMENT_ID,
                    "experiment_name": EXPERIMENT_NAME,
                    **comparison,
                    "candidate_display_name": CONDITION_BY_ID[candidate_id][
                        "condition_display_name"
                    ],
                    "reference_display_name": CONDITION_BY_ID[reference_id][
                        "condition_display_name"
                    ],
                    "aggregation": "seed_metric",
                    "counterfactual_group_id": "",
                    "focus_appliance": device,
                    **identity,
                    "candidate_value": float(candidate),
                    "reference_value": float(reference),
                    "delta": delta,
                    "preferred_direction": direction,
                    "improved": int(
                        _paired_delta_is_positive(delta)
                        if direction == "higher"
                        else _paired_delta_is_positive(-delta)
                    ),
                }
            )
        for seed in MODEL_SEEDS:
            candidate_groups = _load_primary_group_rows(output_dir, candidate_id, seed)
            reference_groups = _load_primary_group_rows(output_dir, reference_id, seed)
            if set(candidate_groups) != set(reference_groups):
                raise RuntimeError("paired counterfactual groups changed")
            for group_id in sorted(candidate_groups):
                candidate_row = candidate_groups[group_id]
                reference_row = reference_groups[group_id]
                if (
                    candidate_row["focus_appliance"] != reference_row["focus_appliance"]
                    or candidate_row["overlap_appliance"]
                    != reference_row["overlap_appliance"]
                ):
                    raise RuntimeError("paired route changed")
                route = (
                    f"{candidate_row['focus_appliance']}->"
                    f"{candidate_row['overlap_appliance']}"
                )
                for metric in PRIMARY_GROUP_PAIRED_METRICS:
                    candidate_value = candidate_row[metric]
                    reference_value = reference_row[metric]
                    rows.append(
                        {
                            "experiment_id": EXPERIMENT_ID,
                            "experiment_name": EXPERIMENT_NAME,
                            **comparison,
                            "candidate_display_name": CONDITION_BY_ID[candidate_id][
                                "condition_display_name"
                            ],
                            "reference_display_name": CONDITION_BY_ID[reference_id][
                                "condition_display_name"
                            ],
                            "aggregation": "counterfactual_group",
                            "root_seed": seed,
                            "score_view": "S_present",
                            "split": "test",
                            "level": "group",
                            "counterfactual_group_id": group_id,
                            "focus_appliance": candidate_row["focus_appliance"],
                            "device": candidate_row["focus_appliance"],
                            "route": route,
                            "method": "",
                            "variant": "",
                            "metric": metric,
                            "candidate_value": candidate_value,
                            "reference_value": reference_value,
                            "delta": _clean_paired_delta(
                                candidate_value - reference_value
                            ),
                            "preferred_direction": "higher",
                            "improved": int(
                                _paired_delta_is_positive(
                                    candidate_value - reference_value
                                )
                            ),
                        }
                    )
    return rows


def aggregate_group_pairs(
    paired_rows: list[dict], scope: str
) -> list[dict]:
    if scope not in ("route", "device", "overall"):
        raise ValueError("scope must be route, device, or overall")
    grouped = defaultdict(list)
    for row in paired_rows:
        if row["aggregation"] != "counterfactual_group":
            continue
        scope_value = (
            row["route"]
            if scope == "route"
            else row["focus_appliance"]
            if scope == "device"
            else "all"
        )
        key = (
            row["comparison_id"],
            row["comparison_display_name"],
            row["candidate"],
            row["reference"],
            int(row["root_seed"]),
            scope_value,
            row["metric"],
        )
        grouped[key].append(row)
    result = []
    for key, items in grouped.items():
        (
            comparison_id,
            display_name,
            candidate,
            reference,
            seed,
            scope_value,
            metric,
        ) = key
        result.append(
            {
                "experiment_id": EXPERIMENT_ID,
                "experiment_name": EXPERIMENT_NAME,
                "comparison_id": comparison_id,
                "comparison_display_name": display_name,
                "candidate": candidate,
                "reference": reference,
                "root_seed": seed,
                "scope": scope,
                "scope_value": scope_value,
                "metric": metric,
                "n_groups": len(items),
                "candidate_value": float(
                    np.mean([item["candidate_value"] for item in items])
                ),
                "reference_value": float(
                    np.mean([item["reference_value"] for item in items])
                ),
                "delta": _clean_paired_delta(
                    np.mean([item["delta"] for item in items])
                ),
            }
        )
    return result


def summarize_paired_seed_rows(rows: list[dict]) -> list[dict]:
    dimensions = (
        "comparison_id",
        "comparison_display_name",
        "candidate",
        "reference",
        "scope",
        "scope_value",
        "metric",
    )
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in dimensions)
        grouped[key][int(row["root_seed"])] = float(row["delta"])
    result = []
    for key, values_by_seed in grouped.items():
        values = np.asarray(
            [_clean_paired_delta(value) for value in values_by_seed.values()],
            dtype=np.float64,
        )
        row = dict(zip(dimensions, key))
        row.update(
            {
                "n_seeds": len(values),
                "mean_delta": _clean_paired_delta(values.mean()),
                "std_delta": float(values.std()),
                "min_delta": _clean_paired_delta(values.min()),
                "max_delta": _clean_paired_delta(values.max()),
                "positive_seed_count": int(
                    np.sum(values > PAIRED_DELTA_ATOL)
                ),
            }
        )
        for seed in MODEL_SEEDS:
            value = values_by_seed.get(seed, math.nan)
            row[f"seed_{seed}_delta"] = (
                _clean_paired_delta(value) if np.isfinite(value) else value
            )
        result.append(row)
    return result


def summarize_paired_metric_rows(rows: list[dict]) -> list[dict]:
    dimensions = (
        "comparison_id",
        "comparison_display_name",
        "candidate",
        "reference",
        "score_view",
        "split",
        "level",
        "focus_appliance",
        "route",
        "method",
        "variant",
        "metric",
    )
    grouped = defaultdict(dict)
    for row in rows:
        if row["aggregation"] != "seed_metric":
            continue
        key = tuple(row[field] for field in dimensions)
        grouped[key][int(row["root_seed"])] = float(row["delta"])
    result = []
    for key, values_by_seed in grouped.items():
        values = np.asarray(
            [_clean_paired_delta(value) for value in values_by_seed.values()],
            dtype=np.float64,
        )
        row = dict(zip(dimensions, key))
        row.update(
            {
                "n_seeds": len(values),
                "mean_delta": _clean_paired_delta(values.mean()),
                "std_delta": float(values.std()),
                "min_delta": _clean_paired_delta(values.min()),
                "max_delta": _clean_paired_delta(values.max()),
                "positive_seed_count": int(
                    np.sum(values > PAIRED_DELTA_ATOL)
                ),
            }
        )
        for seed in MODEL_SEEDS:
            value = values_by_seed.get(seed, math.nan)
            row[f"seed_{seed}_delta"] = (
                _clean_paired_delta(value) if np.isfinite(value) else value
            )
        result.append(row)
    return result


def write_seed_paired_rows(output_dir: Path, rows: list[dict]) -> None:
    for condition in CONDITIONS:
        for seed in MODEL_SEEDS:
            selected = [
                row
                for row in rows
                if int(row["root_seed"]) == seed
                and condition["condition_id"] in (row["candidate"], row["reference"])
            ]
            write_csv(
                Path(output_dir)
                / condition["condition_id"]
                / f"seed_{seed}"
                / "paired_comparison.csv",
                selected,
            )


def _summary_row(
    rows: list[dict],
    condition_id: str,
    metric: str,
    *,
    score_view: str = "S_present",
    split: str = "test",
    level: str = "overall",
    device: str = "",
    route: str = "",
    method: str = "",
    variant: str = "",
) -> dict:
    selected = [
        row
        for row in rows
        if row["condition_id"] == condition_id
        and row["score_view"] == score_view
        and row["split"] == split
        and row["level"] == level
        and row["device"] == device
        and row["route"] == route
        and row["method"] == method
        and row["variant"] == variant
        and row["metric"] == metric
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"expected one summary row for {condition_id}/{score_view}/{split}/"
            f"{level}/{device}/{route}/{method}/{variant}/{metric}, got {len(selected)}"
        )
    return selected[0]


def _paired_group_summary_row(
    rows: list[dict], comparison_id: str, scope: str, scope_value: str, metric: str
) -> dict:
    selected = [
        row
        for row in rows
        if row["comparison_id"] == comparison_id
        and row["scope"] == scope
        and row["scope_value"] == scope_value
        and row["metric"] == metric
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"expected one paired group summary for {comparison_id}/{scope}/"
            f"{scope_value}/{metric}, got {len(selected)}"
        )
    return selected[0]


def _capacity_comparison_metric(capacity: str, metric: str) -> str:
    if capacity == "ovr50" and metric in ("E_pair", "E_triple"):
        return f"{metric}_normalized"
    return metric


def _seed_values(row: dict, suffix: str = "") -> list[float]:
    tail = f"_{suffix}" if suffix else ""
    return [float(row[f"seed_{seed}{tail}"]) for seed in MODEL_SEEDS]


def _condition_group_rates(
    output_dir: Path,
    condition_id: str,
    metric: str,
    *,
    device: str | None = None,
    route: str | None = None,
) -> dict[int, float]:
    result = {}
    for seed in MODEL_SEEDS:
        rows = _load_primary_group_rows(output_dir, condition_id, seed).values()
        if device is not None:
            rows = [row for row in rows if row["focus_appliance"] == device]
        if route is not None:
            rows = [
                row
                for row in rows
                if f"{row['focus_appliance']}->{row['overlap_appliance']}" == route
            ]
        values = [float(row[metric]) for row in rows]
        if not values:
            raise RuntimeError("empty condition group selection")
        result[seed] = float(np.mean(values))
    return result


def scientific_verdict(
    output_dir: Path,
    objective_rows: list[dict],
    paired_group_summary: list[dict],
) -> dict:
    by_encoding = {}
    all_implementation_gates = True
    for condition in CONDITIONS:
        if condition["architecture"] != "three_independent_one_vs_rest_binary_tms":
            continue
        for seed in MODEL_SEEDS:
            result = read_json(
                Path(output_dir)
                / condition["condition_id"]
                / f"seed_{seed}"
                / "seed_result.json"
            )
            if condition["number_of_clauses"] == 100:
                all_implementation_gates &= all(result["implementation_gates"].values())

    for encoding in ("binary4", "thermometer4"):
        comparison_id = f"{encoding}_ovr100_minus_multiclass100"
        ovr100 = f"{encoding}_ovr100"
        ovr50 = f"{encoding}_ovr50_total_capacity_matched"
        pair = _paired_group_summary_row(
            paired_group_summary,
            comparison_id,
            "overall",
            "all",
            "pair_strict_all_positive",
        )
        triple = _paired_group_summary_row(
            paired_group_summary,
            comparison_id,
            "overall",
            "all",
            "triple_strict_all_positive",
        )
        fridge_pair = _paired_group_summary_row(
            paired_group_summary, comparison_id, "device", "fridge", "E_pair"
        )
        fridge_triple = _paired_group_summary_row(
            paired_group_summary, comparison_id, "device", "fridge", "E_triple"
        )
        triple_actual = _condition_group_rates(
            output_dir, ovr100, "triple_strict_all_positive"
        )
        isolated = {
            device: _condition_group_rates(
                output_dir, ovr100, "E_iso_positive", device=device
            )
            for device in CLASS_NAMES
        }
        fridge_routes = [
            route
            for route in (
                "fridge->microwave",
                "fridge->dishwasher",
                "microwave->fridge",
                "dishwasher->fridge",
            )
            if sum(
                value > 0
                for value in _condition_group_rates(
                    output_dir,
                    ovr100,
                    "pair_strict_all_positive",
                    route=route,
                ).values()
            )
            >= 4
        ]
        inactive_deltas = {}
        cross_talk_ok = True
        for variant in ("isolated", "pair"):
            candidate = _summary_row(
                objective_rows,
                ovr100,
                "inactive_positive_rate",
                level="cross_talk",
                variant=variant,
            )
            reference = _summary_row(
                objective_rows,
                f"{encoding}_multiclass100",
                "inactive_positive_rate",
                level="cross_talk",
                variant=variant,
            )
            delta = float(candidate["mean"] - reference["mean"])
            inactive_deltas[variant] = delta
            cross_talk_ok &= delta <= 0.10
        ovr50_comparison = f"{encoding}_ovr50_minus_multiclass100"
        ovr50_rows = {
            "pair_strict": _paired_group_summary_row(
                paired_group_summary,
                ovr50_comparison,
                "overall",
                "all",
                "pair_strict_all_positive",
            ),
            "triple_strict": _paired_group_summary_row(
                paired_group_summary,
                ovr50_comparison,
                "overall",
                "all",
                "triple_strict_all_positive",
            ),
            "fridge_E_pair_normalized": _paired_group_summary_row(
                paired_group_summary,
                ovr50_comparison,
                "device",
                "fridge",
                "E_pair_normalized",
            ),
            "fridge_E_triple_normalized": _paired_group_summary_row(
                paired_group_summary,
                ovr50_comparison,
                "device",
                "fridge",
                "E_triple_normalized",
            ),
        }
        checks = {
            "pair_strict_improves_at_least_4_of_5_roots": pair[
                "positive_seed_count"
            ]
            >= 4,
            "triple_strict_improves_at_least_4_of_5_roots": triple[
                "positive_seed_count"
            ]
            >= 4,
            "triple_strict_nonzero_at_least_4_of_5_roots": sum(
                value > 0 for value in triple_actual.values()
            )
            >= 4,
            "fridge_E_pair_improves_at_least_4_of_5_roots": fridge_pair[
                "positive_seed_count"
            ]
            >= 4,
            "fridge_E_triple_improves_at_least_4_of_5_roots": fridge_triple[
                "positive_seed_count"
            ]
            >= 4,
            "two_stable_fridge_routes": len(fridge_routes) >= 2,
            "isolated_evidence_intact": all(
                sum(value >= 0.80 for value in rates.values()) >= 4
                for rates in isolated.values()
            ),
            "inactive_cross_talk_increase_at_most_0_10": bool(cross_talk_ok),
            "OVR50_same_direction": all(
                _paired_delta_is_positive(row["mean_delta"])
                for row in ovr50_rows.values()
            ),
        }
        by_encoding[encoding] = {
            "checks": checks,
            "strong_support_for_this_encoding": all(checks.values()),
            "OVR100_pair_strict_paired": pair,
            "OVR100_triple_strict_paired": triple,
            "OVR100_fridge_E_pair_paired": fridge_pair,
            "OVR100_fridge_E_triple_paired": fridge_triple,
            "OVR100_triple_strict_by_root": triple_actual,
            "OVR100_E_iso_positive_rate_by_device_and_root": isolated,
            "stable_fridge_routes": fridge_routes,
            "inactive_positive_rate_delta": inactive_deltas,
            "OVR50_directional_checks": ovr50_rows,
        }

    if not all_implementation_gates:
        category = "invalid experiment"
        conclusion = "OVR100 isolated target-vs-rest implementation gate failed."
    elif all(item["strong_support_for_this_encoding"] for item in by_encoding.values()):
        category = "strong support"
        conclusion = (
            "Independent one-vs-rest training strongly supports training topology as "
            "the main limitation under both encodings."
        )
    else:
        primary_improvement = any(
            item["OVR100_pair_strict_paired"]["positive_seed_count"] >= 4
            or item["OVR100_triple_strict_paired"]["positive_seed_count"] >= 4
            or item["OVR100_fridge_E_pair_paired"]["positive_seed_count"] >= 4
            or item["OVR100_fridge_E_triple_paired"]["positive_seed_count"] >= 4
            for item in by_encoding.values()
        )
        if primary_improvement:
            category = "partial support"
            conclusion = (
                "Independent one-vs-rest training gives local raw S_present improvement, "
                "but the registered general compositional-response criteria are not all met."
            )
        else:
            category = "no support"
            conclusion = (
                "OVR100 learns isolated target-vs-rest discrimination, but raw S_present "
                "does not show stable pair, triple, or fridge recovery."
            )
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "pre_registered_rules_source": "experiment_design.json",
        "all_OVR100_implementation_gates_passed": bool(all_implementation_gates),
        "by_encoding": by_encoding,
        "category": category,
        "conclusion": conclusion,
        "round3b_worth_running": category in ("strong support", "partial support"),
        "round3b_name": "Round 3B — Train-only background-negative rejection test",
        "round3b_executed": False,
    }


def _load_primary_cross_talk(
    output_dir: Path, condition_id: str, seed: int
) -> dict[tuple[str, str, str], dict]:
    path = (
        Path(output_dir)
        / condition_id
        / f"seed_{seed}"
        / "inactive_device_cross_talk.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        selected = [
            row
            for row in csv.DictReader(handle)
            if row["split"] == "test" and row["score_view"] == "S_present"
        ]
    result = {}
    for row in selected:
        key = (
            row["counterfactual_group_id"],
            row["variant"],
            row["device"],
        )
        if key in result:
            raise RuntimeError("duplicate cross-talk identity")
        result[key] = {
            **row,
            "is_active": int(row["is_active"]),
            "evidence": float(row["evidence"]),
            "normalized_evidence": float(row["normalized_evidence"]),
            "evidence_positive": int(row["evidence_positive"]),
            "active_minus_max_inactive": (
                None
                if row["active_minus_max_inactive"] == ""
                else float(row["active_minus_max_inactive"])
            ),
        }
    if len(result) != 540:
        raise RuntimeError("cross-talk row count changed")
    return result


def build_cross_talk_paired_rows(output_dir: Path) -> list[dict]:
    rows = []
    for comparison in COMPARISONS:
        for seed in MODEL_SEEDS:
            candidate = _load_primary_cross_talk(
                output_dir, comparison["candidate"], seed
            )
            reference = _load_primary_cross_talk(
                output_dir, comparison["reference"], seed
            )
            if set(candidate) != set(reference):
                raise RuntimeError("paired cross-talk identity changed")
            for key in sorted(candidate):
                left = candidate[key]
                right = reference[key]
                if left["is_active"] != right["is_active"]:
                    raise RuntimeError("paired cross-talk active flag changed")
                selectivity_left = left["active_minus_max_inactive"]
                selectivity_right = right["active_minus_max_inactive"]
                rows.append(
                    {
                        "experiment_id": EXPERIMENT_ID,
                        "experiment_name": EXPERIMENT_NAME,
                        **comparison,
                        "root_seed": seed,
                        "counterfactual_group_id": key[0],
                        "variant": key[1],
                        "device": key[2],
                        "is_active": left["is_active"],
                        "candidate_evidence": left["evidence"],
                        "reference_evidence": right["evidence"],
                        "evidence_delta": left["evidence"] - right["evidence"],
                        "candidate_normalized_evidence": left[
                            "normalized_evidence"
                        ],
                        "reference_normalized_evidence": right[
                            "normalized_evidence"
                        ],
                        "normalized_evidence_delta": left[
                            "normalized_evidence"
                        ]
                        - right["normalized_evidence"],
                        "candidate_positive": left["evidence_positive"],
                        "reference_positive": right["evidence_positive"],
                        "positive_delta": left["evidence_positive"]
                        - right["evidence_positive"],
                        "candidate_selectivity": selectivity_left,
                        "reference_selectivity": selectivity_right,
                        "selectivity_delta": (
                            None
                            if selectivity_left is None or selectivity_right is None
                            else selectivity_left - selectivity_right
                        ),
                    }
                )
    return rows


def summarize_cross_talk_pairs(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["comparison_id"],
            row["comparison_display_name"],
            row["candidate"],
            row["reference"],
            int(row["root_seed"]),
            row["variant"],
            int(row["is_active"]),
            row["device"],
        )
        grouped[key].append(row)
    result = []
    for key, items in grouped.items():
        (
            comparison_id,
            comparison_display_name,
            candidate,
            reference,
            seed,
            variant,
            is_active,
            device,
        ) = key
        result.append(
            {
                "comparison_id": comparison_id,
                "comparison_display_name": comparison_display_name,
                "candidate": candidate,
                "reference": reference,
                "root_seed": seed,
                "variant": variant,
                "is_active": is_active,
                "device": device,
                "n_rows": len(items),
                "candidate_evidence_mean": float(
                    np.mean([row["candidate_evidence"] for row in items])
                ),
                "reference_evidence_mean": float(
                    np.mean([row["reference_evidence"] for row in items])
                ),
                "evidence_delta_mean": float(
                    np.mean([row["evidence_delta"] for row in items])
                ),
                "candidate_positive_rate": float(
                    np.mean([row["candidate_positive"] for row in items])
                ),
                "reference_positive_rate": float(
                    np.mean([row["reference_positive"] for row in items])
                ),
                "positive_rate_delta": float(
                    np.mean([row["positive_delta"] for row in items])
                ),
            }
        )
    return result


def run_test_gate(output_dir: Path) -> dict:
    command = [
        sys.executable,
        "-B",
        "-m",
        "unittest",
        "discover",
        "-s",
        "tests",
        "-p",
        "test_*.py",
        "-v",
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    log = completed.stdout + completed.stderr
    (Path(output_dir) / "test_verification.log").write_text(log, encoding="utf-8")
    import re

    match = re.search(r"Ran (\d+) tests? in ([0-9.]+)s", log)
    result = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "command": command,
        "returncode": completed.returncode,
        "tests_run": int(match.group(1)) if match else None,
        "unittest_reported_seconds": float(match.group(2)) if match else None,
        "wall_runtime_seconds": time.perf_counter() - started,
        "passed": completed.returncode == 0 and match is not None,
        "expected_warnings": [
            "pycuda is not installed; TMU uses CPU ClauseBanks",
            "TMU 0.8.3 may emit NumPy uint32 deprecation warnings",
        ],
    }
    write_json(Path(output_dir) / "test_verification.json", result)
    if not result["passed"]:
        raise RuntimeError("test gate failed; see test_verification.log")
    return result


def completeness_gate(output_dir: Path) -> dict:
    condition_status = {}
    all_models_reload = True
    passed = True
    for condition in CONDITIONS:
        seeds = {}
        for seed in MODEL_SEEDS:
            seed_dir = Path(output_dir) / condition["condition_id"] / f"seed_{seed}"
            result_path = seed_dir / "seed_result.json"
            seed_ok = result_path.is_file()
            detectors = {}
            if seed_ok:
                result = read_json(result_path)
                seed_ok &= result["condition_id"] == condition["condition_id"]
                seed_ok &= int(result["root_seed"]) == seed
                if condition["architecture"] == "three_independent_one_vs_rest_binary_tms":
                    for device in CLASS_NAMES:
                        detector_dir = seed_dir / "detectors" / device
                        detector_result_path = detector_dir / "detector_result.json"
                        detector_ok = detector_result_path.is_file()
                        if detector_ok:
                            detector_result = read_json(detector_result_path)
                            detector_ok &= bool(
                                detector_result["model_artifact"][
                                    "reload_raw_class_sums_equal"
                                ]
                            )
                            detector_ok &= (detector_dir / "model.pkl").is_file()
                            detector_ok &= (detector_dir / "raw_scores.npz").is_file()
                        detectors[device] = bool(detector_ok)
                        all_models_reload &= bool(detector_ok)
                    seed_ok &= all(detectors.values())
                else:
                    reference_ok = bool(
                        result.get("reference_scientific_parity", {}).get("passed")
                    )
                    detectors = {"frozen_multiclass_reference": reference_ok}
                    seed_ok &= reference_ok and (seed_dir / "model.pkl").is_file()
            seeds[str(seed)] = {
                "passed": bool(seed_ok),
                "models": detectors,
            }
            passed &= bool(seed_ok)
        condition_status[condition["condition_id"]] = {
            "condition_display_name": condition["condition_display_name"],
            "seeds": seeds,
            "five_root_seeds_complete": all(item["passed"] for item in seeds.values()),
        }
    result = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "conditions": condition_status,
        "six_conditions_five_seeds_complete": bool(passed),
        "all_OVR_models_reload_equal": bool(all_models_reload),
        "passed": bool(passed and all_models_reload),
    }
    write_json(Path(output_dir) / "completeness_gate.json", result)
    return result


def completed_seed_manifests(output_dir: Path) -> dict:
    result = {}
    for condition in CONDITIONS:
        for seed in MODEL_SEEDS:
            seed_dir = Path(output_dir) / condition["condition_id"] / f"seed_{seed}"
            if (seed_dir / "seed_result.json").is_file():
                result[f"{condition['condition_id']}/seed_{seed}"] = file_records(
                    seed_dir
                )
    return result


def protected_unchanged(before: dict, after: dict) -> dict:
    roots = {}
    passed = True
    for name in before:
        same = before[name]["path"] == after[name]["path"] and before[name][
            "files"
        ] == after[name]["files"]
        roots[name] = {
            "path": before[name]["path"],
            "file_count": len(before[name]["files"]),
            "all_files_equal": same,
        }
        passed &= same
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "roots": roots,
        "all_files_equal": bool(passed),
        "passed": bool(passed),
    }


def detector_learning_rows(output_dir: Path) -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        if condition["architecture"] != "three_independent_one_vs_rest_binary_tms":
            continue
        for seed in MODEL_SEEDS:
            for device in CLASS_NAMES:
                result = read_json(
                    Path(output_dir)
                    / condition["condition_id"]
                    / f"seed_{seed}"
                    / "detectors"
                    / device
                    / "detector_result.json"
                )
                rows.append(
                    {
                        "experiment_id": EXPERIMENT_ID,
                        "experiment_name": EXPERIMENT_NAME,
                        "condition_id": condition["condition_id"],
                        "condition_display_name": condition["condition_display_name"],
                        "root_seed": seed,
                        "device": device,
                        "child_seed": result["child_seed"],
                        "positive_train_rows": result["training_label_counts"]["1"],
                        "negative_train_rows": result["training_label_counts"]["0"],
                        "final_train_accuracy": result["final_train_accuracy"],
                        "validation_k1_margin_auroc": result[
                            "validation_k1_target_vs_other_margin_auroc"
                        ],
                        "validation_k1_S_present_auroc": result[
                            "validation_k1_target_vs_other_S_present_auroc"
                        ],
                        "OVR100_gate_passed": result[
                            "implementation_gate_margin_auroc_at_least_0_95"
                        ],
                        "runtime_seconds": result["runtime_seconds"],
                        "model_bytes": result["model_artifact"]["bytes"],
                        "model_sha256": result["model_artifact"]["sha256"],
                        "reload_raw_equal": result["model_artifact"][
                            "reload_raw_class_sums_equal"
                        ],
                    }
                )
    return rows


def build_secondary_detection_comparison(output_dir: Path) -> list[dict]:
    method_pairs = (
        ("native_independent_binary", "argmax_one_hot"),
        ("fixed_per_class", "fixed_per_class"),
        ("dynamic_mvp", "dynamic_mvp"),
        ("background_constrained", "background_constrained"),
    )
    metrics = ("macro_f1", "exact_match", "predicted_k_mae", "k0_fpr")
    rows = []
    for encoding in ("binary4", "thermometer4"):
        reference_id = f"{encoding}_multiclass100"
        for candidate_id in (
            f"{encoding}_ovr100",
            f"{encoding}_ovr50_total_capacity_matched",
        ):
            for seed in MODEL_SEEDS:
                candidate = read_json(
                    Path(output_dir)
                    / candidate_id
                    / f"seed_{seed}"
                    / "seed_result.json"
                )["score_views"]["margin"]["test"]["methods"]
                reference = read_json(
                    Path(output_dir)
                    / reference_id
                    / f"seed_{seed}"
                    / "seed_result.json"
                )["score_views"]["S_present"]["test"]["methods"]
                for candidate_method, reference_method in method_pairs:
                    for metric in metrics:
                        left = float(candidate[candidate_method][metric])
                        right = float(reference[reference_method][metric])
                        direction = "lower" if metric in ("predicted_k_mae", "k0_fpr") else "higher"
                        delta = left - right
                        rows.append(
                            {
                                "experiment_id": EXPERIMENT_ID,
                                "experiment_name": EXPERIMENT_NAME,
                                "candidate": candidate_id,
                                "candidate_display_name": CONDITION_BY_ID[candidate_id][
                                    "condition_display_name"
                                ],
                                "reference": reference_id,
                                "reference_display_name": CONDITION_BY_ID[reference_id][
                                    "condition_display_name"
                                ],
                                "root_seed": seed,
                                "candidate_score": "margin",
                                "reference_score": "multiclass raw class sums",
                                "candidate_method": candidate_method,
                                "reference_method": reference_method,
                                "metric": metric,
                                "candidate_value": left,
                                "reference_value": right,
                                "delta": delta,
                                "preferred_direction": direction,
                                "improved": int(
                                    delta < 0 if direction == "lower" else delta > 0
                                ),
                            }
                        )
    return rows


METHOD_DISPLAY = {
    "argmax_one_hot": "Legacy argmax one-hot",
    "fixed_per_class": "Validation fixed per-device thresholds",
    "dynamic_mvp": "Frozen dynamic MVP formula",
    "always_off": "Always off",
    "always_on": "Always on",
    "background_constrained": "Validation background-constrained thresholds",
    "native_independent_binary": "Native independent binary decisions",
    "margin_gt_zero": "Binary margin greater than zero",
}


def _short_condition(condition: dict) -> str:
    encoding = (
        "Ordinary binary 4-bit"
        if condition["encoding"] == "binary4"
        else "Thermometer 4-bit feature-matched"
    )
    topology = (
        "one three-class multiclass TM"
        if condition["architecture"] == "one_three_class_multiclass_tm"
        else "three independent one-vs-rest TMs"
    )
    return f"{encoding}\n{topology}\n{condition['number_of_clauses']} clauses/class"


def make_plots(output_dir: Path, summary_rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    x = np.arange(len(CONDITIONS), dtype=np.float64)
    labels = [_short_condition(condition) for condition in CONDITIONS]
    seed_offsets = np.linspace(-0.13, 0.13, len(MODEL_SEEDS))

    fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=True)
    for axis, metric, title in zip(
        axes,
        ("pair_strict_all_positive", "triple_strict_all_positive"),
        ("Pair strict joint-positive rate", "Triple strict joint-positive rate"),
    ):
        means = []
        errors = []
        for index, condition in enumerate(CONDITIONS):
            row = _summary_row(summary_rows, condition["condition_id"], metric)
            values = _seed_values(row)
            means.append(row["mean"])
            errors.append(row["std"])
            axis.scatter(
                index + seed_offsets,
                values,
                s=24,
                color="black",
                alpha=0.65,
                zorder=3,
            )
        axis.bar(x, means, yerr=errors, capsize=4, color="#4C78A8", alpha=0.78)
        axis.set_title(title)
        axis.set_xticks(x, labels, rotation=18, ha="right", fontsize=8)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Rate across matched counterfactual groups")
    fig.suptitle(
        f"{EXPERIMENT_NAME}\nPrimary raw class-sum mechanism evidence",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "mechanism_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6), sharey=True)
    colors = ("#4C78A8", "#F58518", "#54A24B")
    for axis, device in zip(axes, CLASS_NAMES):
        for offset, metric, color in zip(
            (-0.24, 0.0, 0.24),
            ("E_iso", "E_pair", "E_triple"),
            colors,
        ):
            means = [
                _summary_row(
                    summary_rows,
                    condition["condition_id"],
                    metric,
                    level="device",
                    device=device,
                )["mean"]
                for condition in CONDITIONS
            ]
            axis.bar(x + offset, means, width=0.23, color=color, label=metric)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(device.capitalize())
        axis.set_xticks(x, labels, rotation=18, ha="right", fontsize=7)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Matched-background raw evidence")
    axes[-1].legend(loc="best")
    fig.suptitle(
        f"{EXPERIMENT_NAME}\nPer-device primary S_present evidence",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "per_device_comparison.png", dpi=180)
    plt.close(fig)

    metrics = ("macro_f1", "exact_match", "k0_fpr")
    methods = (
        "argmax_one_hot",
        "fixed_per_class",
        "dynamic_mvp",
        "background_constrained",
        "always_off",
        "always_on",
    )
    fig, axes = plt.subplots(2, 3, figsize=(20, 11), sharex=False)
    for column, metric in enumerate(metrics):
        for row_index, score_view in enumerate(("S_present", "margin")):
            axis = axes[row_index, column]
            conditions = [
                condition
                for condition in CONDITIONS
                if score_view == "S_present"
                or condition["architecture"]
                == "three_independent_one_vs_rest_binary_tms"
            ]
            local_x = np.arange(len(conditions), dtype=np.float64)
            local_methods = list(methods)
            if score_view == "margin":
                local_methods.append("native_independent_binary")
            for method_index, method in enumerate(local_methods):
                values = [
                    _summary_row(
                        summary_rows,
                        condition["condition_id"],
                        metric,
                        score_view=score_view,
                        level="method",
                        method=method,
                    )["mean"]
                    for condition in conditions
                ]
                axis.plot(
                    local_x,
                    values,
                    marker="o",
                    linewidth=1.1,
                    label=METHOD_DISPLAY[method],
                )
            axis.set_title(f"{score_view}: {metric}")
            axis.set_xticks(
                local_x,
                [_short_condition(condition) for condition in conditions],
                rotation=18,
                ha="right",
                fontsize=7,
            )
            axis.set_ylim(-0.02, 1.02 if metric != "predicted_k_mae" else None)
            axis.grid(axis="y", alpha=0.25)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=4, fontsize=8)
    fig.suptitle(
        f"{EXPERIMENT_NAME}\nPrediction metrics; primary S_present and secondary margin are separate",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_dir / "prediction_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _format_mean(row: dict, digits: int = 3) -> str:
    if row is None or row.get("mean") is None:
        return "n/a"
    return f"{row['mean']:.{digits}f} ± {row['std']:.{digits}f}"


def _optional_summary_row(rows: list[dict], *args: Any, **kwargs: Any) -> dict | None:
    try:
        return _summary_row(rows, *args, **kwargs)
    except RuntimeError as error:
        if "got 0" not in str(error):
            raise
        return None


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def summarize_secondary_detection(rows: list[dict]) -> list[dict]:
    dimensions = (
        "candidate",
        "candidate_display_name",
        "reference",
        "reference_display_name",
        "candidate_score",
        "reference_score",
        "candidate_method",
        "reference_method",
        "metric",
        "preferred_direction",
    )
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in dimensions)
        grouped[key][int(row["root_seed"])] = row
    result = []
    for key, by_seed in grouped.items():
        candidates = np.asarray(
            [row["candidate_value"] for row in by_seed.values()], dtype=np.float64
        )
        references = np.asarray(
            [row["reference_value"] for row in by_seed.values()], dtype=np.float64
        )
        deltas = candidates - references
        result.append(
            {
                **dict(zip(dimensions, key)),
                "n_seeds": len(by_seed),
                "candidate_mean": float(candidates.mean()),
                "candidate_std": float(candidates.std()),
                "reference_mean": float(references.mean()),
                "reference_std": float(references.std()),
                "mean_delta": float(deltas.mean()),
                "std_delta": float(deltas.std()),
                "improved_seed_count": int(
                    np.sum([row["improved"] for row in by_seed.values()])
                ),
                **{
                    f"seed_{seed}_delta": by_seed.get(seed, {}).get("delta", math.nan)
                    for seed in MODEL_SEEDS
                },
            }
        )
    return result


def _aggregate_route_rows(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["comparison_id"],
            row["comparison_display_name"],
            row["candidate"],
            row["reference"],
            row["scope"],
            row["scope_value"],
            row["metric"],
        )
        grouped[key].append(row)
    result = []
    for key, items in grouped.items():
        candidate = np.asarray(
            [row["candidate_value"] for row in items], dtype=np.float64
        )
        reference = np.asarray(
            [row["reference_value"] for row in items], dtype=np.float64
        )
        delta = np.asarray(
            [
                _clean_paired_delta(left - right)
                for left, right in zip(candidate, reference)
            ],
            dtype=np.float64,
        )
        result.append(
            {
                **dict(
                    zip(
                        (
                            "comparison_id",
                            "comparison_display_name",
                            "candidate",
                            "reference",
                            "scope",
                            "scope_value",
                            "metric",
                        ),
                        key,
                    )
                ),
                "n_seeds": len(items),
                "candidate_mean": float(candidate.mean()),
                "candidate_std": float(candidate.std()),
                "reference_mean": float(reference.mean()),
                "reference_std": float(reference.std()),
                "mean_delta": _clean_paired_delta(delta.mean()),
                "std_delta": float(delta.std()),
                "positive_seed_count": int(
                    np.sum(delta > PAIRED_DELTA_ATOL)
                ),
            }
        )
    return result


def generate_final_report(
    output_dir: Path,
    summary_rows: list[dict],
    route_summary: list[dict],
    detector_rows: list[dict],
    secondary_summary: list[dict],
    verdict: dict,
    gates: dict,
    condition_summaries: dict[str, dict],
) -> None:
    output_dir = Path(output_dir)
    resource_rows = []
    for condition in CONDITIONS:
        runtime = _summary_row(
            summary_rows,
            condition["condition_id"],
            "runtime_seconds",
            score_view="",
            split="",
            level="run",
        )
        model_bytes = _summary_row(
            summary_rows,
            condition["condition_id"],
            "model_bytes",
            score_view="",
            split="",
            level="run",
        )
        resource_rows.append(
            [
                f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                condition["model_count"],
                condition["number_of_clauses"],
                condition["total_class_clauses"],
                condition["training_rows_per_model_per_epoch"],
                condition["training_rows_per_ensemble_per_epoch"],
                _format_mean(runtime, 3),
                f"{model_bytes['mean'] / 1_048_576:.2f} ± {model_bytes['std'] / 1_048_576:.2f} MiB",
                f"{condition_summaries[condition['condition_id']]['total_runtime_seconds']:.3f}s",
            ]
        )

    detector_table = []
    for condition in CONDITIONS:
        if condition["architecture"] != "three_independent_one_vs_rest_binary_tms":
            continue
        for device in CLASS_NAMES:
            selected = [
                row
                for row in detector_rows
                if row["condition_id"] == condition["condition_id"]
                and row["device"] == device
            ]
            margin = np.asarray(
                [row["validation_k1_margin_auroc"] for row in selected]
            )
            present = np.asarray(
                [row["validation_k1_S_present_auroc"] for row in selected]
            )
            train = np.asarray([row["final_train_accuracy"] for row in selected])
            detector_table.append(
                [
                    f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                    device,
                    f"{train.mean():.3f} ± {train.std():.3f}",
                    f"{margin.mean():.3f} ± {margin.std():.3f}",
                    f"{present.mean():.3f} ± {present.std():.3f}",
                    f"{sum(row['OVR100_gate_passed'] for row in selected)}/5",
                    f"{sum(row['reload_raw_equal'] for row in selected)}/5",
                ]
            )

    mechanism_table = []
    for condition in CONDITIONS:
        pair = _summary_row(
            summary_rows, condition["condition_id"], "pair_strict_all_positive"
        )
        triple = _summary_row(
            summary_rows, condition["condition_id"], "triple_strict_all_positive"
        )
        iso_rates = _condition_group_rates(
            output_dir, condition["condition_id"], "E_iso_positive"
        )
        iso = np.asarray(list(iso_rates.values()), dtype=np.float64)
        mechanism_table.append(
            [
                f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                f"{iso.mean():.3f} ± {iso.std():.3f}",
                _format_mean(pair),
                _format_mean(triple),
            ]
        )

    device_table = []
    for condition in CONDITIONS:
        for device in CLASS_NAMES:
            values = {
                metric: _summary_row(
                    summary_rows,
                    condition["condition_id"],
                    metric,
                    level="device",
                    device=device,
                )
                for metric in ("E_iso", "E_pair", "E_triple")
            }
            pair_retention = _optional_summary_row(
                summary_rows,
                condition["condition_id"],
                "pair_retention_median_E_iso_positive_only",
                level="device",
                device=device,
            )
            triple_retention = _optional_summary_row(
                summary_rows,
                condition["condition_id"],
                "triple_retention_median_E_iso_positive_only",
                level="device",
                device=device,
            )
            device_table.append(
                [
                    f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                    device,
                    _format_mean(values["E_iso"]),
                    _format_mean(values["E_pair"]),
                    _format_mean(values["E_triple"]),
                    _format_mean(pair_retention),
                    _format_mean(triple_retention),
                ]
            )

    route_table = []
    for encoding in ("binary4", "thermometer4"):
        comparison_id = f"{encoding}_ovr100_minus_multiclass100"
        for route in (
            "fridge->microwave",
            "fridge->dishwasher",
            "microwave->fridge",
            "microwave->dishwasher",
            "dishwasher->fridge",
            "dishwasher->microwave",
        ):
            selected = {
                row["metric"]: row
                for row in route_summary
                if row["comparison_id"] == comparison_id
                and row["scope"] == "route"
                and row["scope_value"] == route
                and row["metric"]
                in ("pair_strict_all_positive", "E_pair", "E_triple")
            }
            route_table.append(
                [
                    "Ordinary binary 4-bit" if encoding == "binary4" else "Thermometer 4-bit feature-matched",
                    route,
                    f"{selected['pair_strict_all_positive']['reference_mean']:.3f}",
                    f"{selected['pair_strict_all_positive']['candidate_mean']:.3f}",
                    f"{selected['pair_strict_all_positive']['mean_delta']:+.3f}",
                    f"{selected['E_pair']['mean_delta']:+.3f}",
                    f"{selected['E_triple']['mean_delta']:+.3f}",
                ]
            )

    cross_talk_table = []
    for condition in CONDITIONS:
        for variant in ("isolated", "pair"):
            inactive = _summary_row(
                summary_rows,
                condition["condition_id"],
                "inactive_positive_rate",
                level="cross_talk",
                variant=variant,
            )
            active = _summary_row(
                summary_rows,
                condition["condition_id"],
                "active_positive_rate",
                level="cross_talk",
                variant=variant,
            )
            selectivity = _summary_row(
                summary_rows,
                condition["condition_id"],
                "selectivity_positive_rate",
                level="cross_talk",
                variant=variant,
            )
            cross_talk_table.append(
                [
                    f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                    variant,
                    _format_mean(active),
                    _format_mean(inactive),
                    _format_mean(selectivity),
                ]
            )

    prediction_table = []
    primary_methods = (
        "fixed_per_class",
        "dynamic_mvp",
        "background_constrained",
    )
    for condition in CONDITIONS:
        for split in ("validation", "test"):
            for method in primary_methods:
                metrics = {
                    name: _summary_row(
                        summary_rows,
                        condition["condition_id"],
                        name,
                        split=split,
                        level="method",
                        method=method,
                    )
                    for name in ("macro_f1", "exact_match", "predicted_k_mae", "k0_fpr")
                }
                prediction_table.append(
                    [
                        f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                        "multiclass appliance raw sum" if condition["architecture"] == "one_three_class_multiclass_tm" else "OVR S_present",
                        split,
                        METHOD_DISPLAY[method],
                        _format_mean(metrics["macro_f1"]),
                        _format_mean(metrics["exact_match"]),
                        _format_mean(metrics["predicted_k_mae"]),
                        _format_mean(metrics["k0_fpr"]),
                    ]
                )
        if condition["architecture"] == "three_independent_one_vs_rest_binary_tms":
            for split in ("validation", "test"):
                for method in ("native_independent_binary", "fixed_per_class", "background_constrained"):
                    metrics = {
                        name: _summary_row(
                            summary_rows,
                            condition["condition_id"],
                            name,
                            score_view="margin",
                            split=split,
                            level="method",
                            method=method,
                        )
                        for name in ("macro_f1", "exact_match", "predicted_k_mae", "k0_fpr")
                    }
                    prediction_table.append(
                        [
                            f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                            "OVR margin",
                            split,
                            METHOD_DISPLAY[method],
                            _format_mean(metrics["macro_f1"]),
                            _format_mean(metrics["exact_match"]),
                            _format_mean(metrics["predicted_k_mae"]),
                            _format_mean(metrics["k0_fpr"]),
                        ]
                    )

    per_device_prediction = []
    for condition in CONDITIONS:
        for device in CLASS_NAMES:
            metrics = {
                name: _summary_row(
                    summary_rows,
                    condition["condition_id"],
                    name,
                    level="method_device",
                    device=device,
                    method="fixed_per_class",
                )
                for name in ("precision", "recall", "f1", "inactive_response_rate")
            }
            per_device_prediction.append(
                [
                    f"{condition['condition_display_name']} (`{condition['condition_id']}`)",
                    device,
                    _format_mean(metrics["precision"]),
                    _format_mean(metrics["recall"]),
                    _format_mean(metrics["f1"]),
                    _format_mean(metrics["inactive_response_rate"]),
                ]
            )

    paired_table = []
    for encoding in ("binary4", "thermometer4"):
        for capacity in ("ovr100", "ovr50"):
            comparison_id = f"{encoding}_{capacity}_minus_multiclass100"
            for scope, scope_value, metric in (
                ("overall", "all", "pair_strict_all_positive"),
                ("overall", "all", "triple_strict_all_positive"),
                ("device", "fridge", "E_pair"),
                ("device", "fridge", "E_triple"),
            ):
                comparison_metric = _capacity_comparison_metric(capacity, metric)
                row = next(
                    item
                    for item in route_summary
                    if item["comparison_id"] == comparison_id
                    and item["scope"] == scope
                    and item["scope_value"] == scope_value
                    and item["metric"] == comparison_metric
                )
                paired_table.append(
                    [
                        row["comparison_display_name"],
                        f"{scope}:{scope_value}",
                        comparison_metric,
                        f"{row['reference_mean']:.3f}",
                        f"{row['candidate_mean']:.3f}",
                        f"{row['mean_delta']:+.3f} ± {row['std_delta']:.3f}",
                        f"{row['positive_seed_count']}/5",
                    ]
                )

    failed = {
        encoding: [name for name, value in details["checks"].items() if not value]
        for encoding, details in verdict["by_encoding"].items()
    }
    report = f"""# {EXPERIMENT_NAME}

## Gates

- Frozen source: `{FROZEN_ARCHIVE}`.
- Tests: {gates['tests']['tests_run']} passed; return code {gates['tests']['returncode']}.
- Data/hash parity: `{gates['data']['passed']}`.
- Frozen multiclass parity: `{gates['baseline']['passed']}`.
- Independent-process RNG order/repeat parity: `{gates['rng']['passed']}`.
- Six conditions × five root seeds complete: `{gates['completeness']['passed']}`.
- Protected baseline/result directories unchanged: `{gates['protected']['passed']}`.

数据直接加载冻结的 150 条 isolated train、240 条 validation 和 240 条 test；未重建 simulator 数据。两个 multiclass 条件严格复用冻结五-seed模型与 raw sums，没有重训。OVR 的每个 condition × root seed × device 使用独立 Python 进程，10 epochs 完整训练，不交错 epoch。

## Conditions and resources

{_markdown_table(['Human-readable condition', 'models', 'clauses/class', 'total class clauses', 'rows/model/epoch', 'rows/ensemble/epoch', 'seed runtime mean±SD', 'model bytes mean±SD', 'sum of five seed runtimes'], resource_rows)}

Multiclass runtime 是冻结实验记录；OVR seed runtime 是三台 detector runtime 之和。每个 condition 的当前 runner wall time 另存在 `condition_summary.json`。

## OVR isolated implementation gate

{_markdown_table(['Human-readable condition', 'device', 'final train accuracy', 'validation k=1 margin AUROC', 'validation k=1 S_present AUROC', 'AUROC gate roots', 'reload parity roots'], detector_table)}

OVR100 的有效性门槛是每台 detector 在每个 root seed 上 validation k=1 target-vs-rest margin AUROC ≥ 0.95。OVR50 同样完整保留结果，但不决定整轮有效性。

## Primary raw class-sum mechanism: S_present

{_markdown_table(['Human-readable condition', 'P(E_iso>0)', 'pair strict', 'triple strict'], mechanism_table)}

{_markdown_table(['Human-readable condition', 'device', 'E_iso', 'E_pair', 'E_triple', 'pair retention median', 'triple retention median'], device_table)}

Retention 只对 `E_iso > 0` 的 matched groups 计算；表中是每个 seed 的 conditional median 再做五-seed mean±population SD。原始整数、归一化值、有效 n、Q1/Q3 均保存在 seed JSON/CSV 和 root summary。

## OVR100 versus multiclass by route

{_markdown_table(['encoding', 'directed route', 'MC pair strict', 'OVR100 pair strict', 'pair strict delta', 'E_pair delta', 'E_triple delta'], route_table)}

## Inactive-device cross-talk

{_markdown_table(['Human-readable condition', 'variant', 'active E>0 rate', 'inactive E>0 rate', 'active-minus-max-inactive >0 rate'], cross_talk_table)}

逐 group、variant、device 的 active/inactive evidence 与 paired delta 在 `inactive_device_cross_talk.csv`、`cross_talk_paired_rows.csv` 和 `cross_talk_paired_summary.csv` 中。pair/triple strict 若伴随 inactive 分数普遍上升，不按选择性 compositionality 解读。

## Registered paired mechanism comparisons

{_markdown_table(['comparison', 'scope', 'metric', 'reference', 'candidate', 'paired delta mean±SD', 'positive roots'], paired_table)}

比较以同 root seed、counterfactual group、route 和 row 配对。五个 roots 是推断单位；没有把 `5 × 60` groups 当成 300 个独立 seed，也没有作显著性声明或结果后 bootstrap。OVR50 与 multiclass 的 E 大小比较使用 `raw / (number_of_clauses / 2)`；原始整数 raw E 仍完整保留。

## Prediction metrics

{_markdown_table(['Human-readable condition', 'score', 'split', 'method', 'macro F1', 'exact', 'predicted-k MAE', 'k0 family-wise FPR'], prediction_table)}

Primary `S_present` 与 secondary margin 始终分开。完整五方法、OVR native/margin>0、per-k、per-active-set、k0 predicted-k distribution、AUROC/AUPRC 和 per-device absent FPR 在 `prediction_method_summary.csv`、`per_device_prediction_summary.csv`、`per_k_prediction_summary.csv`、`per_active_set_prediction_summary.csv` 与 seed metrics 中。

### Fixed-threshold per-device test metrics on primary score

{_markdown_table(['Human-readable condition', 'device', 'precision', 'recall', 'F1', 'absent FPR'], per_device_prediction)}

Background-constrained thresholds只在 validation device-absent rows 上选择，约束 per-device FPR ≤ 5%，再最大化 recall；test 没有参与选择。dynamic MVP 使用冻结公式和候选网格，结果只代表该候选公式。

## Interpretation

- Registered category: **{verdict['category']}**.
- Raw `S_present`: {verdict['conclusion']}
- Failed strong checks, ordinary binary 4-bit: `{failed['binary4']}`.
- Failed strong checks, thermometer 4-bit feature-matched: `{failed['thermometer4']}`.
- Secondary margin/native comparison is descriptive and stored in `secondary_detection_summary.csv`; margin success is not relabeled as raw class-sum success.
- Next registered experiment worth running: `{verdict['round3b_worth_running']}` — {verdict['round3b_name']}.

OVR同时拆除 multiclass 竞争并让每个 detector 对全部 100 个 rest examples 接收反馈；即使成功，本轮也只能归因于 independent binary objective / complete rest feedback 的整体变化，不能唯一归因于 random non-target 更新。

## Scope and reproducibility

- Formal output: `{output_dir.resolve()}`.
- Verified archive: `{DEFAULT_ARCHIVE_DIR.resolve()}`.
- Reproduction: `uv run python -B run_tmu_objective_ablation.py`.
- Read-only verification: `uv run python -B scripts/verify_round3a_results.py --results-dir <output-or-archive>`.
- Exact code snapshot: `code_snapshot/`.
- Full payload hashes: verified archive `archive_manifest.json`.

没有运行 background training、overlap training、thermometer15、REDD、rTM、streaming、Round 3B 或参数搜索。没有修改 simulator、旧 baseline、旧 encoding-ablation 结果或 Han 项目。没有 commit、push 或 PR。
"""
    (output_dir / "final_report.md").write_text(report, encoding="utf-8")
    readme = f"""# {EXPERIMENT_NAME}

This directory preserves the six-condition, five-root-seed objective ablation with frozen data and multiclass references.

- Scientific report: `final_report.md`
- Machine-readable summary: `objective_summary.json`
- Raw paired rows: `paired_comparison.csv`
- Reproduce: `uv run python -B run_tmu_objective_ablation.py`
- Verify: `uv run python -B scripts/verify_round3a_results.py --results-dir {output_dir.resolve()}`

Primary mechanism score is OVR class-1 `S_present`; binary margin is secondary and is never substituted for raw class-sum evidence.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def save_code_snapshot(output_dir: Path) -> dict:
    snapshot = Path(output_dir) / "code_snapshot"
    paths = [
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "uv.lock",
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "simulator.py",
    ]
    paths.extend(sorted(PROJECT_ROOT.glob("run_*.py")))
    paths.extend(sorted((PROJECT_ROOT / "src").rglob("*.py")))
    paths.extend(sorted((PROJECT_ROOT / "tests").glob("test_*.py")))
    paths.extend(sorted((PROJECT_ROOT / "scripts").glob("*.py")))
    for source in paths:
        relative = source.relative_to(PROJECT_ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    records = file_records(snapshot)
    result = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "source_root": str(PROJECT_ROOT),
        "file_count": len(records),
        "files": records,
        "manifest_excludes_self": True,
    }
    write_json(snapshot / "code_snapshot_manifest.json", result)
    return result


def git_state() -> dict:
    def run(*arguments: str) -> dict:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        return {
            "command": ["git", *arguments],
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "status_short": run("status", "--short"),
        "diff_stat": run("diff", "--stat"),
        "head": run("rev-parse", "HEAD"),
        "actions": {
            "commit": False,
            "push": False,
            "pull_request": False,
        },
    }


def archive_results(source_dir: Path, archive_dir: Path) -> dict:
    source_dir = Path(source_dir).resolve()
    archive_dir = Path(archive_dir).resolve()
    if archive_dir.exists():
        raise FileExistsError(f"verified archive already exists: {archive_dir}")
    source_files = file_records(source_dir)
    shutil.copytree(source_dir, archive_dir, copy_function=shutil.copy2)
    archive_files = file_records(archive_dir)
    copied = all(
        relative in archive_files and archive_files[relative] == record
        for relative, record in source_files.items()
    )
    parity = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "source": str(source_dir),
        "archive": str(archive_dir),
        "source_file_count": len(source_files),
        "all_source_files_copied_with_equal_sha256": bool(copied),
        "source_files": source_files,
        "passed": bool(copied),
    }
    write_json(archive_dir / "source_to_archive_parity.json", parity)
    payload = file_records(archive_dir)
    payload.pop("archive_manifest.json", None)
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "archive_root": str(archive_dir),
        "payload_file_count": len(payload),
        "payload_files": payload,
        "manifest_excludes_self": True,
    }
    write_json(archive_dir / "archive_manifest.json", manifest)
    if not copied:
        raise RuntimeError("verified archive copy parity failed")
    return manifest


def _safe_new_output(output_dir: Path) -> Path:
    output_dir = Path(output_dir).resolve()
    protected = {
        LIVE_BINARY_BASELINE.resolve(),
        LIVE_ENCODING_RESULTS.resolve(),
        FROZEN_ARCHIVE.resolve(),
    }
    if output_dir in protected:
        raise ValueError("Round 3A output cannot be an existing protected result")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_round3a(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    archive_dir: Path = DEFAULT_ARCHIVE_DIR,
    frozen_dir: Path = FROZEN_ARCHIVE,
    *,
    resume: bool = False,
) -> dict:
    output_dir = Path(output_dir).resolve()
    if resume:
        if not output_dir.is_dir():
            raise FileNotFoundError("interrupted output directory does not exist")
        design = read_json(output_dir / "experiment_design.json")
        if design.get("experiment_id") != EXPERIMENT_ID:
            raise RuntimeError("interrupted output experiment identity changed")
    else:
        output_dir = _safe_new_output(output_dir)
    started = time.perf_counter()
    write_json(output_dir / "experiment_design.json", experiment_design(frozen_dir))
    write_json(output_dir / "tmu_binary_api_audit.json", tmu_binary_api_audit())
    before = (
        read_json(output_dir / "protected_directories_before.json")
        if resume
        else protected_manifests()
    )
    write_json(output_dir / "protected_directories_before.json", before)
    reused_before = completed_seed_manifests(output_dir) if resume else {}

    tests = run_test_gate(output_dir)
    data = validate_data_contract(frozen_dir)
    write_json(output_dir / "data_contract.json", data)
    if not data["passed"]:
        raise RuntimeError("frozen data parity gate failed")
    baseline = verify_multiclass_references(frozen_dir=frozen_dir)
    write_json(output_dir / "baseline_parity.json", baseline)
    if not baseline["passed"]:
        raise RuntimeError("frozen multiclass parity gate failed")
    if resume and (output_dir / "rng_reproducibility.json").is_file():
        rng = read_json(output_dir / "rng_reproducibility.json")
    else:
        rng = run_rng_preflight(output_dir / "rng_preflight", frozen_dir)
    if not rng["passed"]:
        raise RuntimeError("independent-process RNG gate failed")

    condition_summaries = {}
    for condition in CONDITIONS:
        condition_summaries[condition["condition_id"]] = run_condition(
            output_dir / condition["condition_id"],
            condition,
            frozen_dir,
            resume=resume,
        )
    reused_after = {
        key: file_records(output_dir / key) for key in reused_before
    }
    resume_audit = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "resumed": resume,
        "reused_seed_count": len(reused_before),
        "reused_seed_files_unchanged": reused_before == reused_after,
        "reused_seeds": sorted(reused_before),
        "before": reused_before,
        "after": reused_after,
        "passed": not resume or reused_before == reused_after,
    }
    write_json(output_dir / "resume_audit.json", resume_audit)
    if not resume_audit["passed"]:
        raise RuntimeError("a reused seed scientific artifact changed")
    completeness = completeness_gate(output_dir)
    if not completeness["passed"]:
        raise RuntimeError("six-condition completeness or model reload gate failed")

    long_rows = build_objective_long_rows(output_dir)
    summary_rows = summarize_long_rows(long_rows)
    if any(row["n_seeds"] != len(MODEL_SEEDS) for row in summary_rows):
        raise RuntimeError("root objective summary does not cover all five seeds")
    write_csv(output_dir / "objective_long.csv", long_rows)
    write_csv(output_dir / "objective_summary.csv", summary_rows)

    paired_rows = build_paired_rows(output_dir, long_rows)
    write_csv(output_dir / "paired_comparison.csv", paired_rows)
    write_seed_paired_rows(output_dir, paired_rows)
    route_rows = aggregate_group_pairs(paired_rows, "route")
    device_rows = aggregate_group_pairs(paired_rows, "device")
    overall_rows = aggregate_group_pairs(paired_rows, "overall")
    write_csv(output_dir / "route_comparison.csv", route_rows)
    write_csv(output_dir / "per_device_comparison.csv", device_rows)
    write_csv(output_dir / "overall_mechanism_comparison.csv", overall_rows)
    paired_group_summary = summarize_paired_seed_rows(
        route_rows + device_rows + overall_rows
    )
    paired_metric_summary = summarize_paired_metric_rows(paired_rows)
    write_csv(output_dir / "paired_metric_summary.csv", paired_metric_summary)
    write_json(
        output_dir / "paired_summary.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            "group_seed_summary": paired_group_summary,
            "seed_metric_summary": paired_metric_summary,
            "inference_unit": "five paired root seeds",
            "counterfactual_groups_are_not_treated_as_independent_seeds": True,
            "hierarchical_bootstrap": "not run; descriptive paired results retained",
        },
    )

    cross_talk_paired = build_cross_talk_paired_rows(output_dir)
    cross_talk_summary = summarize_cross_talk_pairs(cross_talk_paired)
    write_csv(output_dir / "cross_talk_paired_rows.csv", cross_talk_paired)
    write_csv(output_dir / "cross_talk_paired_summary.csv", cross_talk_summary)
    secondary = build_secondary_detection_comparison(output_dir)
    secondary_summary = summarize_secondary_detection(secondary)
    write_csv(output_dir / "secondary_detection_comparison.csv", secondary)
    write_csv(output_dir / "secondary_detection_summary.csv", secondary_summary)
    detector_rows = detector_learning_rows(output_dir)
    write_csv(output_dir / "detector_learning_summary.csv", detector_rows)

    write_csv(
        output_dir / "prediction_method_summary.csv",
        [row for row in summary_rows if row["level"] == "method"],
    )
    write_csv(
        output_dir / "per_device_prediction_summary.csv",
        [row for row in summary_rows if row["level"] == "method_device"],
    )
    write_csv(
        output_dir / "per_k_prediction_summary.csv",
        [row for row in summary_rows if row["level"] == "method_per_k"],
    )
    write_csv(
        output_dir / "per_active_set_prediction_summary.csv",
        [row for row in summary_rows if row["level"] == "method_per_active_set"],
    )
    write_csv(
        output_dir / "k0_predicted_k_distribution.csv",
        [row for row in summary_rows if row["level"] == "method_k0_predicted_k"],
    )
    write_csv(output_dir / "condition_matrix.csv", list(CONDITIONS))

    after = protected_manifests()
    unchanged = protected_unchanged(before, after)
    write_json(output_dir / "protected_directories_after.json", after)
    write_json(output_dir / "protected_directories_unchanged.json", unchanged)
    if not unchanged["passed"]:
        raise RuntimeError("a protected baseline/result directory changed")

    route_summary = _aggregate_route_rows(route_rows + device_rows + overall_rows)
    verdict = scientific_verdict(output_dir, summary_rows, paired_group_summary)
    verdict["secondary_detection_summary"] = secondary_summary
    write_json(output_dir / "scientific_verdict.json", verdict)
    gates = {
        "tests": tests,
        "data": data,
        "baseline": baseline,
        "rng": rng,
        "completeness": completeness,
        "protected": unchanged,
    }
    make_plots(output_dir, summary_rows)
    generate_final_report(
        output_dir,
        summary_rows,
        route_summary,
        detector_rows,
        secondary_summary,
        verdict,
        gates,
        condition_summaries,
    )
    code_snapshot = save_code_snapshot(output_dir)
    state = git_state()
    write_json(output_dir / "git_state.json", state)
    objective = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "gates": gates,
        "conditions": [
            {
                **CONDITION_BY_ID[condition_id],
                "total_runtime_seconds": summary["total_runtime_seconds"],
                "summary_rows": summary["summary_rows"],
            }
            for condition_id, summary in condition_summaries.items()
        ],
        "objective_summary_rows": summary_rows,
        "paired_group_summary": paired_group_summary,
        "paired_metric_summary": paired_metric_summary,
        "scientific_verdict": verdict,
        "reproducibility": {
            "command": "uv run python -B run_tmu_objective_ablation.py",
            "output_dir": str(output_dir),
            "archive_dir": str(Path(archive_dir).resolve()),
            "code_snapshot_file_count": code_snapshot["file_count"],
            "no_commit_push_or_pr": True,
        },
    }
    write_json(output_dir / "objective_summary.json", objective)
    complete = {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "conditions": [item["condition_id"] for item in CONDITIONS],
        "model_root_seeds": list(MODEL_SEEDS),
        "six_conditions_five_seeds_complete": True,
        "all_models_reload_equal": True,
        "old_directories_unchanged": True,
        "tests_passed": True,
        "data_parity_passed": True,
        "multiclass_parity_passed": True,
        "rng_reproducibility_passed": True,
        "total_wall_runtime_seconds": time.perf_counter() - started,
        "forbidden_experiments_run": [],
        "round3b_executed": False,
        "resumed_after_terminal_interruption": resume,
        "reused_seed_scientific_files_unchanged": resume_audit["passed"],
        "passed": True,
    }
    write_json(output_dir / "run_complete.json", complete)

    verification_out = output_dir.parent / f"{output_dir.name}_independent_verification.json"
    verification = subprocess.run(
        [
            sys.executable,
            "-B",
            str(PROJECT_ROOT / "scripts" / "verify_round3a_results.py"),
            "--results-dir",
            str(output_dir),
            "--output-json",
            str(verification_out),
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if verification.returncode != 0:
        raise RuntimeError(
            f"independent artifact verification failed\n{verification.stdout}\n{verification.stderr}"
        )
    shutil.move(str(verification_out), output_dir / "independent_verification.json")
    archive = archive_results(output_dir, archive_dir)
    return {
        "output_dir": str(output_dir),
        "archive_dir": str(Path(archive_dir).resolve()),
        "verdict": verdict,
        "tests_run": tests["tests_run"],
        "archive_payload_file_count": archive["payload_file_count"],
        "runtime_seconds": complete["total_wall_runtime_seconds"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=EXPERIMENT_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN_ARCHIVE)
    parser.add_argument("--detector-worker", action="store_true")
    parser.add_argument("--resume-interrupted", action="store_true")
    parser.add_argument("--condition-id", choices=tuple(CONDITION_BY_ID))
    parser.add_argument("--root-seed", type=int)
    parser.add_argument("--device", choices=CLASS_NAMES)
    args = parser.parse_args()
    if args.detector_worker:
        if args.condition_id is None or args.root_seed is None or args.device is None:
            parser.error("detector worker needs condition-id, root-seed and device")
        result = run_detector_worker(
            args.output_dir,
            args.condition_id,
            args.root_seed,
            args.device,
            args.frozen_dir,
        )
    else:
        result = run_round3a(
            args.output_dir,
            args.archive_dir,
            args.frozen_dir,
            resume=args.resume_interrupted,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
