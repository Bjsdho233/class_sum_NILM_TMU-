"""阈值校准和多标签评估。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import CLASS_NAMES, CLASS_TO_ID, DYNAMIC_DELTA, DYNAMIC_TAU, ID_TO_CLASS


METHOD_NAMES = (
    "argmax_one_hot",
    "fixed_per_class",
    "dynamic_mvp",
    "always_off",
    "always_on",
)


def argmax_one_hot(class_sums: np.ndarray) -> np.ndarray:
    class_sums = np.asarray(class_sums)
    if class_sums.ndim != 2 or class_sums.shape[1] != len(CLASS_NAMES):
        raise ValueError("class_sums must have shape (N, 3)")
    prediction = np.zeros(class_sums.shape, dtype=np.uint32)
    prediction[np.arange(len(class_sums)), np.argmax(class_sums, axis=1)] = 1
    return prediction


def _binary_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    tp = int(np.sum(truth & prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else 2.0 * tp / denominator


def calibrate_fixed(validation_sums: np.ndarray, validation_labels: np.ndarray) -> dict:
    """在 validation 上选择逐类整数阈值。"""

    validation_sums = np.asarray(validation_sums, dtype=np.int32)
    validation_labels = np.asarray(validation_labels, dtype=np.uint32)
    if validation_sums.shape != validation_labels.shape:
        raise ValueError("validation sums and labels must have the same shape")
    thresholds = []
    for class_id in range(len(CLASS_NAMES)):
        scores = validation_sums[:, class_id]
        candidates = range(int(scores.min()), int(scores.max()) + 2)
        threshold = max(
            candidates,
            key=lambda value: (
                _binary_f1(validation_labels[:, class_id], scores >= value),
                value,
            ),
        )
        thresholds.append(int(threshold))
    return {"thresholds": thresholds, "comparison": ">="}


def apply_fixed(class_sums: np.ndarray, calibration: dict) -> np.ndarray:
    thresholds = np.asarray(calibration["thresholds"], dtype=np.int32)
    if thresholds.shape != (len(CLASS_NAMES),):
        raise ValueError("fixed calibration must have one threshold per class")
    return (np.asarray(class_sums) >= thresholds).astype(np.uint32)


def _dynamic_z(class_sums: np.ndarray, calibration: dict) -> np.ndarray:
    median = np.asarray(calibration["absent_median"], dtype=np.float64)
    denominator = np.asarray(calibration["denominator"], dtype=np.float64)
    return (np.asarray(class_sums, dtype=np.float64) - median) / denominator


def apply_dynamic(class_sums: np.ndarray, calibration: dict) -> np.ndarray:
    z_score = _dynamic_z(class_sums, calibration)
    row_threshold = np.maximum(
        float(calibration["tau"]), z_score.max(axis=1) - float(calibration["delta"])
    )
    return (z_score >= row_threshold[:, None]).astype(np.uint32)


def calibrate_dynamic(validation_sums: np.ndarray, validation_labels: np.ndarray) -> dict:
    """在 validation 上选择源项目的动态阈值参数。"""

    validation_sums = np.asarray(validation_sums, dtype=np.int32)
    validation_labels = np.asarray(validation_labels, dtype=np.uint32)
    if validation_sums.shape != validation_labels.shape:
        raise ValueError("validation sums and labels must have the same shape")
    if not np.any(validation_labels.sum(axis=1) == 0):
        raise ValueError("dynamic calibration needs validation k=0 samples")
    absent_median = []
    absent_mad = []
    for class_id in range(len(CLASS_NAMES)):
        absent = validation_sums[validation_labels[:, class_id] == 0, class_id].astype(
            np.float64
        )
        if len(absent) == 0:
            raise ValueError("dynamic calibration needs absent samples for every class")
        median = float(np.median(absent))
        absent_median.append(median)
        absent_mad.append(float(np.median(np.abs(absent - median))))
    base = {
        "formula_name": "project_mvp_absent_mad_relative_margin",
        "absent_median": absent_median,
        "absent_mad": absent_mad,
        "denominator": [value + 1.0 for value in absent_mad],
    }
    best: tuple | None = None
    for tau in DYNAMIC_TAU:
        for delta in DYNAMIC_DELTA:
            candidate = {**base, "tau": tau, "delta": delta}
            prediction = apply_dynamic(validation_sums, candidate)
            metrics = multilabel_metrics(validation_labels, prediction, validation_sums)
            key = (
                metrics["macro_f1"],
                metrics["exact_match"],
                -metrics["k0_fpr"],
                -delta,
                tau,
            )
            if best is None or key > best[0]:
                best = (key, candidate)
    assert best is not None
    result = best[1]
    result["tau_candidates"] = list(DYNAMIC_TAU)
    result["delta_candidates"] = list(DYNAMIC_DELTA)
    result["comparison"] = "Z_c >= max(tau, max_j(Z_j) - delta)"
    return result


def calibrate_thresholds(validation_sums: np.ndarray, validation_labels: np.ndarray) -> dict:
    """统一执行 validation 阈值校准。"""

    return {
        "selected_on": "validation only (overlap k=0/1/2/3 labels)",
        "clauses_training_scope": "isolated train only; validation labels never update clauses",
        "class_mapping": CLASS_TO_ID,
        "fixed_per_class": calibrate_fixed(validation_sums, validation_labels),
        "dynamic_mvp": calibrate_dynamic(validation_sums, validation_labels),
    }


def apply_methods(class_sums: np.ndarray, labels: np.ndarray, calibration: dict) -> dict:
    labels = np.asarray(labels, dtype=np.uint32)
    methods = {
        "argmax_one_hot": argmax_one_hot(class_sums),
        "fixed_per_class": apply_fixed(class_sums, calibration["fixed_per_class"]),
        "dynamic_mvp": apply_dynamic(class_sums, calibration["dynamic_mvp"]),
        "always_off": np.zeros_like(labels, dtype=np.uint32),
        "always_on": np.ones_like(labels, dtype=np.uint32),
    }
    if tuple(methods) != METHOD_NAMES:
        raise RuntimeError("method order/coverage changed")
    return methods


def _precision_recall_f1(truth: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    tp = int(np.sum(truth & prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _active_set_name(row: np.ndarray) -> str:
    names = [name for name, active in zip(CLASS_NAMES, row) if active]
    return "+".join(names) if names else "none"


def multilabel_metrics(
    labels: np.ndarray, prediction: np.ndarray, class_sums: np.ndarray
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.uint32)
    prediction = np.asarray(prediction, dtype=np.uint32)
    class_sums = np.asarray(class_sums)
    if labels.shape != prediction.shape or labels.shape != class_sums.shape:
        raise ValueError("labels, prediction and class_sums must have the same shape")
    per_device = {}
    class_precision = []
    class_recall = []
    class_f1 = []
    for class_id, name in enumerate(CLASS_NAMES):
        precision, recall, f1 = _precision_recall_f1(
            labels[:, class_id], prediction[:, class_id]
        )
        absent = labels[:, class_id] == 0
        per_device[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "inactive_response_rate": float(prediction[absent, class_id].mean())
            if absent.any()
            else None,
        }
        class_precision.append(precision)
        class_recall.append(recall)
        class_f1.append(f1)
    micro_precision, micro_recall, micro_f1 = _precision_recall_f1(labels, prediction)
    true_k = labels.sum(axis=1).astype(np.int64)
    predicted_k = prediction.sum(axis=1).astype(np.int64)
    exact_rows = np.all(labels == prediction, axis=1)
    isolated = true_k == 1
    k0 = true_k == 0
    isolated_argmax = (
        float(
            np.mean(
                np.argmax(class_sums[isolated], axis=1)
                == np.argmax(labels[isolated], axis=1)
            )
        )
        if isolated.any()
        else None
    )
    per_k = {}
    simultaneous = {}
    for k in range(4):
        selected = true_k == k
        if not selected.any():
            per_k[str(k)] = {
                "n": 0,
                "exact_match": None,
                "precision": None,
                "recall": None,
            }
            continue
        precision, recall, f1 = _precision_recall_f1(labels[selected], prediction[selected])
        per_k[str(k)] = {
            "n": int(selected.sum()),
            "exact_match": float(exact_rows[selected].mean()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "concurrency_accuracy": float(
                np.mean(true_k[selected] == predicted_k[selected])
            ),
            "predicted_k_mae": float(
                np.mean(np.abs(true_k[selected] - predicted_k[selected]))
            ),
        }
        if k in (2, 3):
            all_true = np.all(
                (prediction[selected] & labels[selected]) == labels[selected], axis=1
            )
            simultaneous[str(k)] = float(all_true.mean())
    per_active_set = {}
    for bits in range(1 << len(CLASS_NAMES)):
        row = np.asarray(
            [(bits >> i) & 1 for i in range(len(CLASS_NAMES))], dtype=np.uint32
        )
        selected = np.all(labels == row, axis=1)
        precision, recall, f1 = (
            _precision_recall_f1(labels[selected], prediction[selected])
            if selected.any()
            else (None, None, None)
        )
        per_active_set[_active_set_name(row)] = {
            "n": int(selected.sum()),
            "exact_match": float(exact_rows[selected].mean()) if selected.any() else None,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "concurrency_accuracy": float(
                np.mean(true_k[selected] == predicted_k[selected])
            )
            if selected.any()
            else None,
            "predicted_k_mae": float(
                np.mean(np.abs(true_k[selected] - predicted_k[selected]))
            )
            if selected.any()
            else None,
        }
    return {
        "isolated_k1_argmax_accuracy": isolated_argmax,
        "per_device": per_device,
        "macro_precision": float(np.mean(class_precision)),
        "macro_recall": float(np.mean(class_recall)),
        "macro_f1": float(np.mean(class_f1)),
        "micro_f1": micro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "exact_match": float(exact_rows.mean()),
        "concurrency_accuracy": float(np.mean(true_k == predicted_k)),
        "predicted_k_mae": float(np.mean(np.abs(true_k - predicted_k))),
        "k0_fpr": float(np.mean(predicted_k[k0] > 0)) if k0.any() else None,
        "per_k": per_k,
        "per_k_averaging": "micro over the three appliance labels within each k",
        "zero_division": 0,
        "per_active_set": per_active_set,
        "simultaneous_true_class_crossing": simultaneous,
    }


def _auroc(present: np.ndarray, absent: np.ndarray) -> float | None:
    present = np.asarray(present, dtype=np.float64)
    absent = np.asarray(absent, dtype=np.float64)
    if len(present) == 0 or len(absent) == 0:
        return None
    comparison = present[:, None] - absent[None, :]
    return float(np.mean(comparison > 0) + 0.5 * np.mean(comparison == 0))


def _distribution(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def class_sum_statistics(class_sums: np.ndarray, labels: np.ndarray) -> dict:
    class_sums = np.asarray(class_sums)
    labels = np.asarray(labels, dtype=np.uint32)
    result = {}
    true_k = labels.sum(axis=1)
    for class_id, name in enumerate(CLASS_NAMES):
        present = class_sums[labels[:, class_id] == 1, class_id]
        absent = class_sums[labels[:, class_id] == 0, class_id]
        by_k = {}
        for k in (1, 2):
            selected = true_k == k
            by_k[str(k)] = _auroc(
                class_sums[selected & (labels[:, class_id] == 1), class_id],
                class_sums[selected & (labels[:, class_id] == 0), class_id],
            )
        result[name] = {
            "present": _distribution(present),
            "absent": _distribution(absent),
            "present_vs_absent_auroc": _auroc(present, absent),
            "present_vs_absent_auroc_by_k": by_k,
            "raw_score_range": {
                "min": int(class_sums[:, class_id].min()),
                "max": int(class_sums[:, class_id].max()),
            },
        }
    return result


def raw_class_sum_rows(
    dataset: dict, prediction: np.ndarray, class_sums: np.ndarray, number_of_clauses: int
) -> list[dict]:
    if not (
        len(dataset["info"]) == len(prediction) == len(class_sums)
    ):
        raise ValueError("raw row metadata, predictions, and class sums must be aligned")
    rows = []
    for info, argmax_class, sums in zip(dataset["info"], prediction, class_sums):
        row = {
            "split": info["split"],
            "counterfactual_group_id": info["counterfactual_group_id"],
            "variant": info["variant"],
            "focus_appliance": info["focus_appliance"],
            "overlap_appliance": info["overlap_appliance"],
            "true_active_set": "+".join(info["active_set"]) or "none",
            "true_k": info["k"],
            "S_fridge_raw": int(sums[0]),
            "S_microwave_raw": int(sums[1]),
            "S_dishwasher_raw": int(sums[2]),
            "argmax_class": ID_TO_CLASS[int(argmax_class)],
        }
        for class_id, name in enumerate(CLASS_NAMES):
            row[f"S_{name}_normalized_by_number_of_clauses"] = float(
                sums[class_id] / number_of_clauses
            )
        rows.append(row)
    return rows


def counterfactual_delta_rows(datasets: dict, sums_by_split: dict) -> list[dict]:
    rows = []
    for split in ("validation", "test"):
        if len(datasets[split]["info"]) != len(sums_by_split[split]):
            raise ValueError("counterfactual metadata and class sums must be aligned")
        grouped: dict[str, list] = {}
        for info, sums in zip(datasets[split]["info"], sums_by_split[split]):
            grouped.setdefault(info["counterfactual_group_id"], []).append((info, sums))
        for group_id, members in grouped.items():
            by_variant = {info["variant"]: (info, sums) for info, sums in members}
            if len(members) != 4 or set(by_variant) != {
                "background",
                "isolated",
                "pair",
                "triple",
            }:
                raise ValueError("counterfactual group must contain exactly four variants")
            focus = by_variant["isolated"][0]["focus_appliance"]
            partner = by_variant["isolated"][0]["overlap_appliance"]
            if focus == partner or focus not in CLASS_TO_ID or partner not in CLASS_TO_ID:
                raise ValueError("counterfactual route is invalid")
            for info, _ in by_variant.values():
                if info["focus_appliance"] != focus or info["overlap_appliance"] != partner:
                    raise ValueError("counterfactual route changed inside a group")
            third = next(name for name in CLASS_NAMES if name not in (focus, partner))
            expected_sets = {
                "background": set(),
                "isolated": {focus},
                "pair": {focus, partner},
                "triple": set(CLASS_NAMES),
            }
            for variant, (info, _) in by_variant.items():
                if set(info["active_set"]) != expected_sets[variant]:
                    raise ValueError("counterfactual active-set nesting is invalid")
            focus_id = CLASS_TO_ID[focus]
            partner_id = CLASS_TO_ID[partner]
            third_id = CLASS_TO_ID[third]
            background = by_variant["background"][1]
            isolated = by_variant["isolated"][1]
            pair = by_variant["pair"][1]
            triple = by_variant["triple"][1]
            e_iso = int(isolated[focus_id] - background[focus_id])
            e_pair = int(pair[focus_id] - background[focus_id])
            e_triple = int(triple[focus_id] - background[focus_id])
            partner_delta = int(pair[partner_id] - isolated[partner_id])
            third_delta = int(triple[third_id] - pair[third_id])
            pair_ids = [CLASS_TO_ID[name] for name in by_variant["pair"][0]["active_set"]]
            triple_ids = [
                CLASS_TO_ID[name] for name in by_variant["triple"][0]["active_set"]
            ]
            pair_strict = all(pair[class_id] - background[class_id] > 0 for class_id in pair_ids)
            triple_strict = all(
                triple[class_id] - background[class_id] > 0 for class_id in triple_ids
            )
            rows.append(
                {
                    "split": split,
                    "counterfactual_group_id": group_id,
                    "focus_appliance": focus,
                    "overlap_appliance": partner,
                    "third_appliance": third,
                    "E_iso": e_iso,
                    "E_pair": e_pair,
                    "E_triple": e_triple,
                    "focus_pair_minus_iso": int(pair[focus_id] - isolated[focus_id]),
                    "focus_triple_minus_iso": int(triple[focus_id] - isolated[focus_id]),
                    "pair_retention_ratio": math.nan if e_iso == 0 else e_pair / e_iso,
                    "triple_retention_ratio": math.nan if e_iso == 0 else e_triple / e_iso,
                    "partner_pair_minus_iso": partner_delta,
                    "third_triple_minus_pair": third_delta,
                    "E_pair_positive": int(e_pair > 0),
                    "E_triple_positive": int(e_triple > 0),
                    "partner_delta_positive": int(partner_delta > 0),
                    "third_delta_positive": int(third_delta > 0),
                    "pair_strict_all_positive": int(pair_strict),
                    "triple_strict_all_positive": int(triple_strict),
                }
            )
    return rows


def _delta_summary(rows: list[dict]) -> dict:
    fields = (
        "E_iso",
        "E_pair",
        "E_triple",
        "focus_pair_minus_iso",
        "focus_triple_minus_iso",
        "pair_retention_ratio",
        "triple_retention_ratio",
        "partner_pair_minus_iso",
        "third_triple_minus_pair",
        "E_pair_positive",
        "E_triple_positive",
        "partner_delta_positive",
        "third_delta_positive",
        "pair_strict_all_positive",
        "triple_strict_all_positive",
    )
    result = {"n_groups": len(rows)}
    for field in fields:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        result[field] = {
            "mean": float(values.mean()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "n_valid": int(len(values)),
            "n_nan": int(len(rows) - len(values)),
        }
    return result


def summarize_counterfactual(rows: list[dict], split: str) -> dict:
    selected_rows = [row for row in rows if row["split"] == split]
    by_focus = {
        name: _delta_summary(
            [row for row in selected_rows if row["focus_appliance"] == name]
        )
        for name in CLASS_NAMES
    }
    routes = sorted(
        {(row["focus_appliance"], row["overlap_appliance"]) for row in selected_rows}
    )
    by_route = {
        f"{focus}->{partner}": _delta_summary(
            [
                row
                for row in selected_rows
                if row["focus_appliance"] == focus
                and row["overlap_appliance"] == partner
            ]
        )
        for focus, partner in routes
    }
    return {"overall": _delta_summary(selected_rows), "by_focus": by_focus, "by_route": by_route}


def split_metrics(
    split: str,
    dataset: dict,
    class_sums: np.ndarray,
    methods: dict[str, np.ndarray],
    delta_rows: list[dict],
) -> dict:
    return {
        "split": split,
        "n_samples": len(dataset["labels"]),
        "raw_class_sums": class_sum_statistics(class_sums, dataset["labels"]),
        "counterfactual": summarize_counterfactual(delta_rows, split),
        "methods": {
            name: multilabel_metrics(dataset["labels"], prediction, class_sums)
            for name, prediction in methods.items()
        },
    }
