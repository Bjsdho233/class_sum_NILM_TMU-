"""Han 与 TMU 共用的数据处理。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from simulator import APPLIANCES, generate_eval_traces, generate_train_traces

from .config import CLASS_NAMES, CLASS_TO_ID, validate_config


PARITY_ARRAYS = (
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
)

ENCODINGS = (
    "binary4_reference",
    "thermometer4_feature_matched",
    "thermometer15_level_matched",
)

ENCODING_BITS = {
    "binary4_reference": 4,
    "thermometer4_feature_matched": 4,
    "thermometer15_level_matched": 15,
}


def encoding_audit(encoding: str, n_time_features: int = 60) -> dict[str, Any]:
    """返回编码定义。"""

    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding: {encoding}")
    common = {
        "name": encoding,
        "cdf": "source erf approximation after train-only z-score",
        "flatten_order": "time-major, all bits of each time feature together",
        "dtype": "uint32",
        "train_only_statistics": True,
        "bits_per_time_feature": ENCODING_BITS[encoding],
        "feature_count": n_time_features * ENCODING_BITS[encoding],
    }
    if encoding == "thermometer4_feature_matched":
        common.update(
            {
                "quantization": "q5 = clip(floor(cdf * 5), 0, 4)",
                "quantization_boundaries": [0.2, 0.4, 0.6, 0.8],
                "bit_order": "q5 >= 1 through q5 >= 4",
            }
        )
    else:
        common.update(
            {
                "quantization": "q16 = Python round(cdf * 15), ties-to-even",
                "quantization_boundaries": [
                    (level + 0.5) / 15 for level in range(15)
                ],
                "boundary_rule": "ties-to-even",
                "bit_order": (
                    "most-significant to least-significant"
                    if encoding == "binary4_reference"
                    else "q16 >= 1 through q16 >= 15"
                ),
            }
        )
    return common


def extract_aggregate_window(trace: dict, window: dict) -> tuple[np.ndarray, int, int]:
    """截取 aggregate 的固定窗口。"""

    raw_samples = int(window["raw_samples"])
    anchor = int(trace["metadata"]["anchor_index"])
    start = anchor - raw_samples // 2
    end = start + raw_samples
    aggregate = np.asarray(trace["aggregate_power_w"], dtype=np.float64)
    if start < 0 or end > len(aggregate):
        raise ValueError("fixed window exceeds trace bounds")
    return aggregate[start:end], start, end


def _pool_window(raw_window: np.ndarray, n_time_features: int) -> np.ndarray:
    samples_per_bin = len(raw_window) // n_time_features
    return raw_window.reshape(n_time_features, samples_per_bin).mean(axis=1)


def pool_trace(trace: dict, window: dict) -> tuple[np.ndarray, int, int]:
    """只读取 aggregate_power_w 并连续均值池化。"""

    raw_samples = int(window["raw_samples"])
    n_time_features = int(window["n_time_features"])
    if raw_samples % n_time_features:
        raise ValueError("raw_samples must be divisible by n_time_features")
    raw_window, start, end = extract_aggregate_window(trace, window)
    pooled = _pool_window(raw_window, n_time_features)
    return pooled, start, end


def trace_label(trace: dict) -> np.ndarray:
    """读取锚点处的设备开关标签。"""

    metadata = trace["metadata"]
    anchor = int(metadata["anchor_index"])
    mask = np.asarray(trace["electrical_active_mask"], dtype=bool)[anchor]
    if mask.shape != (len(CLASS_NAMES),):
        raise ValueError("electrical mask has an unexpected shape")
    active_set = tuple(name for name, active in zip(CLASS_NAMES, mask) if active)
    if active_set != tuple(metadata["active_set"]):
        raise ValueError("metadata active_set does not match electrical mask")
    return mask.astype(np.uint32)


def build_dataset(traces: list[dict], window: dict, *, require_isolated: bool = False) -> dict:
    raw_windows: list[np.ndarray] = []
    continuous: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    info: list[dict[str, Any]] = []
    for trace in traces:
        raw_window, start, end = extract_aggregate_window(trace, window)
        pooled = _pool_window(raw_window, int(window["n_time_features"]))
        label = trace_label(trace)
        metadata = trace["metadata"]
        if require_isolated and (
            metadata["split"] != "train"
            or metadata["variant"] != "isolated"
            or int(label.sum()) != 1
        ):
            raise ValueError("TM training data must be isolated train traces")
        raw_windows.append(raw_window)
        continuous.append(pooled)
        labels.append(label)
        info.append(
            {
                "split": metadata["split"],
                "counterfactual_group_id": metadata["counterfactual_group_id"],
                "variant": metadata["variant"],
                "focus_appliance": metadata["focus_appliance"],
                "overlap_appliance": metadata["overlap_appliance"],
                "active_set": list(metadata["active_set"]),
                "k": int(label.sum()),
                "window_start": start,
                "window_end": end,
            }
        )
    if not continuous:
        raise ValueError("dataset is empty")
    continuous_array = np.asarray(continuous, dtype=np.float64)
    labels_array = np.asarray(labels, dtype=np.uint32)
    class_ids = np.full(len(labels_array), np.iinfo(np.uint32).max, dtype=np.uint32)
    isolated = labels_array.sum(axis=1) == 1
    class_ids[isolated] = np.argmax(labels_array[isolated], axis=1).astype(np.uint32)
    return {
        "raw_windows": np.asarray(raw_windows, dtype=np.float64),
        "continuous": continuous_array,
        "labels": labels_array,
        "class_ids": class_ids,
        "info": info,
    }


def fit_encoder(train_continuous: np.ndarray, n_bit: int = 4) -> dict:
    train_continuous = np.asarray(train_continuous, dtype=np.float64)
    if train_continuous.ndim != 2:
        raise ValueError("train_continuous must be two-dimensional")
    std = train_continuous.std(axis=0)
    std[std == 0.0] = 1.0
    return {
        "mean": train_continuous.mean(axis=0),
        "std": std,
        "n_bit": int(n_bit),
    }


def _source_erf(x: float) -> float:
    """与源 Booleanizer 相同的 erf 近似。"""

    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sign = 1 if x >= 0 else -1
    x = abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(
        -x * x
    )
    return sign * y


def _source_norm_cdf(x: float) -> float:
    z = x / math.sqrt(2)
    return 0.5 * (1 + _source_erf(z))


def transform_to_cdf(continuous: np.ndarray, encoder: dict) -> np.ndarray:
    """用训练集统计量转到 CDF 空间。"""

    continuous = np.asarray(continuous, dtype=np.float64)
    mean = np.asarray(encoder["mean"], dtype=np.float64)
    std = np.asarray(encoder["std"], dtype=np.float64)
    if continuous.ndim != 2 or continuous.shape[1] != len(mean) or mean.shape != std.shape:
        raise ValueError("continuous features and encoder shapes do not match")
    cdf = np.empty_like(continuous, dtype=np.float64)
    for row_index, row in enumerate(continuous):
        for column, raw_value in enumerate(row):
            standardized = (raw_value - mean[column]) / std[column]
            cdf[row_index, column] = _source_norm_cdf(standardized)
    return cdf


def quantize_q16(cdf: np.ndarray) -> np.ndarray:
    """按 Python round 量化到 0..15。"""

    cdf = np.asarray(cdf, dtype=np.float64)
    if not np.isfinite(cdf).all() or np.any((cdf < 0.0) | (cdf > 1.0)):
        raise ValueError("CDF values must be finite and between 0 and 1")
    flat = np.fromiter(
        (round(float(value) * 15) for value in cdf.flat),
        dtype=np.uint32,
        count=cdf.size,
    )
    return flat.reshape(cdf.shape)


def quantize_q5(cdf: np.ndarray) -> np.ndarray:
    """以 0.2 为间隔量化到 0..4。"""

    cdf = np.asarray(cdf, dtype=np.float64)
    if not np.isfinite(cdf).all() or np.any((cdf < 0.0) | (cdf > 1.0)):
        raise ValueError("CDF values must be finite and between 0 and 1")
    return np.clip(np.floor(cdf * 5), 0, 4).astype(np.uint32)


def binary4_bits(q16: np.ndarray) -> np.ndarray:
    """把 q16 展开为高位优先的 4-bit。"""

    q16 = np.asarray(q16)
    if not np.issubdtype(q16.dtype, np.integer) or np.any((q16 < 0) | (q16 > 15)):
        raise ValueError("q16 must contain integers from 0 to 15")
    shifts = np.asarray((3, 2, 1, 0), dtype=np.uint32)
    return ((q16.astype(np.uint32)[..., None] >> shifts) & 1).astype(np.uint32)


def thermometer_bits(levels: np.ndarray, n_levels: int) -> np.ndarray:
    """把等级展开为累积阈值位。"""

    levels = np.asarray(levels)
    if not np.issubdtype(levels.dtype, np.integer):
        raise ValueError("levels must be integers")
    if np.any((levels < 0) | (levels > n_levels)):
        raise ValueError(f"levels must be between 0 and {n_levels}")
    thresholds = np.arange(1, n_levels + 1, dtype=np.uint32)
    return (levels.astype(np.uint32)[..., None] >= thresholds).astype(np.uint32)


def encode_cdf(cdf: np.ndarray, encoding: str) -> np.ndarray:
    """量化并按时间位置展开。"""

    if encoding == "binary4_reference":
        bits = binary4_bits(quantize_q16(cdf))
    elif encoding == "thermometer4_feature_matched":
        bits = thermometer_bits(quantize_q5(cdf), 4)
    elif encoding == "thermometer15_level_matched":
        bits = thermometer_bits(quantize_q16(cdf), 15)
    else:
        raise ValueError(f"unknown encoding: {encoding}")
    encoded = bits.reshape(bits.shape[0], -1)
    return np.ascontiguousarray(encoded, dtype=np.uint32)


def transform_encoder(
    continuous: np.ndarray,
    encoder: dict,
    encoding: str = "binary4_reference",
) -> np.ndarray:
    """标准化、量化并编码。"""

    if int(encoder["n_bit"]) != 4:
        raise ValueError("the Phase 2 encoder uses four-bit quantization")
    cdf = transform_to_cdf(continuous, encoder)
    encoded = encode_cdf(cdf, encoding)
    expected = (len(cdf), cdf.shape[1] * ENCODING_BITS.get(encoding, 0))
    if (
        encoded.shape != expected
        or cdf.shape[1] != 60
        or not np.isin(encoded, (0, 1)).all()
    ):
        raise RuntimeError("Booleanization returned an invalid feature matrix")
    return encoded


def generate_traces(config: dict) -> dict[str, list[dict]]:
    simulator = config["simulator"]
    common = {
        "duration_seconds": simulator["duration_seconds"],
        "sample_period_seconds": simulator["sample_period_seconds"],
        "anchor_guard_seconds": simulator["anchor_guard_seconds"],
    }
    return {
        "train": generate_train_traces(
            n_per_class=int(simulator["train_n_per_class"]),
            seed=int(simulator["train_seed"]),
            **common,
        ),
        "validation": generate_eval_traces(
            "validation",
            groups_per_route=int(simulator["validation_groups_per_route"]),
            seed=int(simulator["validation_seed"]),
            high_power_pulse=simulator["high_power_pulse"],
            **common,
        ),
        "test": generate_eval_traces(
            "test",
            groups_per_route=int(simulator["test_groups_per_route"]),
            seed=int(simulator["test_seed"]),
            high_power_pulse=simulator["high_power_pulse"],
            **common,
        ),
    }


def prepare_data(
    traces_by_split: dict,
    config: dict,
    encoding: str = "binary4_reference",
) -> tuple[dict, dict]:
    validate_config(config, allow_test_overrides=True)
    datasets = {
        split: build_dataset(
            traces,
            config["window"],
            require_isolated=(split == "train"),
        )
        for split, traces in traces_by_split.items()
    }
    encoder = fit_encoder(
        datasets["train"]["continuous"], int(config["preprocessor"]["n_bit"])
    )
    for dataset in datasets.values():
        dataset["X"] = transform_encoder(dataset["continuous"], encoder, encoding)
    return datasets, encoder


def create_prepared_data(
    config: dict,
    encoding: str = "binary4_reference",
) -> tuple[dict, dict]:
    return prepare_data(generate_traces(config), config, encoding)


def snapshot_arrays(datasets: dict, encoder: dict) -> dict[str, np.ndarray]:
    arrays = {
        "X_train": np.ascontiguousarray(datasets["train"]["X"], dtype=np.uint32),
        "y_train": np.ascontiguousarray(datasets["train"]["class_ids"], dtype=np.uint32),
        "Y_train": np.ascontiguousarray(datasets["train"]["labels"], dtype=np.uint32),
        "X_validation": np.ascontiguousarray(datasets["validation"]["X"], dtype=np.uint32),
        "Y_validation": np.ascontiguousarray(datasets["validation"]["labels"], dtype=np.uint32),
        "X_test": np.ascontiguousarray(datasets["test"]["X"], dtype=np.uint32),
        "Y_test": np.ascontiguousarray(datasets["test"]["labels"], dtype=np.uint32),
        "train_continuous": np.asarray(datasets["train"]["continuous"], dtype=np.float64),
        "validation_continuous": np.asarray(
            datasets["validation"]["continuous"], dtype=np.float64
        ),
        "test_continuous": np.asarray(datasets["test"]["continuous"], dtype=np.float64),
        "encoder_mean": np.asarray(encoder["mean"], dtype=np.float64),
        "encoder_std": np.asarray(encoder["std"], dtype=np.float64),
        "encoder_n_bit": np.asarray(int(encoder["n_bit"]), dtype=np.int64),
        "class_names": np.asarray(CLASS_NAMES),
    }
    if all("raw_windows" in datasets[split] for split in ("train", "validation", "test")):
        for split in ("train", "validation", "test"):
            arrays[f"{split}_raw_windows"] = np.asarray(
                datasets[split]["raw_windows"], dtype=np.float64
            )
    return arrays


def metadata_rows(datasets: dict) -> dict[str, list[dict]]:
    return {split: dataset["info"] for split, dataset in datasets.items()}


def sha256_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def array_hashes(arrays: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    names = list(PARITY_ARRAYS)
    names.extend(
        name
        for name in (
            "train_raw_windows",
            "validation_raw_windows",
            "test_raw_windows",
        )
        if name in arrays
    )
    return {
        name: {
            "sha256": sha256_array(arrays[name]),
            "dtype": arrays[name].dtype.str,
            "shape": list(arrays[name].shape),
        }
        for name in names
    }


def write_json(path: Path, value: Any) -> None:
    def convert(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): convert(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(value) for value in item]
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, (np.integer, np.bool_)):
            return item.item()
        if isinstance(item, np.floating):
            item = float(item)
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(convert(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_shared_snapshot(
    output_dir: Path,
    datasets: dict,
    encoder: dict,
    config: dict,
    encoding: str = "binary4_reference",
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = snapshot_arrays(datasets, encoder)
    np.savez_compressed(output_dir / "shared_phase2_dataset.npz", **arrays)
    metadata = {
        "schema_version": 2,
        "encoding": encoding_audit(encoding),
        "class_mapping": CLASS_TO_ID,
        "class_names": list(CLASS_NAMES),
        "feature_source": "aggregate_power_w only",
        "label_semantics": "electrical_active_mask at anchor_index",
        "training_scope": "isolated k=1 train traces only",
        "config": config,
        "counts": {split: len(dataset["labels"]) for split, dataset in datasets.items()},
        "shapes": {
            split: {
                "raw_windows": list(dataset["raw_windows"].shape),
                "continuous": list(dataset["continuous"].shape),
                "boolean": list(dataset["X"].shape),
                "labels": list(dataset["labels"].shape),
            }
            for split, dataset in datasets.items()
        },
        "counterfactual_metadata": metadata_rows(datasets),
    }
    write_json(output_dir / "shared_phase2_metadata.json", metadata)
    return {"arrays": arrays, "metadata": metadata, "hashes": array_hashes(arrays)}


def load_shared_snapshot(output_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(output_dir / "shared_phase2_dataset.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = json.loads((output_dir / "shared_phase2_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("class_mapping") != CLASS_TO_ID:
        raise RuntimeError("snapshot class mapping is not the frozen mapping")
    expected_names = {
        "X_train",
        "y_train",
        "Y_train",
        "X_validation",
        "Y_validation",
        "X_test",
        "Y_test",
        "train_continuous",
        "validation_continuous",
        "test_continuous",
        "encoder_mean",
        "encoder_std",
        "encoder_n_bit",
        "class_names",
    }
    optional_names = {
        "train_raw_windows",
        "validation_raw_windows",
        "test_raw_windows",
    }
    if not expected_names.issubset(arrays) or set(arrays) - expected_names - optional_names:
        raise RuntimeError("snapshot arrays do not match the schema")
    raw_names = optional_names.intersection(arrays)
    if raw_names and raw_names != optional_names:
        raise RuntimeError("snapshot raw windows are incomplete")
    for split in ("train", "validation", "test"):
        count = int(metadata["counts"][split])
        X = arrays[f"X_{split}"]
        labels = arrays[f"Y_{split}"]
        continuous = arrays[f"{split}_continuous"]
        raw_windows = arrays.get(f"{split}_raw_windows")
        recorded_shape = metadata.get("shapes", {}).get(split, {}).get("boolean")
        feature_count = int(recorded_shape[1]) if recorded_shape else 240
        if (
            X.dtype != np.uint32
            or X.shape != (count, feature_count)
            or feature_count not in (240, 900)
            or not np.isin(X, (0, 1)).all()
        ):
            raise RuntimeError(f"snapshot X_{split} violates the TMU contract")
        if labels.dtype != np.uint32 or labels.shape != (count, len(CLASS_NAMES)):
            raise RuntimeError(f"snapshot Y_{split} violates the label contract")
        if continuous.dtype != np.float64 or continuous.shape != (count, 60):
            raise RuntimeError(f"snapshot {split}_continuous violates the pooling contract")
        if raw_windows is not None and (
            raw_windows.dtype != np.float64 or raw_windows.shape != (count, 300)
        ):
            raise RuntimeError(f"snapshot {split}_raw_windows violates the window contract")
        rows = metadata["counterfactual_metadata"][split]
        if len(rows) != count:
            raise RuntimeError(f"snapshot {split} metadata rows are misaligned")
        for row, label in zip(rows, labels):
            active = [name for name, value in zip(CLASS_NAMES, label) if value]
            if row["active_set"] != active or int(row["k"]) != int(label.sum()):
                raise RuntimeError(f"snapshot {split} metadata does not match labels")
    if arrays["y_train"].dtype != np.uint32 or arrays["y_train"].shape != (
        metadata["counts"]["train"],
    ):
        raise RuntimeError("snapshot y_train violates the TMU class-label contract")
    if not np.all(arrays["Y_train"].sum(axis=1) == 1) or not np.array_equal(
        arrays["y_train"], np.argmax(arrays["Y_train"], axis=1).astype(np.uint32)
    ):
        raise RuntimeError("snapshot train labels are not isolated class ids")
    if arrays["encoder_mean"].dtype != np.float64 or arrays["encoder_mean"].shape != (60,):
        raise RuntimeError("snapshot encoder mean is invalid")
    if arrays["encoder_std"].dtype != np.float64 or arrays["encoder_std"].shape != (60,):
        raise RuntimeError("snapshot encoder std is invalid")
    if int(arrays["encoder_n_bit"]) != 4 or tuple(arrays["class_names"].tolist()) != CLASS_NAMES:
        raise RuntimeError("snapshot encoder/class metadata is invalid")
    hashes_path = output_dir / "data_hashes.json"
    if hashes_path.is_file():
        recorded = json.loads(hashes_path.read_text(encoding="utf-8"))["target_hashes"]
        current = array_hashes(arrays)
        if recorded != current:
            raise RuntimeError("snapshot array hashes do not match data_hashes.json")
    return arrays, metadata


def datasets_from_snapshot(arrays: dict, metadata: dict) -> dict:
    result = {}
    for split in ("train", "validation", "test"):
        result[split] = {
            "continuous": arrays[f"{split}_continuous"],
            "X": arrays[f"X_{split}"],
            "labels": arrays[f"Y_{split}"],
            "class_ids": arrays["y_train"] if split == "train" else np.full(
                len(arrays[f"Y_{split}"]), np.iinfo(np.uint32).max, dtype=np.uint32
            ),
            "info": metadata["counterfactual_metadata"][split],
        }
        raw_name = f"{split}_raw_windows"
        if raw_name in arrays:
            result[split]["raw_windows"] = arrays[raw_name]
    return result


def verify_source_reference(
    target_arrays: dict[str, np.ndarray], reference_path: Path
) -> dict[str, Any]:
    with np.load(reference_path, allow_pickle=False) as archive:
        reference = {name: archive[name] for name in archive.files}
    report: dict[str, Any] = {"all_arrays_equal": True, "arrays": {}}
    for name in PARITY_ARRAYS:
        left = np.asarray(target_arrays[name])
        right = np.asarray(reference[name])
        equal = bool(
            left.dtype == right.dtype
            and left.shape == right.shape
            and np.array_equal(left, right)
        )
        entry: dict[str, Any] = {
            "equal": equal,
            "target_hash": sha256_array(left),
            "reference_hash": sha256_array(right),
            "target_dtype": left.dtype.str,
            "reference_dtype": right.dtype.str,
            "target_shape": list(left.shape),
            "reference_shape": list(right.shape),
        }
        if not equal and left.shape == right.shape and np.issubdtype(left.dtype, np.number):
            difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
            different_cells = int(np.count_nonzero(left != right))
            entry["different_cells"] = different_cells
            entry["max_abs_difference"] = float(difference.max())
            if different_cells:
                entry["first_different_index"] = list(np.argwhere(left != right)[0])
            else:
                entry["mismatch_reason"] = "dtype differs although numeric cells are equal"
        report["arrays"][name] = entry
        report["all_arrays_equal"] = report["all_arrays_equal"] and equal
    if not report["all_arrays_equal"]:
        raise RuntimeError("source reference parity failed; formal TMU training is forbidden")
    return report
