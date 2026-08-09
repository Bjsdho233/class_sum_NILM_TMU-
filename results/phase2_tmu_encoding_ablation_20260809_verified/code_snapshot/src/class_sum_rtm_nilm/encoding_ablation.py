"""TMU encoding-only 消融。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import tmu

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import CLASS_NAMES, CLASS_TO_ID, MODEL_SEEDS, make_config
from .data import (
    ENCODINGS,
    ENCODING_BITS,
    create_prepared_data,
    sha256_array,
    transform_encoder,
    write_json,
)
from .experiment import run_single_seed, summarize_seeds
from .metrics import METHOD_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE_DIR = PROJECT_ROOT / "temp" / "class_sum_tmu"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "temp" / "class_sum_tmu_encoding_ablation"
SPLITS = ("train", "validation", "test")
DELTA_FIELDS = (
    "E_iso",
    "E_pair",
    "E_triple",
    "pair_retention_ratio",
    "triple_retention_ratio",
    "partner_pair_minus_iso",
    "third_triple_minus_pair",
    "E_pair_positive",
    "E_triple_positive",
    "pair_strict_all_positive",
    "triple_strict_all_positive",
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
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


def _canonical_hash(value: Any) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_record(array: np.ndarray) -> dict:
    array = np.asarray(array)
    return {
        "sha256": sha256_array(array),
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }


def _safe_new_dir(path: Path, baseline_dir: Path = DEFAULT_BASELINE_DIR) -> Path:
    path = Path(path).resolve()
    baseline = Path(baseline_dir).resolve()
    if path == baseline or baseline in path.parents:
        raise ValueError("消融输出不能写入现有 baseline 目录")
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"输出目录非空，拒绝覆盖: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def audit_baseline(baseline_dir: Path) -> dict:
    baseline_dir = Path(baseline_dir)
    root_files = (
        "data_hashes.json",
        "multiseed_summary.json",
        "multiseed_summary.csv",
        "shared_phase2_dataset.npz",
        "shared_phase2_metadata.json",
    )
    seeds = {}
    for seed in MODEL_SEEDS:
        seed_dir = baseline_dir / f"seed_{seed}"
        expected = (
            "raw_class_sums.npz",
            "seed_result.json",
            "run_config.json",
            "training_history.csv",
            "thresholds.json",
            "validation_metrics.json",
            "test_metrics.json",
            "validation_raw_class_sums.csv",
            "test_raw_class_sums.csv",
            "counterfactual_deltas.csv",
        )
        seeds[str(seed)] = {
            "files_present": {name: (seed_dir / name).is_file() for name in expected},
            "files_sha256": {
                name: _file_hash(seed_dir / name)
                for name in expected
                if (seed_dir / name).is_file()
            },
            "model_file_present": (seed_dir / "model.pkl").is_file(),
        }
    report = {
        "baseline_dir": str(baseline_dir.resolve()),
        "root_files_present": {
            name: (baseline_dir / name).is_file() for name in root_files
        },
        "root_files_sha256": {
            name: _file_hash(baseline_dir / name)
            for name in root_files
            if (baseline_dir / name).is_file()
        },
        "seeds": seeds,
        "raw_300_sample_windows_present": False,
    }
    report["scientific_files_complete"] = bool(
        all(report["root_files_present"].values())
        and all(all(item["files_present"].values()) for item in seeds.values())
    )
    report["all_baseline_models_present"] = bool(
        all(item["model_file_present"] for item in seeds.values())
    )
    first_config = baseline_dir / f"seed_{MODEL_SEEDS[0]}" / "run_config.json"
    if first_config.is_file():
        run_config = _read_json(first_config)
        report["model_config"] = run_config["config"]["tm"]
        report["seed_execution"] = run_config.get("sequential_seed_execution")
    return report


def _common_arrays(datasets: dict, encoder: dict) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "encoder_mean": np.asarray(encoder["mean"], dtype=np.float64),
        "encoder_std": np.asarray(encoder["std"], dtype=np.float64),
        "encoder_n_bit": np.asarray(int(encoder["n_bit"]), dtype=np.int64),
        "class_names": np.asarray(CLASS_NAMES),
    }
    for split in SPLITS:
        dataset = datasets[split]
        arrays[f"{split}_raw_windows"] = np.asarray(
            dataset["raw_windows"], dtype=np.float64
        )
        arrays[f"{split}_continuous"] = np.asarray(
            dataset["continuous"], dtype=np.float64
        )
        arrays[f"Y_{split}"] = np.ascontiguousarray(
            dataset["labels"], dtype=np.uint32
        )
        arrays[f"class_ids_{split}"] = np.ascontiguousarray(
            dataset["class_ids"], dtype=np.uint32
        )
    arrays["y_train"] = arrays["class_ids_train"]
    return arrays


def save_common_snapshot(
    output_dir: Path, config: dict | None = None
) -> tuple[Path, Path, dict]:
    config = make_config() if config is None else config
    datasets, encoder = create_prepared_data(config, encoding="binary4_reference")
    arrays = _common_arrays(datasets, encoder)
    npz_path = output_dir / "shared_continuous_dataset.npz"
    metadata_path = output_dir / "shared_continuous_metadata.json"
    np.savez_compressed(npz_path, **arrays)
    metadata = {
        "schema_version": 1,
        "class_mapping": CLASS_TO_ID,
        "config": config,
        "feature_source": "aggregate_power_w only",
        "training_scope": "isolated k=1 train only",
        "encoder_fit": "train isolated pooled features only",
        "counterfactual_metadata": {
            split: datasets[split]["info"] for split in SPLITS
        },
    }
    write_json(metadata_path, metadata)
    hashes = {
        "common_arrays": {name: _array_record(value) for name, value in arrays.items()},
        "counterfactual_metadata_sha256": _canonical_hash(
            metadata["counterfactual_metadata"]
        ),
        "group_ids_sha256": {
            split: _canonical_hash(
                [
                    row["counterfactual_group_id"]
                    for row in metadata["counterfactual_metadata"][split]
                ]
            )
            for split in SPLITS
        },
        "active_sets_sha256": {
            split: _canonical_hash(
                [row["active_set"] for row in metadata["counterfactual_metadata"][split]]
            )
            for split in SPLITS
        },
        "files": {
            "shared_continuous_dataset.npz": _file_hash(npz_path),
            "shared_continuous_metadata.json": _file_hash(metadata_path),
        },
    }
    write_json(output_dir / "data_hashes.json", hashes)
    return npz_path, metadata_path, hashes


def load_common_snapshot(npz_path: Path, metadata_path: Path) -> tuple[dict, dict, dict]:
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = _read_json(metadata_path)
    hashes_path = Path(npz_path).parent / "data_hashes.json"
    if hashes_path.is_file():
        recorded = _read_json(hashes_path)
        current_arrays = {name: _array_record(value) for name, value in arrays.items()}
        current_files = {
            "shared_continuous_dataset.npz": _file_hash(npz_path),
            "shared_continuous_metadata.json": _file_hash(metadata_path),
        }
        if recorded["common_arrays"] != current_arrays or recorded["files"] != current_files:
            raise RuntimeError("共享数据快照 hash 发生变化")
        if recorded["counterfactual_metadata_sha256"] != _canonical_hash(
            metadata["counterfactual_metadata"]
        ):
            raise RuntimeError("counterfactual metadata hash 发生变化")
    if metadata["class_mapping"] != CLASS_TO_ID:
        raise RuntimeError("class mapping 发生变化")
    encoder = {
        "mean": arrays["encoder_mean"],
        "std": arrays["encoder_std"],
        "n_bit": int(arrays["encoder_n_bit"]),
    }
    datasets = {}
    for split in SPLITS:
        labels = arrays[f"Y_{split}"]
        continuous = arrays[f"{split}_continuous"]
        raw = arrays[f"{split}_raw_windows"]
        info = metadata["counterfactual_metadata"][split]
        if labels.dtype != np.uint32 or labels.shape[1:] != (len(CLASS_NAMES),):
            raise RuntimeError(f"{split} labels 格式错误")
        if continuous.dtype != np.float64 or continuous.shape[1:] != (60,):
            raise RuntimeError(f"{split} pooled data 格式错误")
        if raw.dtype != np.float64 or raw.shape[1:] != (300,):
            raise RuntimeError(f"{split} raw windows 格式错误")
        if not (len(labels) == len(continuous) == len(raw) == len(info)):
            raise RuntimeError(f"{split} 数据未对齐")
        datasets[split] = {
            "raw_windows": raw,
            "continuous": continuous,
            "labels": labels,
            "class_ids": arrays[f"class_ids_{split}"],
            "info": info,
        }
    if not np.all(datasets["train"]["labels"].sum(axis=1) == 1):
        raise RuntimeError("训练集不是 isolated k=1")
    if not np.array_equal(datasets["train"]["class_ids"], arrays["y_train"]):
        raise RuntimeError("训练 class id 未对齐")
    return datasets, encoder, metadata


def encoding_spec(encoding: str) -> dict:
    common = {
        "standardization": "z=(x-train_mean)/train_std; zero std replaced by 1",
        "normal_cdf": "source Abramowitz-Stegun erf approximation",
        "statistics_scope": "isolated train only",
        "flatten_order": "time-major; all bits of time 0, then time 1, ... time 59",
        "dtype": "uint32",
        "bit_values": [0, 1],
        "n_time_features": 60,
        "bits_per_time_feature": ENCODING_BITS[encoding],
        "feature_count": 60 * ENCODING_BITS[encoding],
    }
    if encoding == "binary4_reference":
        specific = {
            "quantization": "q16=round(CDF*15), Python half-to-even",
            "quantization_boundaries": "(k+0.5)/15; exact ties follow half-to-even",
            "representation": "four ordinary binary bits",
            "bit_order": "MSB to LSB: bit 3,2,1,0",
        }
    elif encoding == "thermometer4_feature_matched":
        specific = {
            "quantization": "q5=min(floor(CDF*5),4)",
            "quantization_boundaries": [0.2, 0.4, 0.6, 0.8],
            "representation": "[q5>=1, q5>=2, q5>=3, q5>=4]",
            "bit_order": "low threshold to high threshold",
        }
    elif encoding == "thermometer15_level_matched":
        specific = {
            "quantization": "q16=round(CDF*15), Python half-to-even",
            "quantization_boundaries": "same q16 as binary4_reference",
            "representation": "[q16>=1, q16>=2, ..., q16>=15]",
            "bit_order": "low threshold to high threshold",
        }
    else:
        raise ValueError(f"未知 encoding: {encoding}")
    return {"encoding": encoding, **common, **specific}


def _encode_datasets(datasets: dict, encoder: dict, encoding: str) -> dict:
    for split in SPLITS:
        X = transform_encoder(datasets[split]["continuous"], encoder, encoding=encoding)
        if X.dtype != np.uint32 or not X.flags.c_contiguous:
            raise RuntimeError(f"{encoding} {split} X 格式错误")
        if not np.isin(X, (0, 1)).all():
            raise RuntimeError(f"{encoding} {split} X 含非二值元素")
        datasets[split]["X"] = X
    return datasets


def run_worker(
    encoding: str,
    output_dir: Path,
    common_npz: Path,
    common_metadata: Path,
    seeds: Iterable[int] = MODEL_SEEDS,
    *,
    make_plots: bool = True,
) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"worker 输出目录非空: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets, encoder, metadata = load_common_snapshot(common_npz, common_metadata)
    datasets = _encode_datasets(datasets, encoder, encoding)
    encoded_arrays = {f"X_{split}": datasets[split]["X"] for split in SPLITS}
    np.savez_compressed(output_dir / "encoded_dataset.npz", **encoded_arrays)
    spec = encoding_spec(encoding)
    spec["array_hashes"] = {
        name: _array_record(value) for name, value in encoded_arrays.items()
    }
    write_json(output_dir / "encoder_config.json", spec)
    config = metadata["config"]
    selected_seeds = tuple(int(seed) for seed in seeds)
    started = time.perf_counter()
    results = []
    for seed in selected_seeds:
        seed_dir = output_dir / f"seed_{seed}"
        result = run_single_seed(
            seed_dir,
            datasets,
            config,
            seed,
            make_plots=make_plots,
        )
        write_json(seed_dir / "encoder_config.json", spec)
        results.append(result)
    summary_rows = summarize_seeds(results)
    _write_csv(output_dir / "multiseed_summary.csv", summary_rows)
    summary = {
        "encoding": encoding,
        "feature_shapes": {
            split: list(datasets[split]["X"].shape) for split in SPLITS
        },
        "model_seeds": list(selected_seeds),
        "seed_execution": "sequential in one encoding worker process",
        "worker_process_isolation": True,
        "total_runtime_seconds": time.perf_counter() - started,
        "summary_rows": summary_rows,
        "seed_results": results,
    }
    write_json(output_dir / "multiseed_summary.json", summary)
    return summary


def _worker_command(
    encoding: str,
    output_dir: Path,
    common_npz: Path,
    common_metadata: Path,
    seeds: Iterable[int],
    make_plots: bool,
) -> list[str]:
    command = [
        sys.executable,
        "-B",
        "-m",
        "class_sum_rtm_nilm.encoding_ablation",
        "--worker",
        "--encoding",
        encoding,
        "--output-dir",
        str(output_dir),
        "--common-npz",
        str(common_npz),
        "--common-metadata",
        str(common_metadata),
        "--seeds",
        ",".join(str(seed) for seed in seeds),
    ]
    if not make_plots:
        command.append("--no-plots")
    return command


def launch_worker(
    encoding: str,
    output_dir: Path,
    common_npz: Path,
    common_metadata: Path,
    seeds: Iterable[int] = MODEL_SEEDS,
    *,
    make_plots: bool = True,
) -> dict:
    command = _worker_command(
        encoding, output_dir, common_npz, common_metadata, seeds, make_plots
    )
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    log = {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "worker_process.json", log)
    if completed.returncode:
        raise RuntimeError(f"{encoding} worker 失败，见 {output_dir / 'worker_process.json'}")
    return _read_json(output_dir / "multiseed_summary.json")


def _equal_array(left: np.ndarray, right: np.ndarray) -> dict:
    left = np.asarray(left)
    right = np.asarray(right)
    return {
        "equal": bool(
            left.dtype == right.dtype
            and left.shape == right.shape
            and np.array_equal(left, right)
        ),
        "left": _array_record(left),
        "right": _array_record(right),
    }


def _scientific_seed(result: dict) -> dict:
    return {
        "model_seed": result["model_seed"],
        "training_history": [
            {"epoch": row["epoch"], "train_accuracy": row["train_accuracy"]}
            for row in result["training_history"]
        ],
        "validation_metrics": result["validation_metrics"],
        "test_metrics": result["test_metrics"],
        "thresholds": result["thresholds"],
        "raw_class_sum_semantics": result["raw_class_sum_semantics"],
        "array_hashes": result["array_hashes"],
    }


def _scientific_metric(metric: str) -> bool:
    return not (
        "runtime" in metric
        or metric.endswith(".seconds")
        or metric.startswith("model_artifact")
    )


def _contains_value(current: Any, reference: Any) -> bool:
    """新结果可多字段，但旧字段必须原值保留。"""

    if isinstance(reference, dict):
        return isinstance(current, dict) and all(
            key in current and _contains_value(current[key], value)
            for key, value in reference.items()
        )
    if isinstance(reference, list):
        return isinstance(current, list) and len(current) == len(reference) and all(
            _contains_value(left, right) for left, right in zip(current, reference)
        )
    return current == reference


def check_baseline_parity(
    baseline_dir: Path,
    binary_dir: Path,
    common_npz: Path,
    common_metadata: Path,
) -> dict:
    baseline_dir = Path(baseline_dir)
    report: dict[str, Any] = {"passed": True, "arrays": {}, "seeds": {}}
    with np.load(baseline_dir / "shared_phase2_dataset.npz", allow_pickle=False) as archive:
        baseline_arrays = {name: archive[name] for name in archive.files}
    with np.load(common_npz, allow_pickle=False) as archive:
        common = {name: archive[name] for name in archive.files}
    with np.load(binary_dir / "encoded_dataset.npz", allow_pickle=False) as archive:
        encoded = {name: archive[name] for name in archive.files}
    pairs = {
        "X_train": (encoded["X_train"], baseline_arrays["X_train"]),
        "X_validation": (encoded["X_validation"], baseline_arrays["X_validation"]),
        "X_test": (encoded["X_test"], baseline_arrays["X_test"]),
        "train_continuous": (
            common["train_continuous"],
            baseline_arrays["train_continuous"],
        ),
        "validation_continuous": (
            common["validation_continuous"],
            baseline_arrays["validation_continuous"],
        ),
        "test_continuous": (
            common["test_continuous"],
            baseline_arrays["test_continuous"],
        ),
        "y_train": (common["y_train"], baseline_arrays["y_train"]),
        "Y_train": (common["Y_train"], baseline_arrays["Y_train"]),
        "Y_validation": (
            common["Y_validation"],
            baseline_arrays["Y_validation"],
        ),
        "Y_test": (common["Y_test"], baseline_arrays["Y_test"]),
        "encoder_mean": (common["encoder_mean"], baseline_arrays["encoder_mean"]),
        "encoder_std": (common["encoder_std"], baseline_arrays["encoder_std"]),
    }
    for name, (left, right) in pairs.items():
        report["arrays"][name] = _equal_array(left, right)
        report["passed"] = report["passed"] and report["arrays"][name]["equal"]
    baseline_hashes = _read_json(baseline_dir / "data_hashes.json")["target_hashes"]
    report["recorded_hashes_match"] = {}
    for name in pairs:
        actual = _array_record(pairs[name][0])
        expected = baseline_hashes[name]
        equal = actual == expected
        report["recorded_hashes_match"][name] = equal
        report["passed"] = report["passed"] and equal
    baseline_metadata = _read_json(baseline_dir / "shared_phase2_metadata.json")
    common_metadata_value = _read_json(common_metadata)
    report["counterfactual_metadata_equal"] = bool(
        baseline_metadata["counterfactual_metadata"]
        == common_metadata_value["counterfactual_metadata"]
    )
    report["passed"] = report["passed"] and report["counterfactual_metadata_equal"]
    for seed in MODEL_SEEDS:
        baseline_seed = baseline_dir / f"seed_{seed}"
        binary_seed = binary_dir / f"seed_{seed}"
        with np.load(baseline_seed / "raw_class_sums.npz", allow_pickle=False) as archive:
            old_sums = {name: archive[name] for name in archive.files}
        with np.load(binary_seed / "raw_class_sums.npz", allow_pickle=False) as archive:
            new_sums = {name: archive[name] for name in archive.files}
        array_checks = {
            name: _equal_array(new_sums[name], old_sums[name]) for name in old_sums
        }
        old_result = _scientific_seed(_read_json(baseline_seed / "seed_result.json"))
        new_result = _scientific_seed(_read_json(binary_seed / "seed_result.json"))
        seed_report = {
            "raw_arrays": array_checks,
            "raw_arrays_equal": all(item["equal"] for item in array_checks.values()),
            "scientific_seed_result_equal": _contains_value(new_result, old_result),
        }
        report["seeds"][str(seed)] = seed_report
        report["passed"] = bool(
            report["passed"]
            and seed_report["raw_arrays_equal"]
            and seed_report["scientific_seed_result_equal"]
        )
    old_summary = _read_json(baseline_dir / "multiseed_summary.json")
    new_summary = _read_json(binary_dir / "multiseed_summary.json")
    old_rows = {
        row["metric"]: row
        for row in old_summary["summary_rows"]
        if _scientific_metric(row["metric"])
    }
    new_rows = {row["metric"]: row for row in new_summary["summary_rows"]}
    report["summary_metrics_missing"] = sorted(set(old_rows) - set(new_rows))
    report["summary_metrics_different"] = sorted(
        metric
        for metric in set(old_rows).intersection(new_rows)
        if old_rows[metric] != new_rows[metric]
    )
    report["summary_json_equal"] = not (
        report["summary_metrics_missing"] or report["summary_metrics_different"]
    )
    with (baseline_dir / "multiseed_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        old_csv_rows = {
            row["metric"]: row
            for row in csv.DictReader(handle)
            if _scientific_metric(row["metric"])
        }
    with (binary_dir / "multiseed_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        new_csv_rows = {row["metric"]: row for row in csv.DictReader(handle)}
    report["summary_csv_equal"] = bool(
        all(new_csv_rows.get(metric) == row for metric, row in old_csv_rows.items())
    )
    report["passed"] = bool(
        report["passed"]
        and report["summary_json_equal"]
        and report["summary_csv_equal"]
    )
    return report


def _load_delta_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in DELTA_FIELDS:
            text = row[field]
            row[field] = math.nan if text == "" else float(text)
    return rows


def _long_row(
    encoding: str,
    seed: int,
    level: str,
    metric: str,
    value: float,
    *,
    split: str = "test",
    group_id: str = "",
    focus: str = "",
    route: str = "",
    method: str = "",
    device: str = "",
) -> dict:
    return {
        "encoding": encoding,
        "seed": seed,
        "split": split,
        "level": level,
        "group_id": group_id,
        "focus": focus,
        "route": route,
        "method": method,
        "device": device,
        "metric": metric,
        "value": value,
    }


def _prediction_rows(
    encoding: str, seed: int, split: str, metrics: dict
) -> list[dict]:
    rows = []
    for method in METHOD_NAMES:
        values = metrics["methods"][method]
        for field in (
            "isolated_k1_argmax_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "exact_match",
            "predicted_k_mae",
            "k0_fpr",
        ):
            rows.append(
                _long_row(
                    encoding,
                    seed,
                    "method",
                    field,
                    values[field],
                    split=split,
                    method=method,
                )
            )
        for device in CLASS_NAMES:
            for field in ("precision", "recall", "f1"):
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "method_device",
                        field,
                        values["per_device"][device][field],
                        split=split,
                        method=method,
                        device=device,
                    )
                )
        for k in ("0", "1", "2", "3"):
            per_k = values["per_k"][k]
            for field in ("exact_match", "precision", "recall", "f1", "predicted_k_mae"):
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "method_k",
                        f"k{k}_{field}",
                        per_k.get(field),
                        split=split,
                        method=method,
                    )
                )
    return rows


def build_long_rows(output_dir: Path) -> list[dict]:
    rows = []
    for encoding in ENCODINGS:
        variant_dir = output_dir / encoding
        for seed in MODEL_SEEDS:
            seed_dir = variant_dir / f"seed_{seed}"
            result = _read_json(seed_dir / "seed_result.json")
            metrics = result["test_metrics"]
            counterfactual = metrics["counterfactual"]
            for field in DELTA_FIELDS:
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "overall",
                        field,
                        counterfactual["overall"][field]["mean"],
                    )
                )
            for device in CLASS_NAMES:
                for field in DELTA_FIELDS:
                    rows.append(
                        _long_row(
                            encoding,
                            seed,
                            "device",
                            field,
                            counterfactual["by_focus"][device][field]["mean"],
                            focus=device,
                            device=device,
                        )
                    )
                score_stats = metrics["raw_class_sums"][device]
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "device",
                        "present_vs_absent_auroc",
                        score_stats["present_vs_absent_auroc"],
                        device=device,
                    )
                )
                for k in ("1", "2"):
                    rows.append(
                        _long_row(
                            encoding,
                            seed,
                            "device",
                            f"auroc_k{k}",
                            score_stats["present_vs_absent_auroc_by_k"][k],
                            device=device,
                        )
                    )
            for route, route_metrics in counterfactual["by_route"].items():
                focus = route.split("->", 1)[0]
                for field in DELTA_FIELDS:
                    rows.append(
                        _long_row(
                            encoding,
                            seed,
                            "route",
                            field,
                            route_metrics[field]["mean"],
                            focus=focus,
                            route=route,
                        )
                    )
            rows.extend(_prediction_rows(encoding, seed, "test", metrics))
            rows.extend(
                _prediction_rows(
                    encoding,
                    seed,
                    "validation",
                    result["validation_metrics"],
                )
            )
            test_deltas = [
                item
                for item in _load_delta_rows(seed_dir / "counterfactual_deltas.csv")
                if item["split"] == "test"
            ]
            for focus in ("", *CLASS_NAMES):
                selected = [
                    item
                    for item in test_deltas
                    if not focus or item["focus_appliance"] == focus
                ]
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "overall" if not focus else "device",
                        "E_iso_positive",
                        float(np.mean([item["E_iso"] > 0 for item in selected])),
                        focus=focus,
                        device=focus,
                    )
                )
            for item in test_deltas:
                route = f"{item['focus_appliance']}->{item['overlap_appliance']}"
                for field in DELTA_FIELDS:
                    rows.append(
                        _long_row(
                            encoding,
                            seed,
                            "group",
                            field,
                            item[field],
                            group_id=item["counterfactual_group_id"],
                            focus=item["focus_appliance"],
                            route=route,
                            device=item["focus_appliance"],
                        )
                    )
                rows.append(
                    _long_row(
                        encoding,
                        seed,
                        "group",
                        "E_iso_positive",
                        int(item["E_iso"] > 0),
                        group_id=item["counterfactual_group_id"],
                        focus=item["focus_appliance"],
                        route=route,
                        device=item["focus_appliance"],
                    )
                )
    return rows


def build_paired_rows(long_rows: list[dict]) -> list[dict]:
    identity = (
        "seed",
        "split",
        "level",
        "group_id",
        "focus",
        "route",
        "method",
        "device",
        "metric",
    )
    by_encoding = defaultdict(dict)
    for row in long_rows:
        key = tuple(row[field] for field in identity)
        if key in by_encoding[row["encoding"]]:
            raise RuntimeError(f"paired identity 重复: {row['encoding']} {key}")
        by_encoding[row["encoding"]][key] = row["value"]
    reference_keys = set(by_encoding["binary4_reference"])
    for encoding in ENCODINGS[1:]:
        if set(by_encoding[encoding]) != reference_keys:
            raise RuntimeError(f"{encoding} 与 binary4 的 paired identity 不一致")
    reference = by_encoding["binary4_reference"]
    rows = []
    for encoding in ENCODINGS[1:]:
        comparison = f"{encoding} - binary4_reference"
        for key in sorted(reference, key=lambda item: tuple(str(value) for value in item)):
            if key[2] in ("overall", "device", "route") and key[-1] in (
                "pair_retention_ratio",
                "triple_retention_ratio",
            ):
                continue
            old = reference[key]
            new = by_encoding[encoding][key]
            if old is None or new is None:
                continue
            if not np.isfinite(float(old)) or not np.isfinite(float(new)):
                continue
            row = dict(zip(identity, key))
            row.update(
                {
                    "comparison": comparison,
                    "reference_encoding": "binary4_reference",
                    "candidate_encoding": encoding,
                    "reference_value": old,
                    "candidate_value": new,
                    "delta": new - old,
                }
            )
            rows.append(row)
    return rows


def _seed_summary_rows(long_rows: list[dict]) -> list[dict]:
    dimensions = (
        "encoding",
        "split",
        "level",
        "focus",
        "route",
        "method",
        "device",
        "metric",
    )
    grouped = defaultdict(list)
    for row in long_rows:
        if row["level"] == "group" or row["value"] is None:
            continue
        grouped[tuple(row[field] for field in dimensions)].append(row)
    summary = []
    for key, items in grouped.items():
        values_by_seed = {int(item["seed"]): float(item["value"]) for item in items}
        values = np.asarray(list(values_by_seed.values()), dtype=np.float64)
        row = dict(zip(dimensions, key))
        row.update(
            {
                "n_seeds": len(values),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
        for seed in MODEL_SEEDS:
            row[f"seed_{seed}"] = values_by_seed.get(seed, math.nan)
        summary.append(row)
    return summary


def _paired_summary_rows(paired_rows: list[dict]) -> list[dict]:
    dimensions = (
        "comparison",
        "split",
        "level",
        "focus",
        "route",
        "method",
        "device",
        "metric",
    )
    expanded = list(paired_rows)
    for row in paired_rows:
        if row["level"] != "group":
            continue
        expanded.append({**row, "level": "device_group", "route": ""})
        expanded.append(
            {
                **row,
                "level": "overall_group",
                "focus": "",
                "route": "",
                "device": "",
            }
        )
    per_seed = defaultdict(lambda: defaultdict(list))
    for row in expanded:
        key = tuple(row[field] for field in dimensions)
        per_seed[key][int(row["seed"])].append(float(row["delta"]))
    result = []
    for key, seed_values in per_seed.items():
        means = {
            seed: float(np.mean(values)) for seed, values in seed_values.items()
        }
        values = np.asarray(list(means.values()), dtype=np.float64)
        row = dict(zip(dimensions, key))
        row.update(
            {
                "n_seeds": len(values),
                "mean_delta": float(values.mean()),
                "std_delta": float(values.std()),
                "min_delta": float(values.min()),
                "max_delta": float(values.max()),
                "positive_seed_count": int(sum(value > 0 for value in means.values())),
                "n_pairs": int(sum(len(items) for items in seed_values.values())),
            }
        )
        for seed in MODEL_SEEDS:
            row[f"seed_{seed}_delta"] = means.get(seed, math.nan)
            row[f"seed_{seed}_n_pairs"] = len(seed_values.get(seed, ()))
        result.append(row)
    return result


def _find_summary(
    rows: list[dict],
    encoding: str,
    level: str,
    metric: str,
    split: str = "test",
    **filters: str,
) -> dict:
    matches = [
        row
        for row in rows
        if row["encoding"] == encoding
        and row["split"] == split
        and row["level"] == level
        and row["metric"] == metric
        and all(row[key] == value for key, value in filters.items())
    ]
    if len(matches) != 1:
        raise RuntimeError(f"summary key 不唯一: {encoding}/{level}/{metric}/{filters}")
    return matches[0]


def _plot_mechanism(path: Path, summary: list[dict]) -> None:
    x = np.arange(len(ENCODINGS))
    width = 0.34
    pair = [
        _find_summary(summary, name, "overall", "pair_strict_all_positive")["mean"]
        for name in ENCODINGS
    ]
    triple = [
        _find_summary(summary, name, "overall", "triple_strict_all_positive")["mean"]
        for name in ENCODINGS
    ]
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(x - width / 2, pair, width, label="pair strict")
    axis.bar(x + width / 2, triple, width, label="triple strict")
    axis.set_xticks(x, ("binary4", "thermometer4", "thermometer15"))
    axis.set_ylabel("joint-positive rate")
    axis.set_ylim(0, 1)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_devices(path: Path, summary: list[dict]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    x = np.arange(3)
    width = 0.25
    for axis, device in zip(axes, CLASS_NAMES):
        for index, encoding in enumerate(ENCODINGS):
            values = [
                _find_summary(
                    summary,
                    encoding,
                    "device",
                    metric,
                    focus=device,
                    route="",
                    method="",
                    device=device,
                )["mean"]
                for metric in ("E_iso", "E_pair", "E_triple")
            ]
            axis.bar(x + (index - 1) * width, values, width, label=encoding)
        axis.axhline(0, color="0.25", linewidth=0.8)
        axis.set_xticks(x, ("E_iso", "E_pair", "E_triple"))
        axis.set_title(device)
    axes[0].set_ylabel("raw evidence")
    axes[-1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _plot_methods(path: Path, summary: list[dict]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    x = np.arange(len(METHOD_NAMES))
    width = 0.25
    labels = ("argmax", "fixed", "dynamic", "off", "on")
    for axis, metric in zip(axes, ("macro_f1", "exact_match", "k0_fpr")):
        for index, encoding in enumerate(ENCODINGS):
            values = [
                _find_summary(
                    summary,
                    encoding,
                    "method",
                    metric,
                    focus="",
                    route="",
                    method=method,
                    device="",
                )["mean"]
                for method in METHOD_NAMES
            ]
            axis.bar(x + (index - 1) * width, values, width, label=encoding)
        axis.set_xticks(x, labels, rotation=20)
        axis.set_ylim(0, 1)
        axis.set_title(metric)
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _rng_check(
    output_dir: Path,
    common_npz: Path,
    common_metadata: Path,
) -> dict:
    check_dir = output_dir / "rng_check" / "thermometer4_after_thermometer15"
    launch_worker(
        "thermometer4_feature_matched",
        check_dir,
        common_npz,
        common_metadata,
        (MODEL_SEEDS[0],),
        make_plots=False,
    )
    formal = output_dir / "thermometer4_feature_matched" / f"seed_{MODEL_SEEDS[0]}"
    repeat = check_dir / f"seed_{MODEL_SEEDS[0]}"
    comparisons = {}
    with np.load(formal / "raw_class_sums.npz", allow_pickle=False) as left, np.load(
        repeat / "raw_class_sums.npz", allow_pickle=False
    ) as right:
        for name in left.files:
            comparisons[name] = _equal_array(left[name], right[name])
    report = {
        "encoding": "thermometer4_feature_matched",
        "seed": MODEL_SEEDS[0],
        "formal_order": "thermometer4 before thermometer15",
        "repeat_order": "thermometer4 after thermometer15",
        "separate_processes": True,
        "arrays": comparisons,
        "passed": all(item["equal"] for item in comparisons.values()),
    }
    write_json(output_dir / "rng_reproducibility.json", report)
    return report


def _paired_stat(
    rows: list[dict], comparison: str, level: str, metric: str, **filters: str
) -> dict:
    matches = [
        row
        for row in rows
        if row["comparison"] == comparison
        and row["split"] == "test"
        and row["level"] == level
        and row["metric"] == metric
        and all(row[key] == value for key, value in filters.items())
    ]
    if len(matches) != 1:
        raise RuntimeError(f"paired summary key 不唯一: {comparison}/{level}/{metric}")
    return matches[0]


def _verdict(summary: list[dict], paired: list[dict]) -> str:
    strong = []
    local = []
    isolated_status = []
    for encoding in ENCODINGS[1:]:
        isolated = _find_summary(
            summary,
            encoding,
            "method",
            "isolated_k1_argmax_accuracy",
            method="argmax_one_hot",
            focus="",
            route="",
            device="",
        )
        triple = _find_summary(summary, encoding, "overall", "triple_strict_all_positive")
        comparison = f"{encoding} - binary4_reference"
        pair_delta = _paired_stat(
            paired, comparison, "overall", "pair_strict_all_positive"
        )
        triple_delta = _paired_stat(
            paired, comparison, "overall", "triple_strict_all_positive"
        )
        device_ok = False
        device_local = False
        for device in ("fridge", "microwave"):
            pair_device = _paired_stat(
                paired, comparison, "device", "E_pair", device=device, focus=device, route="", method=""
            )
            triple_device = _paired_stat(
                paired, comparison, "device", "E_triple", device=device, focus=device, route="", method=""
            )
            device_ok = device_ok or all(
                row["mean_delta"] > 0 and row["positive_seed_count"] >= 4
                for row in (pair_device, triple_device)
            )
            device_local = device_local or any(
                row["mean_delta"] > 0 and row["positive_seed_count"] >= 3
                for row in (pair_device, triple_device)
            )
        route_ok = 0
        for route in (
            "fridge->microwave",
            "fridge->dishwasher",
            "microwave->fridge",
            "microwave->dishwasher",
        ):
            focus = route.split("->", 1)[0]
            route_pair = _paired_stat(
                paired,
                comparison,
                "route",
                "E_pair",
                focus=focus,
                route=route,
                method="",
                device="",
            )
            route_ok += int(
                route_pair["mean_delta"] > 0
                and route_pair["positive_seed_count"] >= 4
            )
        triple_positive_seeds = sum(
            float(triple[f"seed_{seed}"]) > 0 for seed in MODEL_SEEDS
        )
        isolated_ok = isolated["min"] >= 0.9
        isolated_status.append(isolated_ok)
        strict_ok = all(
            row["mean_delta"] > 0 and row["positive_seed_count"] >= 4
            for row in (pair_delta, triple_delta)
        )
        strong.append(
            isolated_ok
            and strict_ok
            and triple_positive_seeds >= 4
            and device_ok
            and route_ok >= 2
        )
        local.append(
            isolated_ok
            and (
                device_local
                or any(
                    row["mean_delta"] > 0 and row["positive_seed_count"] >= 3
                    for row in (pair_delta, triple_delta)
                )
            )
        )
    if not any(isolated_status):
        verdict = "thermometer 未保持 isolated learning，无法判断重叠机制。"
    elif any(strong):
        verdict = "thermometer 明显改善，且跨 seed、跨 route 稳定并涉及 fridge/microwave。"
    elif any(local):
        verdict = "有局部改善，但仍不支持一般共同响应。"
    else:
        verdict = "结果与 binary 基本一致，编码不是主要原因。"
    fixed_fpr = {
        encoding: _find_summary(
            summary,
            encoding,
            "method",
            "k0_fpr",
            method="fixed_per_class",
            focus="",
            route="",
            device="",
        )["mean"]
        for encoding in ENCODINGS[1:]
    }
    failed_background = [name for name, value in fixed_fpr.items() if value >= 1.0]
    if failed_background:
        verdict += (
            " fixed threshold 的 k=0 FPR 仍为 1.0："
            + "、".join(failed_background)
            + "；背景拒识未解决。"
        )
    return verdict


def _report_table(summary: list[dict]) -> list[str]:
    lines = [
        "| encoding | isolated argmax | isolated E>0 | pair strict | triple strict | fixed macro F1 | fixed k0 FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for encoding in ENCODINGS:
        isolated = _find_summary(
            summary,
            encoding,
            "method",
            "isolated_k1_argmax_accuracy",
            focus="",
            route="",
            method="argmax_one_hot",
            device="",
        )["mean"]
        isolated_positive = _find_summary(
            summary,
            encoding,
            "overall",
            "E_iso_positive",
            focus="",
            route="",
            method="",
            device="",
        )["mean"]
        pair = _find_summary(summary, encoding, "overall", "pair_strict_all_positive")[
            "mean"
        ]
        triple = _find_summary(
            summary, encoding, "overall", "triple_strict_all_positive"
        )["mean"]
        macro = _find_summary(
            summary,
            encoding,
            "method",
            "macro_f1",
            focus="",
            route="",
            method="fixed_per_class",
            device="",
        )["mean"]
        fpr = _find_summary(
            summary,
            encoding,
            "method",
            "k0_fpr",
            focus="",
            route="",
            method="fixed_per_class",
            device="",
        )["mean"]
        lines.append(
            f"| {encoding} | {isolated:.3f} | {isolated_positive:.3f} | "
            f"{pair:.3f} | {triple:.3f} | {macro:.3f} | {fpr:.3f} |"
        )
    return lines


def _format_summary(row: dict) -> str:
    return f"{row['mean']:.3f}±{row['std']:.3f}"


def _transition_table(summary: list[dict]) -> list[str]:
    lines = [
        "| encoding | partner 加入时自身 score Δ | third 加入时自身 score Δ |",
        "|---|---:|---:|",
    ]
    for encoding in ENCODINGS:
        values = [
            _find_summary(
                summary,
                encoding,
                "overall",
                metric,
                focus="",
                route="",
                method="",
                device="",
            )
            for metric in ("partner_pair_minus_iso", "third_triple_minus_pair")
        ]
        lines.append(
            f"| {encoding} | {_format_summary(values[0])} | {_format_summary(values[1])} |"
        )
    return lines


def _device_table(summary: list[dict]) -> list[str]:
    lines = [
        "| encoding | device | E_iso | iso positive | E_pair | E_triple | pair retention | triple retention | pair positive | triple positive | AUROC | k1 | k2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for encoding in ENCODINGS:
        for device in CLASS_NAMES:
            values = {}
            for metric in (
                "E_iso",
                "E_iso_positive",
                "E_pair",
                "E_triple",
                "pair_retention_ratio",
                "triple_retention_ratio",
                "E_pair_positive",
                "E_triple_positive",
            ):
                values[metric] = _find_summary(
                    summary,
                    encoding,
                    "device",
                    metric,
                    focus=device,
                    route="",
                    method="",
                    device=device,
                )
            for metric in ("present_vs_absent_auroc", "auroc_k1", "auroc_k2"):
                values[metric] = _find_summary(
                    summary,
                    encoding,
                    "device",
                    metric,
                    focus="",
                    route="",
                    method="",
                    device=device,
                )
            lines.append(
                "| "
                + " | ".join(
                    (
                        encoding,
                        device,
                        _format_summary(values["E_iso"]),
                        _format_summary(values["E_iso_positive"]),
                        _format_summary(values["E_pair"]),
                        _format_summary(values["E_triple"]),
                        _format_summary(values["pair_retention_ratio"]),
                        _format_summary(values["triple_retention_ratio"]),
                        _format_summary(values["E_pair_positive"]),
                        _format_summary(values["E_triple_positive"]),
                        _format_summary(values["present_vs_absent_auroc"]),
                        _format_summary(values["auroc_k1"]),
                        _format_summary(values["auroc_k2"]),
                    )
                )
                + " |"
            )
    return lines


def _strict_route_table(summary: list[dict]) -> list[str]:
    lines = [
        "| route | binary pair | therm4 pair | therm15 pair | binary triple | therm4 triple | therm15 triple |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    routes = (
        "fridge->microwave",
        "fridge->dishwasher",
        "microwave->fridge",
        "microwave->dishwasher",
        "dishwasher->fridge",
        "dishwasher->microwave",
    )
    for route in routes:
        focus = route.split("->", 1)[0]
        values = []
        for metric in ("pair_strict_all_positive", "triple_strict_all_positive"):
            values.extend(
                _format_summary(
                    _find_summary(
                        summary,
                        encoding,
                        "route",
                        metric,
                        focus=focus,
                        route=route,
                        method="",
                        device="",
                    )
                )
                for encoding in ENCODINGS
            )
        lines.append(f"| {route} | " + " | ".join(values) + " |")
    return lines


def _strict_route_notes(summary: list[dict]) -> list[str]:
    routes = (
        "fridge->microwave",
        "fridge->dishwasher",
        "microwave->fridge",
        "microwave->dishwasher",
        "dishwasher->fridge",
        "dishwasher->microwave",
    )
    lines = []
    active_by_encoding = {}
    for encoding in ENCODINGS[1:]:
        active = []
        for route in routes:
            focus = route.split("->", 1)[0]
            value = _find_summary(
                summary,
                encoding,
                "route",
                "pair_strict_all_positive",
                focus=focus,
                route=route,
                method="",
                device="",
            )["mean"]
            if value > 0:
                active.append(route)
        route_text = "、".join(active) if active else "无"
        active_by_encoding[encoding] = set(active)
        lines.append(f"- {encoding} 的 pair strict 非零 route：{route_text}。")
    microwave_dishwasher = {
        "microwave->dishwasher",
        "dishwasher->microwave",
    }
    if all(
        active and active <= microwave_dishwasher
        for active in active_by_encoding.values()
    ):
        lines.append(
            "- 两个 thermometer 的非零 pair strict 都只来自 microwave 与 dishwasher；所有涉及 fridge 的 route 均为 0。"
        )
    for encoding in ENCODINGS[1:]:
        triple = _find_summary(
            summary,
            encoding,
            "overall",
            "triple_strict_all_positive",
            focus="",
            route="",
            method="",
            device="",
        )
        positive_seeds = sum(
            float(triple[f"seed_{seed}"]) > 0 for seed in MODEL_SEEDS
        )
        lines.append(
            f"- {encoding} 的 triple strict 非零 seed：{positive_seeds}/5。"
        )
    return lines


def _method_table(summary: list[dict], split: str) -> list[str]:
    lines = [
        "| encoding | method | macro P | macro R | macro F1 | micro P | micro R | micro F1 | exact | k MAE | k0 FPR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fields = (
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "exact_match",
        "predicted_k_mae",
        "k0_fpr",
    )
    for encoding in ENCODINGS:
        for method in METHOD_NAMES:
            values = [
                _find_summary(
                    summary,
                    encoding,
                    "method",
                    metric,
                    split=split,
                    focus="",
                    route="",
                    method=method,
                    device="",
                )["mean"]
                for metric in fields
            ]
            lines.append(
                f"| {encoding} | {method} | "
                + " | ".join(f"{value:.3f}" for value in values)
                + " |"
            )
    return lines


def _per_k_table(summary: list[dict], split: str) -> list[str]:
    lines = [
        "| encoding | k | exact | F1 | predicted-k MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for encoding in ENCODINGS:
        for k in range(4):
            values = [
                _find_summary(
                    summary,
                    encoding,
                    "method_k",
                    f"k{k}_{metric}",
                    split=split,
                    focus="",
                    route="",
                    method="fixed_per_class",
                    device="",
                )["mean"]
                for metric in ("exact_match", "f1", "predicted_k_mae")
            ]
            lines.append(
                f"| {encoding} | {k} | "
                + " | ".join(f"{value:.3f}" for value in values)
                + " |"
            )
    return lines


def _per_class_table(summary: list[dict], split: str) -> list[str]:
    lines = [
        "| encoding | device | precision | recall | F1 |",
        "|---|---|---:|---:|---:|",
    ]
    for encoding in ENCODINGS:
        for device in CLASS_NAMES:
            values = [
                _find_summary(
                    summary,
                    encoding,
                    "method_device",
                    metric,
                    split=split,
                    focus="",
                    route="",
                    method="fixed_per_class",
                    device=device,
                )["mean"]
                for metric in ("precision", "recall", "f1")
            ]
            lines.append(
                f"| {encoding} | {device} | "
                + " | ".join(f"{value:.3f}" for value in values)
                + " |"
            )
    return lines


def _paired_core_table(paired: list[dict]) -> list[str]:
    lines = [
        "| comparison | scope | metric | mean delta | positive seeds | paired rows |",
        "|---|---|---|---:|---:|---:|",
    ]
    comparisons = tuple(f"{name} - binary4_reference" for name in ENCODINGS[1:])
    for comparison in comparisons:
        specs = [
            ("overall", "overall", "E_iso_positive", {}),
            ("overall", "overall", "pair_strict_all_positive", {}),
            ("overall", "overall", "triple_strict_all_positive", {}),
            ("overall", "overall", "partner_pair_minus_iso", {}),
            ("overall", "overall", "third_triple_minus_pair", {}),
            ("overall", "overall_group", "pair_retention_ratio", {}),
            ("overall", "overall_group", "triple_retention_ratio", {}),
            (
                "isolated argmax",
                "method",
                "isolated_k1_argmax_accuracy",
                {"method": "argmax_one_hot"},
            ),
            (
                "fixed",
                "method",
                "macro_f1",
                {"method": "fixed_per_class"},
            ),
            (
                "fixed",
                "method",
                "exact_match",
                {"method": "fixed_per_class"},
            ),
            (
                "fixed",
                "method",
                "k0_fpr",
                {"method": "fixed_per_class"},
            ),
        ]
        specs.extend(
            (device, "device", metric, {"focus": device, "device": device})
            for device in CLASS_NAMES
            for metric in ("E_pair", "E_triple")
        )
        for scope, level, metric, filters in specs:
            criteria = {"focus": "", "route": "", "method": "", "device": ""}
            criteria.update(filters)
            row = _paired_stat(
                paired,
                comparison,
                level,
                metric,
                **criteria,
            )
            lines.append(
                f"| {comparison} | {scope} | {metric} | {row['mean_delta']:+.3f} | "
                f"{row['positive_seed_count']}/5 | {row['n_pairs']} |"
            )
    return lines


def _runtime_table(output_dir: Path) -> list[str]:
    lines = [
        "| encoding | worker total (s) | seed 4001 | seed 4002 | seed 4003 | seed 4004 | seed 4005 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for encoding in ENCODINGS:
        value = _read_json(output_dir / encoding / "multiseed_summary.json")
        by_seed = {
            int(item["model_seed"]): item["runtime_seconds"]
            for item in value["seed_results"]
        }
        times = " | ".join(f"{by_seed[seed]:.3f}" for seed in MODEL_SEEDS)
        lines.append(
            f"| {encoding} | {value['total_runtime_seconds']:.3f} | {times} |"
        )
    return lines


def _find_paired(
    rows: list[dict], comparison: str, route: str, metric: str
) -> dict:
    matches = [
        row
        for row in rows
        if row["comparison"] == comparison
        and row["split"] == "test"
        and row["level"] == "route"
        and row["route"] == route
        and row["metric"] == metric
    ]
    if len(matches) != 1:
        raise RuntimeError(f"paired route key 不唯一: {comparison}/{route}/{metric}")
    return matches[0]


def _route_table(summary: list[dict], paired: list[dict]) -> list[str]:
    lines = [
        "| route | binary E_pair | therm4 Δ | therm15 Δ | binary E_triple | therm4 Δ | therm15 Δ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    routes = (
        "fridge->microwave",
        "fridge->dishwasher",
        "microwave->fridge",
        "microwave->dishwasher",
        "dishwasher->fridge",
        "dishwasher->microwave",
    )
    comparisons = tuple(f"{name} - binary4_reference" for name in ENCODINGS[1:])
    for route in routes:
        focus = route.split("->", 1)[0]
        base_pair = _find_summary(
            summary,
            "binary4_reference",
            "route",
            "E_pair",
            focus=focus,
            route=route,
            method="",
            device="",
        )["mean"]
        base_triple = _find_summary(
            summary,
            "binary4_reference",
            "route",
            "E_triple",
            focus=focus,
            route=route,
            method="",
            device="",
        )["mean"]
        pair_deltas = [_find_paired(paired, name, route, "E_pair") for name in comparisons]
        triple_deltas = [
            _find_paired(paired, name, route, "E_triple") for name in comparisons
        ]
        lines.append(
            f"| {route} | {base_pair:.3f} | "
            f"{pair_deltas[0]['mean_delta']:+.3f} ({pair_deltas[0]['positive_seed_count']}/5+) | "
            f"{pair_deltas[1]['mean_delta']:+.3f} ({pair_deltas[1]['positive_seed_count']}/5+) | "
            f"{base_triple:.3f} | "
            f"{triple_deltas[0]['mean_delta']:+.3f} ({triple_deltas[0]['positive_seed_count']}/5+) | "
            f"{triple_deltas[1]['mean_delta']:+.3f} ({triple_deltas[1]['positive_seed_count']}/5+) |"
        )
    return lines


def write_report(
    output_dir: Path,
    baseline_audit: dict,
    parity: dict,
    rng: dict,
    summary: list[dict],
    paired_summary: list[dict],
) -> None:
    verdict = _verdict(summary, paired_summary)
    lines = [
        "# TMU cTM encoding-only 消融",
        "",
        "## 结论",
        "",
        verdict,
        "",
        "## 核心结果",
        "",
        *_report_table(summary),
        "",
        "class-sum 机制判断以 test counterfactual raw evidence 为主，threshold F1 仅作预测表现参考。",
        "",
        "### 新设备加入时的自身 score 变化",
        "",
        *_transition_table(summary),
        "",
        "## Per-device raw evidence",
        "",
        *_device_table(summary),
        "",
        "## 六条 route 的 paired evidence",
        "",
        "括号为五个 seed 中 delta>0 的数量。",
        "",
        *_route_table(summary, paired_summary),
        "",
        "### Route-level strict joint evidence",
        "",
        *_strict_route_table(summary),
        "",
        *_strict_route_notes(summary),
        "",
        "## Paired 核心差异",
        "",
        *_paired_core_table(paired_summary),
        "",
        "## Test 五种预测方法",
        "",
        *_method_table(summary, "test"),
        "",
        "### Test fixed threshold per-class",
        "",
        *_per_class_table(summary, "test"),
        "",
        "### Test fixed threshold 按 k 分层",
        "",
        *_per_k_table(summary, "test"),
        "",
        "## Validation 五种预测方法",
        "",
        *_method_table(summary, "validation"),
        "",
        "### Validation fixed threshold per-class",
        "",
        *_per_class_table(summary, "validation"),
        "",
        "### Validation fixed threshold 按 k 分层",
        "",
        *_per_k_table(summary, "validation"),
        "",
        "## 五 seed 运行时间",
        "",
        *_runtime_table(output_dir),
        "",
        "## 一致性",
        "",
        f"- binary4 baseline parity：{'通过' if parity['passed'] else '失败'}",
        f"- 跨进程顺序复现：{'通过' if rng['passed'] else '失败'}",
        "- continuous、labels、metadata 与 encoder mean/std 三个 encoding 共用一份快照。",
        "- clauses 只见 isolated train；阈值只用 overlap validation labels。",
        "",
        "## 编码",
        "",
        "- binary4_reference：240 features；q16 后按 MSB→LSB 展开。",
        "- thermometer4_feature_matched：240 features；CDF 以 0.2 为边界量化到 0..4。",
        "- thermometer15_level_matched：900 features；直接复用 binary q16，展开 15 个累计阈值位。",
        "",
        "thermometer4 与 binary4 特征数相同但量化分辨率不同；thermometer15 与 binary4 等级相同但特征容量不同。",
        "",
        "## 判读门槛",
        "",
        "强改善要求 isolated argmax 每个 seed ≥0.9；pair/triple strict paired delta 至少 4/5 seed 为正；triple strict 至少 4/5 seed 非零；改善涉及 fridge 或 microwave，且至少覆盖两条相关 route。未同时满足时只报告局部改善或不支持一般共同响应。",
        "",
        "## 已知状态",
        "",
        f"- 旧 baseline 模型文件：{'齐全' if baseline_audit['all_baseline_models_present'] else '缺失；旧运行只保留 scores/metrics/config'}",
        "- dynamic MVP 只代表当前冻结公式。",
        "- 结论限于当前 synthetic data、窗口与 isolated multiclass TMU。",
        "",
        "## 复现",
        "",
        "```powershell",
        "uv run python -B run_tmu_encoding_ablation.py",
        "```",
        "",
        "逐 seed、逐 route、逐 group 的原值与 paired delta 见 CSV/JSON。",
    ]
    (output_dir / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_derived_outputs(
    output_dir: Path,
    baseline_audit: dict,
    parity: dict,
    rng: dict,
) -> tuple[list[dict], list[dict]]:
    long_rows = build_long_rows(output_dir)
    paired_rows = build_paired_rows(long_rows)
    summary_rows = _seed_summary_rows(long_rows)
    paired_summary = _paired_summary_rows(paired_rows)
    _write_csv(output_dir / "encoding_comparison_long.csv", long_rows)
    _write_csv(output_dir / "paired_comparison.csv", paired_rows)
    _write_csv(output_dir / "encoding_summary.csv", summary_rows)
    write_json(
        output_dir / "encoding_summary.json",
        {
            "encodings": list(ENCODINGS),
            "model_seeds": list(MODEL_SEEDS),
            "summary_rows": summary_rows,
            "paired_summary_rows": paired_summary,
        },
    )
    _plot_mechanism(output_dir / "mechanism_comparison.png", summary_rows)
    _plot_devices(output_dir / "per_device_comparison.png", summary_rows)
    _plot_methods(output_dir / "method_comparison.png", summary_rows)
    write_report(
        output_dir,
        baseline_audit,
        parity,
        rng,
        summary_rows,
        paired_summary,
    )
    return summary_rows, paired_summary


def _encoding_manifest(output_dir: Path) -> dict[str, str]:
    files = []
    for encoding in ENCODINGS:
        files.extend((output_dir / encoding).rglob("*"))
    return {
        path.relative_to(output_dir).as_posix(): _file_hash(path)
        for path in sorted(files)
        if path.is_file()
    }


def summarize_existing(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict:
    output_dir = Path(output_dir).resolve()
    if not (output_dir / "run_complete.json").is_file():
        raise FileNotFoundError("缺少 run_complete.json，拒绝从未完成目录生成报告")
    parity = _read_json(output_dir / "baseline_parity.json")
    rng = _read_json(output_dir / "rng_reproducibility.json")
    if not parity.get("passed") or not rng.get("passed"):
        raise RuntimeError("baseline parity 或 RNG gate 未通过")
    load_common_snapshot(
        output_dir / "shared_continuous_dataset.npz",
        output_dir / "shared_continuous_metadata.json",
    )
    before = _encoding_manifest(output_dir)
    summary_rows, paired_summary = _write_derived_outputs(
        output_dir,
        _read_json(output_dir / "baseline_audit.json"),
        parity,
        rng,
    )
    after = _encoding_manifest(output_dir)
    if before != after:
        raise RuntimeError("报告重算改变了冻结的 encoding 产物")
    revision = {
        "mode": "derived-report-only",
        "training_repeated": False,
        "frozen_file_count": len(before),
        "frozen_manifest_sha256": _canonical_hash(before),
        "derived_files": [
            "encoding_comparison_long.csv",
            "paired_comparison.csv",
            "encoding_summary.csv",
            "encoding_summary.json",
            "mechanism_comparison.png",
            "per_device_comparison.png",
            "method_comparison.png",
            "final_report.md",
        ],
        "report_additions": [
            "isolated E_iso > 0 rates",
            "route-level strict joint evidence",
        ],
    }
    write_json(output_dir / "report_revision.json", revision)
    return {
        "output_dir": str(output_dir),
        "summary_rows": len(summary_rows),
        "paired_summary_rows": len(paired_summary),
        "frozen_manifest_sha256": revision["frozen_manifest_sha256"],
    }


def run_ablation(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    *,
    make_seed_plots: bool = False,
) -> dict:
    output_dir = _safe_new_dir(output_dir, baseline_dir)
    baseline_audit = audit_baseline(baseline_dir)
    write_json(output_dir / "baseline_audit.json", baseline_audit)
    if not baseline_audit["scientific_files_complete"]:
        raise RuntimeError("现有 baseline 科学产物不完整")
    common_npz, common_metadata, data_hashes = save_common_snapshot(output_dir)
    binary_dir = output_dir / "binary4_reference"
    launch_worker(
        "binary4_reference",
        binary_dir,
        common_npz,
        common_metadata,
        MODEL_SEEDS,
        make_plots=make_seed_plots,
    )
    parity = check_baseline_parity(
        baseline_dir, binary_dir, common_npz, common_metadata
    )
    write_json(output_dir / "baseline_parity.json", parity)
    if not parity["passed"]:
        raise RuntimeError("binary4 baseline parity 失败，停止 thermometer 比较")
    for encoding in ENCODINGS[1:]:
        launch_worker(
            encoding,
            output_dir / encoding,
            common_npz,
            common_metadata,
            MODEL_SEEDS,
            make_plots=make_seed_plots,
        )
    rng = _rng_check(output_dir, common_npz, common_metadata)
    if not rng["passed"]:
        raise RuntimeError("跨进程 RNG 复现失败")
    load_common_snapshot(common_npz, common_metadata)
    data_hashes["encoded_arrays"] = {
        encoding: _read_json(output_dir / encoding / "encoder_config.json")[
            "array_hashes"
        ]
        for encoding in ENCODINGS
    }
    write_json(output_dir / "data_hashes.json", data_hashes)
    audit = {
        "experiment": "encoding-only",
        "baseline_entrypoint": "run_tmu_class_sum_multiseed.py -> class_sum_rtm_nilm.experiment.main",
        "data_entrypoint": "class_sum_rtm_nilm.data.create_prepared_data",
        "encoder_entrypoint": "class_sum_rtm_nilm.data.transform_encoder",
        "baseline_output": str(Path(baseline_dir).resolve()),
        "ablation_output": str(output_dir),
        "encodings": {name: encoding_spec(name) for name in ENCODINGS},
        "shared_data_hashes": data_hashes,
        "model": {
            **make_config()["tm"],
            "class": "tmu.models.classification.vanilla_classifier.TMClassifier",
            "number_of_clauses_semantics": "per class",
            "classes": 3,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "tmu": tmu.__version__,
        },
        "baseline_seed_protocol": "same process; seeds 4001..4005 complete sequentially",
        "worker_protocol": (
            "one independent Python process per encoding; five seeds sequential inside worker"
        ),
        "inference": {
            "clip_class_sum": False,
            "return_class_sums": True,
        },
        "baseline_parity_passed": True,
        "rng_reproducibility_passed": True,
        "shared_snapshot_unchanged_after_workers": True,
        "interpretation_rules": {
            "isolated_argmax_min_per_seed": 0.9,
            "paired_positive_seeds_required": 4,
            "triple_nonzero_seeds_required": 4,
            "fridge_or_microwave_required": True,
            "minimum_improved_routes": 2,
        },
    }
    write_json(output_dir / "encoding_audit.json", audit)
    _write_derived_outputs(
        output_dir,
        baseline_audit,
        parity,
        rng,
    )
    result = {
        "output_dir": str(output_dir),
        "baseline_parity": parity["passed"],
        "rng_reproducibility": rng["passed"],
        "encodings": list(ENCODINGS),
    }
    write_json(output_dir / "run_complete.json", result)
    return result


def _parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(value) for value in text.split(",") if value)
    if not seeds:
        raise argparse.ArgumentTypeError("seeds 不能为空")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TMU encoding-only 消融")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--seed-plots", action="store_true")
    parser.add_argument(
        "--summarize-existing",
        action="store_true",
        help="只从冻结产物重算表格、图和报告",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--encoding", choices=ENCODINGS, help=argparse.SUPPRESS)
    parser.add_argument("--common-npz", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--common-metadata", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--seeds", type=_parse_seeds, default=MODEL_SEEDS, help=argparse.SUPPRESS
    )
    parser.add_argument("--no-plots", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.summarize_existing:
        result = summarize_existing(args.output_dir)
        print(f"report: {result['output_dir']}")
        return
    if args.worker:
        if not args.encoding or not args.common_npz or not args.common_metadata:
            raise SystemExit("worker 缺少 encoding/common snapshot 参数")
        run_worker(
            args.encoding,
            args.output_dir,
            args.common_npz,
            args.common_metadata,
            args.seeds,
            make_plots=not args.no_plots,
        )
        return
    result = run_ablation(
        args.output_dir,
        args.baseline_dir,
        make_seed_plots=args.seed_plots,
    )
    print(f"output: {result['output_dir']}")


if __name__ == "__main__":
    main()
