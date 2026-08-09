"""五个 seed 的 TMU Phase 2 实验。"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
import tmu

matplotlib.use("Agg")
logging.getLogger("matplotlib").setLevel(logging.WARNING)
import matplotlib.pyplot as plt

from tmu.models.classification.vanilla_classifier import TMClassifier

from .config import (
    CLASS_NAMES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    MODEL_SEEDS,
    make_config,
    validate_config,
)
from .data import (
    array_hashes,
    create_prepared_data,
    save_shared_snapshot,
    verify_source_reference,
    write_json,
)
from .metrics import (
    METHOD_NAMES,
    apply_methods,
    calibrate_thresholds,
    counterfactual_delta_rows,
    raw_class_sum_rows,
    split_metrics,
)
from .reporting import write_final_report, write_han_context
from .tmu_adapter import TMUThreeClassAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "temp" / "class_sum_tmu"
DEFAULT_SOURCE_ROOT = Path(r"D:\projects\class_sum_NILM")


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and fieldnames is None:
        raise ValueError("fieldnames are required for an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: ""
                    if isinstance(value, float) and not np.isfinite(value)
                    else value
                    for key, value in row.items()
                }
            )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_read_only(command: list[str], cwd: Path) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def write_audit_snapshot(output_dir: Path, source_root: Path) -> dict:
    """保存初始快照和当前只读状态。"""

    initial_pyproject = """[project]
name = \"class-sum-rtm-nilm\"
version = \"0.1.0\"
description = \"Add your description here\"
readme = \"README.md\"
authors = [
    { name = \"Tianhang Tan\", email = \"tanjune326@gmail.com\" }
]
requires-python = \">=3.11\"
dependencies = [
    \"numpy==1.26.4\",
    \"tmu==0.8.3\",
]

[project.scripts]
class-sum-rtm-nilm = \"class_sum_rtm_nilm:main\"

[build-system]
requires = [\"uv_build>=0.11.6,<0.12.0\"]
build-backend = \"uv_build\"
"""
    target_status = _run_read_only(["git", "status", "--short", "--branch"], PROJECT_ROOT)
    source_status = _run_read_only(["git", "status", "--short", "--branch"], source_root)
    initial_files = [
        ".gitignore",
        ".python-version",
        "README.md",
        "pyproject.toml",
        "src/class_sum_rtm_nilm/__init__.py",
        "uv.lock",
    ] + sorted(
        str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in (PROJECT_ROOT / "REDD").rglob("*")
        if path.is_file()
    )
    source_relevant = (
        "simulator.py",
        "class_sum_pipeline.py",
        "run_class_sum_mvp.py",
        "tests/test_simulator.py",
        "tests/test_class_sum_pipeline.py",
        "tsetlin/utils/booleanize.py",
    )
    report = {
        "captured_at_formal_run_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "initial_target_snapshot": {
            "git_status": "## No commits yet on master; all listed project files untracked",
            "branch": "master",
            "commit_count": 0,
            "files": initial_files,
            "file_count": len(initial_files),
            "pyproject_toml": initial_pyproject,
            "note": "REDD was pre-existing user content and was not read by the experiment.",
        },
        "initial_source_snapshot": {
            "git_status": [
                "## main...origin/main",
                " M tsetlin/clause.py",
                "?? class_sum/",
                "?? class_sum_pipeline.py",
                "?? run_class_sum_mvp.py",
                "?? simulator.py",
                "?? tests/test_class_sum_pipeline.py",
                "?? tests/test_simulator.py",
                "?? tests/test_tsetlin_consistency.py",
            ],
            "concurrent_change_disclosure": (
                "During read-only audit, another process added Han multiseed files and changed "
                "class_sum_pipeline.py/run_class_sum_mvp.py. Reference export therefore uses "
                "before/after SHA-256 stability gates."
            ),
        },
        "live_target_git_status": target_status,
        "live_source_git_status": source_status,
        "source_relevant_sha256": {
            name: _sha256_file(source_root / name) for name in source_relevant
        },
        "copied_byte_identical": {
            "simulator.py": _sha256_file(PROJECT_ROOT / "simulator.py")
            == _sha256_file(source_root / "simulator.py"),
            "tests/test_simulator.py": _sha256_file(PROJECT_ROOT / "tests/test_simulator.py")
            == _sha256_file(source_root / "tests/test_simulator.py"),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "tmu": getattr(tmu, "__version__", "unknown"),
            "tmu_classifier_file": inspect.getfile(TMClassifier),
            "tmu_classifier_signature": str(inspect.signature(TMClassifier)),
            "tmu_fit_signature": str(inspect.signature(TMClassifier.fit)),
            "tmu_predict_signature": str(inspect.signature(TMClassifier.predict)),
            "platform": platform.platform(),
            "pycuda": "not installed; expected CPU fallback warning accepted",
        },
    }
    write_json(output_dir / "audit_snapshot.json", report)
    return report


def write_tmu_api_audit(output_dir: Path) -> dict:
    classifier = Path(inspect.getfile(TMClassifier))
    site_packages = classifier.parents[3]
    report = {
        "tmu_version": getattr(tmu, "__version__", "unknown"),
        "entrypoint": "tmu.models.classification.vanilla_classifier.TMClassifier",
        "constructor_signature": str(inspect.signature(TMClassifier)),
        "fit_signature": str(inspect.signature(TMClassifier.fit)),
        "predict_signature": str(inspect.signature(TMClassifier.predict)),
        "semantics_verified_from_local_source": {
            "number_of_clauses": (
                "100 per class; three classes create 300 clauses total. Each class has 50 "
                "positive and 50 negative clauses."
            ),
            "polarity_and_weights": (
                "For each class the first half starts at +1 and the second half at -1. "
                "weighted_clauses=False leaves these weights fixed."
            ),
            "fit": (
                "One fit(X, y, shuffle=True) call traverses every training row once and is "
                "one epoch; it returns a metrics dict, not a model."
            ),
            "raw_class_sums": (
                "predict(..., clip_class_sum=False, return_class_sums=True) returns signed "
                "int32 dot products of clause outputs and weights, without [-T,T] clipping."
            ),
            "raw_range": (
                "With 100 unweighted clauses/class the theoretical raw range is [-50,+50]. "
                "Dividing by 100 gives optional normalized range [-0.5,+0.5]."
            ),
            "seed": (
                "The seed reaches wrapper-visible NumPy RandomState instances and CPU C "
                "PCG/xorshift entry points. The C RNG "
                "is library-global, so seeds are trained to completion sequentially and never "
                "round-robin interleaved. Same-seed sequential reproducibility was locally checked."
            ),
        },
        "local_source_evidence": {
            "classifier": str(classifier),
            "classifier_constructor_lines": "32-103",
            "classifier_clause_weight_lines": "107-177",
            "classifier_fit_lines": "367-419",
            "classifier_predict_lines": "421-475",
            "base_model": str(site_packages / "tmu" / "models" / "base.py"),
            "cpu_clause_bank": str(site_packages / "tmu" / "clause_bank" / "clause_bank.py"),
        },
        "defaults_policy": (
            "Only number_of_clauses, T, s, platform, feature_negation, weighted_clauses, and "
            "seed are passed; every other TMU 0.8.3 constructor parameter remains its standard default."
        ),
    }
    write_json(output_dir / "tmu_api_audit.json", report)
    return report


def export_source_reference(output_dir: Path, source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    source_python = source_root / ".venv" / "Scripts" / "python.exe"
    exporter = PROJECT_ROOT / "scripts" / "export_source_reference.py"
    if not source_python.is_file():
        raise FileNotFoundError(f"source environment Python not found: {source_python}")
    command = [
        str(source_python),
        "-B",
        str(exporter),
        "--source",
        str(source_root),
        "--output-dir",
        str(output_dir),
    ]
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
    write_json(output_dir / "source_reference_export_log.json", log)
    if completed.returncode != 0:
        raise RuntimeError("source reference export failed; see source_reference_export_log.json")
    return json.loads((output_dir / "source_reference_metadata.json").read_text(encoding="utf-8"))


def prepare_fair_dataset(
    output_dir: Path,
    config: dict,
    *,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    require_source_reference: bool = True,
) -> tuple[dict, dict, dict]:
    datasets, encoder = create_prepared_data(config)
    snapshot = save_shared_snapshot(output_dir, datasets, encoder, config)
    data_report: dict[str, Any] = {
        "target_hashes": snapshot["hashes"],
        "parity_required": require_source_reference,
    }
    if require_source_reference:
        reference_metadata = export_source_reference(output_dir, source_root)
        parity = verify_source_reference(
            snapshot["arrays"], output_dir / "source_reference_arrays.npz"
        )
        source_config = reference_metadata["config"]
        neutral_config_equal = all(
            source_config[section] == config[section]
            for section in ("simulator", "window", "preprocessor")
        )
        class_mapping_equal = reference_metadata["class_mapping"] == CLASS_TO_ID
        metadata_equal = (
            reference_metadata["counterfactual_metadata"]
            == snapshot["metadata"]["counterfactual_metadata"]
        )
        source_hashes_stable = bool(
            reference_metadata["source_files_stable_during_export"]
        )
        source_git_status_stable = bool(
            reference_metadata["source_git_status_stable_during_export"]
        )
        contract_equal = bool(
            neutral_config_equal
            and class_mapping_equal
            and metadata_equal
            and source_hashes_stable
            and source_git_status_stable
        )
        if not contract_equal:
            raise RuntimeError(
                "source reference metadata/config contract failed; formal TMU training is forbidden"
            )
        data_report.update(
            {
                "parity": parity,
                "source_reference_metadata": reference_metadata,
                "all_arrays_equal": parity["all_arrays_equal"],
                "source_numpy_differs_from_target": reference_metadata["source_numpy"]
                != np.__version__,
                "neutral_config_equal": neutral_config_equal,
                "class_mapping_equal": class_mapping_equal,
                "counterfactual_metadata_equal": metadata_equal,
                "source_dependency_hashes_stable_during_export": source_hashes_stable,
                "source_git_status_stable_during_export": source_git_status_stable,
                "full_data_contract_equal": contract_equal,
            }
        )
        reference_hashes = {
            name: {
                "sha256": entry["reference_hash"],
                "dtype": entry["reference_dtype"],
                "shape": entry["reference_shape"],
            }
            for name, entry in parity["arrays"].items()
        }
        data_report["source_reference_hashes"] = reference_hashes
        write_json(output_dir / "data_parity.json", parity)
    else:
        data_report.update(
            {
                "all_arrays_equal": None,
                "warning": "source parity disabled; allowed only for tests, never a formal result",
            }
        )
    write_json(output_dir / "data_hashes.json", data_report)
    return datasets, encoder, data_report


def _plot_distributions(path: Path, class_sums: np.ndarray, labels: np.ndarray) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    bins = np.arange(class_sums.min() - 0.5, class_sums.max() + 1.5)
    if len(bins) < 2:
        bins = np.asarray([class_sums.min() - 0.5, class_sums.min() + 0.5])
    for class_id, (axis, name) in enumerate(zip(axes, CLASS_NAMES)):
        axis.hist(
            class_sums[labels[:, class_id] == 0, class_id],
            bins=bins,
            alpha=0.65,
            label="absent",
        )
        axis.hist(
            class_sums[labels[:, class_id] == 1, class_id],
            bins=bins,
            alpha=0.65,
            label="present",
        )
        axis.set_title(name)
        axis.set_xlabel("raw TMU class sum")
    axes[0].set_ylabel("count")
    axes[-1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_counterfactual_paths(path: Path, dataset: dict, class_sums: np.ndarray) -> None:
    variants = ("background", "isolated", "pair", "triple")
    grouped: dict[str, dict] = {}
    for info, sums in zip(dataset["info"], class_sums):
        grouped.setdefault(info["counterfactual_group_id"], {})[info["variant"]] = (
            info,
            sums,
        )
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for axis, focus in zip(axes, CLASS_NAMES):
        paths = []
        for members in grouped.values():
            if members["isolated"][0]["focus_appliance"] != focus:
                continue
            class_id = CLASS_TO_ID[focus]
            values = [members[variant][1][class_id] for variant in variants]
            paths.append(values)
            axis.plot(variants, values, color="0.75", linewidth=0.8, alpha=0.7)
        if paths:
            axis.plot(
                variants,
                np.mean(paths, axis=0),
                color="tab:red",
                marker="o",
                linewidth=2,
            )
        axis.set_title(focus)
        axis.set_xlabel("counterfactual variant")
    axes[0].set_ylabel("focus raw TMU class sum")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_method_comparison(
    path: Path, validation_metrics: dict, test_metrics: dict
) -> None:
    labels = ("argmax", "fixed", "dynamic", "off", "on")
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    x_values = np.arange(len(METHOD_NAMES))
    width = 0.36
    for axis, metric in zip(axes, ("macro_f1", "exact_match")):
        validation = [
            validation_metrics["methods"][method][metric] for method in METHOD_NAMES
        ]
        test = [test_metrics["methods"][method][metric] for method in METHOD_NAMES]
        axis.bar(x_values - width / 2, validation, width, label="validation")
        axis.bar(x_values + width / 2, test, width, label="test")
        axis.set_xticks(x_values, labels)
        axis.set_ylim(0.0, 1.0)
        axis.set_title(metric)
    axes[0].set_ylabel("score")
    axes[-1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _validate_raw_range(class_sums: np.ndarray, number_of_clauses: int) -> None:
    bound = number_of_clauses // 2
    if class_sums.min() < -bound or class_sums.max() > bound:
        raise RuntimeError(
            f"unweighted raw class sums exceed theoretical [-{bound}, +{bound}] range"
        )


def run_single_seed(
    output_dir: Path,
    datasets: dict,
    config: dict,
    seed: int,
    adapter_factory: Callable[..., TMUThreeClassAdapter] = TMUThreeClassAdapter,
    *,
    make_plots: bool = True,
) -> dict:
    """完整训练一个 seed，再开始下一个。"""

    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_X = np.ascontiguousarray(datasets["train"]["X"], dtype=np.uint32)
    adapter_config = dict(config["tm"])
    adapter_config["n_features"] = int(train_X.shape[1])
    adapter = adapter_factory(adapter_config, int(seed))
    history = adapter.fit_epochs(
        train_X,
        np.ascontiguousarray(datasets["train"]["class_ids"], dtype=np.uint32),
        int(config["tm"]["epochs"]),
    )
    _write_csv(output_dir / "training_history.csv", history)
    validation_argmax, validation_sums = adapter.predict_raw(
        np.ascontiguousarray(datasets["validation"]["X"], dtype=np.uint32)
    )
    number_of_clauses = int(config["tm"]["number_of_clauses"])
    if not bool(config["tm"]["weighted_clauses"]):
        _validate_raw_range(validation_sums, number_of_clauses)
    calibration = calibrate_thresholds(
        validation_sums,
        datasets["validation"]["labels"],
    )
    write_json(output_dir / "thresholds.json", calibration)
    # 先写入 validation 阈值，再开始 test 推理。
    test_argmax, test_sums = adapter.predict_raw(
        np.ascontiguousarray(datasets["test"]["X"], dtype=np.uint32)
    )
    if not bool(config["tm"]["weighted_clauses"]):
        _validate_raw_range(test_sums, number_of_clauses)
    model_artifact = None
    if hasattr(adapter, "save_model"):
        model_artifact = adapter.save_model(
            output_dir / "model.pkl",
            train_X[: min(8, len(train_X))],
        )
    validation_methods = apply_methods(
        validation_sums, datasets["validation"]["labels"], calibration
    )
    test_methods = apply_methods(test_sums, datasets["test"]["labels"], calibration)
    sums_by_split = {"validation": validation_sums, "test": test_sums}
    delta_rows = counterfactual_delta_rows(datasets, sums_by_split)
    validation_metrics = split_metrics(
        "validation",
        datasets["validation"],
        validation_sums,
        validation_methods,
        delta_rows,
    )
    test_metrics = split_metrics(
        "test", datasets["test"], test_sums, test_methods, delta_rows
    )
    write_json(output_dir / "validation_metrics.json", validation_metrics)
    write_json(output_dir / "test_metrics.json", test_metrics)
    _write_csv(
        output_dir / "validation_raw_class_sums.csv",
        raw_class_sum_rows(
            datasets["validation"], validation_argmax, validation_sums, number_of_clauses
        ),
    )
    _write_csv(
        output_dir / "test_raw_class_sums.csv",
        raw_class_sum_rows(datasets["test"], test_argmax, test_sums, number_of_clauses),
    )
    _write_csv(output_dir / "counterfactual_deltas.csv", delta_rows)
    np.savez_compressed(
        output_dir / "raw_class_sums.npz",
        validation_prediction=validation_argmax,
        validation_class_sums=validation_sums,
        test_prediction=test_argmax,
        test_class_sums=test_sums,
    )
    if make_plots:
        _plot_distributions(
            output_dir / "class_sum_distributions.png",
            test_sums,
            datasets["test"]["labels"],
        )
        _plot_counterfactual_paths(
            output_dir / "counterfactual_class_sum_paths.png",
            datasets["test"],
            test_sums,
        )
        _plot_method_comparison(
            output_dir / "method_comparison.png", validation_metrics, test_metrics
        )
    runtime = time.perf_counter() - started
    result = {
        "model_seed": int(seed),
        "runtime_seconds": runtime,
        "training_history": history,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "thresholds": calibration,
        "model_artifact": model_artifact,
        "raw_class_sum_semantics": {
            "raw_retained": True,
            "clip_class_sum": False,
            "number_of_clauses_per_class": number_of_clauses,
            "theoretical_range": [-number_of_clauses // 2, number_of_clauses // 2],
            "normalization_auxiliary_only": "raw / number_of_clauses",
            "validation_observed_range": [
                int(validation_sums.min()),
                int(validation_sums.max()),
            ],
            "test_observed_range": [int(test_sums.min()), int(test_sums.max())],
        },
        "array_hashes": {
            "validation_class_sums_sha256": hashlib.sha256(
                np.ascontiguousarray(validation_sums).tobytes()
            ).hexdigest(),
            "test_class_sums_sha256": hashlib.sha256(
                np.ascontiguousarray(test_sums).tobytes()
            ).hexdigest(),
        },
    }
    write_json(output_dir / "seed_result.json", result)
    write_json(
        output_dir / "run_config.json",
        {
            "config": config,
            "model_seed": int(seed),
            "class_mapping": CLASS_TO_ID,
            "single_multiclass_model": True,
            "N_class": 3,
            "training_scope": "isolated train only",
            "threshold_calibration": "overlap validation labels; disclosed",
            "test_labels_used_for_selection": False,
            "sequential_seed_execution": True,
            "n_input_features": int(train_X.shape[1]),
            "model_saved": model_artifact is not None,
        },
    )
    return result


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child = f"{prefix}[{index}]"
            flattened.update(_flatten_numeric(item, child))
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        numeric = float(value)
        if np.isfinite(numeric):
            flattened[prefix] = numeric
    return flattened


def summarize_seeds(results: list[dict]) -> list[dict]:
    flattened = [_flatten_numeric(result) for result in results]
    common = sorted(set.intersection(*(set(item) for item in flattened)))
    rows = []
    for metric in common:
        values = np.asarray([item[metric] for item in flattened], dtype=np.float64)
        row = {
            "metric": metric,
            "n_seeds": len(values),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        for result, value in zip(results, values):
            row[f"seed_{result['model_seed']}"] = float(value)
        rows.append(row)
    return rows


def _plot_multiseed_methods(path: Path, results: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    x_values = np.arange(len(METHOD_NAMES))
    labels = ("argmax", "fixed", "dynamic", "off", "on")
    for axis, metric in zip(axes, ("macro_f1", "exact_match")):
        matrix = np.asarray(
            [
                [result["test_metrics"]["methods"][method][metric] for method in METHOD_NAMES]
                for result in results
            ],
            dtype=np.float64,
        )
        axis.bar(x_values, matrix.mean(axis=0), yerr=matrix.std(axis=0), alpha=0.7)
        for seed_index, row in enumerate(matrix):
            axis.scatter(
                x_values,
                row,
                s=18,
                alpha=0.7,
                label=str(results[seed_index]["model_seed"]) if metric == "macro_f1" else None,
            )
        axis.set_xticks(x_values, labels)
        axis.set_ylim(0.0, 1.0)
        axis.set_title(f"test {metric}")
    axes[0].set_ylabel("mean ± population std; dots are seeds")
    axes[0].legend(title="seed", fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_multiseed_mechanism(path: Path, results: list[dict]) -> None:
    variants = ("E_iso", "E_pair", "E_triple")
    x_values = np.arange(len(variants))
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, appliance in zip(axes, CLASS_NAMES):
        matrix = np.asarray(
            [
                [
                    result["test_metrics"]["counterfactual"]["by_focus"][appliance][variant][
                        "mean"
                    ]
                    for variant in variants
                ]
                for result in results
            ],
            dtype=np.float64,
        )
        axis.errorbar(
            x_values,
            matrix.mean(axis=0),
            yerr=matrix.std(axis=0),
            marker="o",
            capsize=3,
        )
        for row in matrix:
            axis.plot(x_values, row, color="0.7", alpha=0.5, linewidth=0.8)
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_xticks(x_values, ("iso", "pair", "triple"))
        axis.set_title(appliance)
    axes[0].set_ylabel("focus evidence vs same-group background")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_multiseed(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config: dict | None = None,
    seeds: tuple[int, ...] = MODEL_SEEDS,
    adapter_factory: Callable[..., TMUThreeClassAdapter] = TMUThreeClassAdapter,
    *,
    require_source_reference: bool = True,
    source_root: Path = DEFAULT_SOURCE_ROOT,
    formal: bool = True,
    make_plots: bool = True,
) -> dict:
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    config = make_config() if config is None else config
    validate_config(config, allow_test_overrides=not formal)
    if formal:
        if tuple(seeds) != MODEL_SEEDS:
            raise ValueError("formal run requires exactly model seeds 4001..4005")
        if not require_source_reference:
            raise ValueError("formal run cannot disable source reference parity")
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = write_audit_snapshot(output_dir, source_root)
    write_tmu_api_audit(output_dir)
    datasets, _, data_report = prepare_fair_dataset(
        output_dir,
        config,
        source_root=source_root,
        require_source_reference=require_source_reference,
    )
    if require_source_reference and not data_report["all_arrays_equal"]:
        raise RuntimeError("data parity failed; no model may be trained")
    if require_source_reference:
        reference_start = data_report["source_reference_metadata"][
            "source_files_sha256_before"
        ]
        audit_start = audit["source_relevant_sha256"]
        drift_before_reference = {
            name: {"audit": audit_start.get(name), "reference": digest}
            for name, digest in reference_start.items()
            if audit_start.get(name) != digest
        }
        if drift_before_reference:
            write_json(
                output_dir / "source_drift_before_reference.json", drift_before_reference
            )
            raise RuntimeError(
                "source dependencies changed between audit and reference export; rerun after stable"
            )
    results = []
    for seed in seeds:
        seed_dir = output_dir / f"seed_{int(seed)}"
        result = run_single_seed(
            seed_dir,
            datasets,
            config,
            int(seed),
            adapter_factory=adapter_factory,
            make_plots=make_plots,
        )
        results.append(result)
        print(
            f"seed {seed}: {result['runtime_seconds']:.2f}s, "
            f"train_acc={result['training_history'][-1]['train_accuracy']:.3f}, "
            f"test isolated argmax="
            f"{result['test_metrics']['methods']['argmax_one_hot']['isolated_k1_argmax_accuracy']:.3f}",
            flush=True,
        )
    summary_rows = summarize_seeds(results)
    _write_csv(output_dir / "multiseed_summary.csv", summary_rows)
    summary = {
        "model_seeds": list(seeds),
        "seed_execution": "sequential; each model completed before constructing the next",
        "total_runtime_seconds": time.perf_counter() - started,
        "data_parity_passed": data_report["all_arrays_equal"],
        "summary_rows": summary_rows,
        "seed_results": results,
        "interpretation_guards": [
            "isolated argmax=1 alone is not multi-label mechanism success",
            "high recall from low thresholds is not class-sum compositionality",
            "k0 FPR is a primary sanity metric",
            "always-on and always-off are included in every method table",
            "dynamic MVP failure rejects only this frozen candidate formula",
            "validation overlap labels calibrate thresholds; clauses saw isolated train only",
        ],
    }
    write_json(output_dir / "multiseed_summary.json", summary)
    if make_plots:
        _plot_multiseed_methods(output_dir / "multiseed_method_comparison.png", results)
        _plot_multiseed_mechanism(output_dir / "multiseed_mechanism_evidence.png", results)
    post_source = {
        "git_status": _run_read_only(
            ["git", "status", "--short", "--branch"], source_root
        ),
        "relevant_sha256": {
            name: _sha256_file(source_root / name)
            for name in audit["source_relevant_sha256"]
        },
    }
    reference_end = (
        data_report.get("source_reference_metadata", {}).get(
            "source_files_sha256_after", {}
        )
    )
    post_source["drift_since_reference"] = {
        name: {"reference": digest, "postrun": post_source["relevant_sha256"].get(name)}
        for name, digest in reference_end.items()
        if post_source["relevant_sha256"].get(name) != digest
    }
    write_json(output_dir / "source_postrun_snapshot.json", post_source)
    summary["source_drift_since_reference"] = post_source["drift_since_reference"]
    summary["total_runtime_seconds"] = time.perf_counter() - started
    write_json(output_dir / "multiseed_summary.json", summary)
    write_han_context(output_dir, bool(data_report["all_arrays_equal"]))
    if require_source_reference:
        write_final_report(output_dir, PROJECT_ROOT, source_root)
    return summary


def main() -> None:
    summary = run_multiseed()
    print(f"output: {DEFAULT_OUTPUT_DIR}")
    print(f"total runtime: {summary['total_runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
