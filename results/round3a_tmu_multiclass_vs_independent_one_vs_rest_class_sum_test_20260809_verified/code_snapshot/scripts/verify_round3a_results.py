"""只读复核 Round 3A 实验产物。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = (
    PROJECT_ROOT
    / "temp"
    / "round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809"
)
EXPERIMENT_ID = "round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test"
EXPERIMENT_NAME = (
    "Round 3A — TMU multiclass versus independent one-vs-rest class-sum test"
)
SEEDS = (4001, 4002, 4003, 4004, 4005)
DEVICES = ("fridge", "microwave", "dishwasher")
CONDITIONS = {
    "binary4_multiclass100": "multiclass",
    "thermometer4_multiclass100": "multiclass",
    "binary4_ovr100": "ovr",
    "thermometer4_ovr100": "ovr",
    "binary4_ovr50_total_capacity_matched": "ovr",
    "thermometer4_ovr50_total_capacity_matched": "ovr",
}
SEED_FILES = (
    "condition_config.json",
    "seed_result.json",
    "assembled_scores.npz",
    "assembled_score_rows.csv",
    "thresholds.json",
    "validation_metrics.json",
    "test_metrics.json",
    "counterfactual_raw_rows.csv",
    "inactive_device_cross_talk.csv",
    "predictions.npz",
)
DETECTOR_FILES = (
    "detector_config.json",
    "detector_result.json",
    "model.pkl",
    "raw_scores.npz",
    "training_history.csv",
    "validation_raw_scores.csv",
    "test_raw_scores.csv",
    "worker_process.json",
)
ROOT_FILES = (
    "experiment_design.json",
    "tmu_binary_api_audit.json",
    "test_verification.json",
    "test_verification.log",
    "data_contract.json",
    "baseline_parity.json",
    "rng_reproducibility.json",
    "protected_directories_before.json",
    "protected_directories_after.json",
    "protected_directories_unchanged.json",
    "objective_long.csv",
    "objective_summary.json",
    "objective_summary.csv",
    "paired_comparison.csv",
    "route_comparison.csv",
    "per_device_comparison.csv",
    "overall_mechanism_comparison.csv",
    "paired_metric_summary.csv",
    "paired_summary.json",
    "scientific_verdict.json",
    "run_complete.json",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def array_record(value: np.ndarray) -> dict:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return {
        "sha256": digest.hexdigest(),
        "dtype": array.dtype.str,
        "shape": list(array.shape),
    }


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class Checks:
    def __init__(self) -> None:
        self.items: dict[str, dict] = {}
        self.failures: list[str] = []

    def add(self, name: str, passed: bool, detail: Any = None) -> bool:
        passed = bool(passed)
        self.items[name] = {"passed": passed, "detail": detail}
        if not passed:
            self.failures.append(name)
        return passed

    def files(self, root: Path, names: tuple[str, ...], prefix: str) -> bool:
        missing = [name for name in names if not (root / name).is_file()]
        return self.add(prefix, not missing, {"missing": missing})


def _identity_ok(value: dict, *, condition_id: str | None = None) -> bool:
    return bool(
        value.get("experiment_id") == EXPERIMENT_ID
        and value.get("experiment_name") == EXPERIMENT_NAME
        and (condition_id is None or value.get("condition_id") == condition_id)
    )


def _verify_array_records(
    checks: Checks,
    prefix: str,
    arrays: dict[str, np.ndarray],
    records: dict,
) -> None:
    required = (
        "validation_class_sums",
        "test_class_sums",
        "validation_native_prediction",
        "test_native_prediction",
    )
    checks.add(f"{prefix}.array_hash_keys", all(name in records for name in required))
    for name in required:
        if name in records and name in arrays:
            checks.add(
                f"{prefix}.array_hash.{name}",
                array_record(arrays[name]) == records[name],
                records[name],
            )


def _verify_detector(checks: Checks, path: Path, condition_id: str, seed: int, device: str) -> None:
    prefix = f"conditions.{condition_id}.seed_{seed}.detectors.{device}"
    if not checks.files(path, DETECTOR_FILES, f"{prefix}.files"):
        return
    try:
        config = read_json(path / "detector_config.json")
        result = read_json(path / "detector_result.json")
        process = read_json(path / "worker_process.json")
        arrays = load_npz(path / "raw_scores.npz")
    except Exception as error:
        checks.add(f"{prefix}.readable", False, str(error))
        return

    checks.add(
        f"{prefix}.identity",
        _identity_ok(config, condition_id=condition_id)
        and _identity_ok(result, condition_id=condition_id)
        and config.get("target_device") == device
        and result.get("device") == device
        and config.get("root_seed") == seed
        and result.get("root_seed") == seed,
    )
    checks.add(
        f"{prefix}.training_contract",
        result.get("class_mapping") == {"absent_or_rest": 0, "target_present": 1}
        and result.get("training_label_counts") == {"0": 100, "1": 50}
        and result.get("training_rows_per_epoch") == 150
        and result.get("epochs") == 10
        and config.get("fit_uses_validation_or_test") is False,
    )
    model = result.get("model_artifact", {})
    model_path = path / str(model.get("file", "model.pkl"))
    model_ok = bool(
        model_path.is_file()
        and model.get("bytes") == model_path.stat().st_size
        and model.get("sha256") == file_hash(model_path)
    )
    checks.add(f"{prefix}.model_hash", model_ok, model)
    reloads = model.get("reload_checks", {})
    reload_ok = bool(
        model.get("reload_raw_class_sums_equal") is True
        and set(reloads) == {"validation", "test"}
        and all(
            item.get("rows") == 240
            and item.get("native_prediction_equal") is True
            and item.get("raw_class_sums_equal") is True
            for item in reloads.values()
        )
    )
    checks.add(f"{prefix}.full_reload", reload_ok, reloads)
    checks.add(
        f"{prefix}.worker_isolation",
        process.get("returncode") == 0
        and process.get("independent_python_process") is True,
    )

    shape_ok = True
    derivation_ok = True
    for split in ("validation", "test"):
        raw = arrays.get(f"{split}_class_sums")
        native = arrays.get(f"{split}_native_prediction")
        absent = arrays.get(f"{split}_S_absent")
        present = arrays.get(f"{split}_S_present")
        margin = arrays.get(f"{split}_margin")
        shape_ok &= bool(
            isinstance(raw, np.ndarray)
            and raw.shape == (240, 2)
            and np.issubdtype(raw.dtype, np.signedinteger)
            and isinstance(native, np.ndarray)
            and native.shape == (240,)
        )
        if isinstance(raw, np.ndarray) and raw.shape == (240, 2):
            derivation_ok &= bool(
                np.array_equal(absent, raw[:, 0])
                and np.array_equal(present, raw[:, 1])
                and np.array_equal(margin, raw[:, 1] - raw[:, 0])
                and np.array_equal(native, np.argmax(raw, axis=1).astype(np.uint32))
            )
        else:
            derivation_ok = False
    checks.add(f"{prefix}.raw_shapes", shape_ok)
    checks.add(f"{prefix}.score_semantics", derivation_ok)
    _verify_array_records(checks, prefix, arrays, result.get("array_hashes", {}))


def _verify_assembled(checks: Checks, path: Path, condition_id: str, topology: str) -> None:
    prefix = f"{condition_id}.{path.name}.assembled"
    try:
        values = load_npz(path / "assembled_scores.npz")
    except Exception as error:
        checks.add(prefix, False, str(error))
        return
    valid = True
    for split in ("validation", "test"):
        if topology == "multiclass":
            score = values.get(f"{split}_S_present")
            prediction = values.get(f"{split}_native_argmax")
            valid &= bool(
                isinstance(score, np.ndarray)
                and score.shape == (240, 3)
                and np.issubdtype(score.dtype, np.signedinteger)
                and np.array_equal(
                    prediction, np.argmax(score, axis=1).astype(np.uint32)
                )
            )
            continue
        raw = values.get(f"{split}_raw_binary_class_sums")
        absent = values.get(f"{split}_S_absent")
        present = values.get(f"{split}_S_present")
        margin = values.get(f"{split}_margin")
        native = values.get(f"{split}_native_prediction")
        valid &= bool(
            isinstance(raw, np.ndarray)
            and raw.shape == (240, 3, 2)
            and np.array_equal(absent, raw[:, :, 0])
            and np.array_equal(present, raw[:, :, 1])
            and np.array_equal(margin, present - absent)
            and np.array_equal(native, np.argmax(raw, axis=2).astype(np.uint32))
        )
    checks.add(prefix, valid, {name: array_record(value) for name, value in values.items()})


def _verify_conditions(checks: Checks, root: Path) -> None:
    for condition_id, topology in CONDITIONS.items():
        condition_dir = root / condition_id
        prefix = f"conditions.{condition_id}"
        checks.add(f"{prefix}.directory", condition_dir.is_dir())
        if not condition_dir.is_dir():
            continue
        checks.files(
            condition_dir,
            ("condition_config.json", "condition_summary.json", "condition_summary.csv"),
            f"{prefix}.summary_files",
        )
        try:
            config = read_json(condition_dir / "condition_config.json")
            summary = read_json(condition_dir / "condition_summary.json")
            checks.add(
                f"{prefix}.identity",
                _identity_ok(config, condition_id=condition_id)
                and _identity_ok(summary, condition_id=condition_id)
                and bool(config.get("condition_display_name"))
                and bool(summary.get("condition_display_name")),
            )
            checks.add(
                f"{prefix}.summary_seeds",
                summary.get("model_root_seeds") == list(SEEDS)
                and len(summary.get("seed_results", [])) == len(SEEDS),
            )
        except Exception as error:
            checks.add(f"{prefix}.summary_readable", False, str(error))

        seed_names = {path.name for path in condition_dir.glob("seed_*") if path.is_dir()}
        checks.add(
            f"{prefix}.five_seed_directories",
            seed_names == {f"seed_{seed}" for seed in SEEDS},
            sorted(seed_names),
        )
        for seed in SEEDS:
            seed_dir = condition_dir / f"seed_{seed}"
            seed_prefix = f"{prefix}.seed_{seed}"
            if not checks.files(seed_dir, SEED_FILES, f"{seed_prefix}.files"):
                continue
            try:
                seed_result = read_json(seed_dir / "seed_result.json")
                checks.add(
                    f"{seed_prefix}.identity",
                    _identity_ok(seed_result, condition_id=condition_id)
                    and seed_result.get("root_seed") == seed,
                )
                if topology == "multiclass":
                    reference = seed_result.get("reference", {})
                    checks.add(
                        f"{seed_prefix}.frozen_reference_hashes",
                        reference.get("reused_without_retraining") is True
                        and len(str(reference.get("raw_scores_file_sha256", ""))) == 64
                        and len(str(reference.get("model_file_sha256", ""))) == 64,
                        reference,
                    )
            except Exception as error:
                checks.add(f"{seed_prefix}.result_readable", False, str(error))
            _verify_assembled(checks, seed_dir, condition_id, topology)
            if topology == "ovr":
                detector_root = seed_dir / "detectors"
                actual = {
                    path.name for path in detector_root.iterdir() if path.is_dir()
                } if detector_root.is_dir() else set()
                checks.add(
                    f"{seed_prefix}.three_detectors",
                    actual == set(DEVICES),
                    sorted(actual),
                )
                for device in DEVICES:
                    _verify_detector(
                        checks, detector_root / device, condition_id, seed, device
                    )


def _passed_gate(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("passed") is True or value.get("all_files_equal") is True:
        return True
    if value.get("status") == "complete" or value.get("complete") is True:
        return True
    return False


def _verify_protected_gate(checks: Checks, root: Path, run_complete: dict) -> None:
    candidates = (
        "protected_directories_unchanged.json",
        "protected_files_unchanged.json",
        "protected_sources_unchanged.json",
        "protected_audit.json",
    )
    found = next((root / name for name in candidates if (root / name).is_file()), None)
    if found is not None:
        try:
            value = read_json(found)
            checks.add("gates.protected_directories_unchanged", _passed_gate(value), found.name)
        except Exception as error:
            checks.add("gates.protected_directories_unchanged", False, str(error))
        return
    checks.add(
        "gates.protected_directories_unchanged",
        run_complete.get("protected_directories_unchanged") is True
        or run_complete.get("protected_sources_unchanged") is True,
        "run_complete.json",
    )


def _verify_archive(checks: Checks, root: Path) -> dict | None:
    manifest_path = root / "archive_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_json(manifest_path)
        payload = manifest.get("archive_payload_files")
        if not isinstance(payload, dict):
            payload = manifest.get("payload_files")
        if not isinstance(payload, dict):
            raise ValueError("archive manifest has no payload file map")
    except Exception as error:
        checks.add("archive.manifest_readable", False, str(error))
        return {"present": True, "payload_count": 0}

    declared = set(payload)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    checks.add("archive.payload_coverage", declared == actual, {
        "declared": len(declared),
        "actual": len(actual),
        "missing_from_manifest": sorted(actual - declared),
        "missing_from_archive": sorted(declared - actual),
    })
    mismatches = []
    for relative, expected in payload.items():
        candidate = root / relative
        safe = not Path(relative).is_absolute() and candidate.resolve().is_relative_to(root)
        if not safe or not candidate.is_file():
            mismatches.append(relative)
            continue
        expected = expected if isinstance(expected, dict) else {"sha256": expected}
        if expected.get("sha256") != file_hash(candidate):
            mismatches.append(relative)
            continue
        if "size" in expected and expected["size"] != candidate.stat().st_size:
            mismatches.append(relative)
    checks.add("archive.payload_hashes", not mismatches, mismatches)
    checks.add(
        "archive.payload_count",
        manifest.get("payload_file_count") == len(payload),
        manifest.get("payload_file_count"),
    )
    checks.add(
        "archive.manifest_excludes_self",
        manifest.get("manifest_excludes_self") is True
        and "archive_manifest.json" not in payload,
    )
    recorded_hash = manifest.get("archive_payload_manifest_sha256")
    checks.add(
        "archive.payload_manifest_hash",
        recorded_hash is None or recorded_hash == canonical_hash(payload),
        recorded_hash,
    )
    return {"present": True, "payload_count": len(payload)}


def verify(root: Path) -> dict:
    root = Path(root).resolve()
    checks = Checks()
    checks.add("results_directory", root.is_dir(), str(root))
    if not root.is_dir():
        return {
            "experiment_id": EXPERIMENT_ID,
            "experiment_name": EXPERIMENT_NAME,
            "inspected_directory": str(root),
            "check_only": True,
            "passed": False,
            "checks": checks.items,
            "failures": checks.failures,
        }

    checks.files(root, ROOT_FILES, "root.required_files")
    try:
        design = read_json(root / "experiment_design.json")
        condition_ids = {item.get("condition_id") for item in design.get("conditions", [])}
        checks.add(
            "gates.experiment_design",
            _identity_ok(design)
            and condition_ids == set(CONDITIONS)
            and design.get("model_root_seeds") == list(SEEDS),
            sorted(item for item in condition_ids if item),
        )
    except Exception as error:
        checks.add("gates.experiment_design", False, str(error))

    for filename, label in (
        ("data_contract.json", "data_contract"),
        ("baseline_parity.json", "multiclass_baseline_parity"),
        ("rng_reproducibility.json", "rng_reproducibility"),
    ):
        try:
            value = read_json(root / filename)
            checks.add(f"gates.{label}", _identity_ok(value) and value.get("passed") is True)
        except Exception as error:
            checks.add(f"gates.{label}", False, str(error))

    try:
        run_complete = read_json(root / "run_complete.json")
    except Exception as error:
        run_complete = {}
        checks.add("gates.run_complete", False, str(error))
    else:
        complete_conditions = set(
            run_complete.get("conditions", run_complete.get("condition_ids", []))
        )
        condition_ok = not complete_conditions or complete_conditions == set(CONDITIONS)
        checks.add(
            "gates.run_complete",
            _identity_ok(run_complete)
            and _passed_gate(run_complete)
            and condition_ok
            and run_complete.get("six_conditions_five_seeds_complete") is True
            and run_complete.get("all_models_reload_equal") is True
            and run_complete.get("old_directories_unchanged") is True,
            run_complete,
        )
    _verify_protected_gate(checks, root, run_complete)
    _verify_conditions(checks, root)
    archive = _verify_archive(checks, root)
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "inspected_directory": str(root),
        "check_only": True,
        "archive": archive,
        "passed": not checks.failures,
        "check_count": len(checks.items),
        "checks": checks.items,
        "failures": checks.failures,
    }


def _write_report(path: Path, report: dict, inspected: Path) -> None:
    path = path.resolve()
    if path == inspected or path.is_relative_to(inspected):
        raise ValueError("--output-json 必须位于被验目录之外")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="只读复核 Round 3A TMU 实验产物")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output-json",
        type=Path,
        help="可选报告路径；必须位于被验目录之外",
    )
    args = parser.parse_args()
    inspected = args.results_dir.resolve()
    report = verify(inspected)
    if args.output_json is not None:
        _write_report(args.output_json, report, inspected)
    print(
        f"Round 3A verification: {'PASS' if report['passed'] else 'FAIL'} "
        f"({report.get('check_count', 1)} checks)"
    )
    if report["failures"]:
        for failure in report["failures"]:
            print(f"- {failure}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
