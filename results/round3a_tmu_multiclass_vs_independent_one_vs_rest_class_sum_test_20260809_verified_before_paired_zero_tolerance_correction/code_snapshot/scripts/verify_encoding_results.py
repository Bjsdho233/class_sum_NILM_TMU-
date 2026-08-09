"""独立复核 encoding 消融产物。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True

from class_sum_rtm_nilm.config import CLASS_NAMES, MODEL_SEEDS
from class_sum_rtm_nilm.data import write_json
from class_sum_rtm_nilm.metrics import apply_fixed


ENCODINGS = {
    "binary4_reference": 240,
    "thermometer4_feature_matched": 240,
    "thermometer15_level_matched": 900,
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: object) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def encoding_manifest(output_dir: Path) -> dict[str, str]:
    files = []
    for encoding in ENCODINGS:
        files.extend((output_dir / encoding).rglob("*"))
    return {
        path.relative_to(output_dir).as_posix(): file_hash(path)
        for path in sorted(files)
        if path.is_file()
    }


def close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


def delta_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == "test"]


def verify(output_dir: Path, baseline_dir: Path) -> dict:
    output_dir = output_dir.resolve()
    baseline_dir = baseline_dir.resolve()
    parity = read_json(output_dir / "baseline_parity.json")
    rng = read_json(output_dir / "rng_reproducibility.json")
    baseline_audit = read_json(output_dir / "baseline_audit.json")
    with np.load(output_dir / "shared_continuous_dataset.npz", allow_pickle=False) as data:
        test_labels = data["Y_test"]
    true_k = test_labels.sum(axis=1)
    isolated = true_k == 1
    background = true_k == 0

    report = {
        "baseline_parity": bool(parity["passed"]),
        "rng_reproducibility": bool(rng["passed"]),
        "baseline_files_unchanged": {},
        "encodings": {},
    }
    for name, expected in baseline_audit["root_files_sha256"].items():
        report["baseline_files_unchanged"][name] = (
            file_hash(baseline_dir / name) == expected
        )
    for seed, audit in baseline_audit["seeds"].items():
        for name, expected in audit["files_sha256"].items():
            key = f"seed_{seed}/{name}"
            report["baseline_files_unchanged"][key] = (
                file_hash(baseline_dir / key) == expected
            )

    for encoding, width in ENCODINGS.items():
        variant_dir = output_dir / encoding
        variant_summary = read_json(variant_dir / "multiseed_summary.json")
        with np.load(variant_dir / "encoded_dataset.npz", allow_pickle=False) as archive:
            encoded_checks = {
                split: {
                    "shape": list(archive[f"X_{split}"].shape),
                    "dtype": str(archive[f"X_{split}"].dtype),
                    "binary": bool(np.isin(archive[f"X_{split}"], (0, 1)).all()),
                    "valid": bool(
                        archive[f"X_{split}"].dtype == np.uint32
                        and archive[f"X_{split}"].shape[1] == width
                        and np.isin(archive[f"X_{split}"], (0, 1)).all()
                    ),
                }
                for split in ("train", "validation", "test")
            }
        seed_checks = {}
        for seed in MODEL_SEEDS:
            seed_dir = variant_dir / f"seed_{seed}"
            result = read_json(seed_dir / "seed_result.json")
            thresholds = read_json(seed_dir / "thresholds.json")
            with np.load(seed_dir / "raw_class_sums.npz", allow_pickle=False) as raw:
                prediction = raw["test_prediction"]
                class_sums = raw["test_class_sums"]
            isolated_accuracy = float(
                np.mean(prediction[isolated] == np.argmax(test_labels[isolated], axis=1))
            )
            fixed = apply_fixed(class_sums, thresholds["fixed_per_class"])
            fixed_k0_fpr = float(np.mean(fixed[background].sum(axis=1) > 0))
            rows = delta_rows(seed_dir / "counterfactual_deltas.csv")
            pair_strict = float(
                np.mean([int(row["pair_strict_all_positive"]) for row in rows])
            )
            triple_strict = float(
                np.mean([int(row["triple_strict_all_positive"]) for row in rows])
            )
            saved = result["test_metrics"]
            model = seed_dir / "model.pkl"
            model_artifact = result["model_artifact"]
            seed_checks[str(seed)] = {
                "raw_shape_dtype": bool(
                    class_sums.shape == (240, len(CLASS_NAMES))
                    and class_sums.dtype == np.int32
                ),
                "isolated_argmax_equal": close(
                    isolated_accuracy,
                    saved["methods"]["argmax_one_hot"][
                        "isolated_k1_argmax_accuracy"
                    ],
                ),
                "fixed_k0_fpr_equal": close(
                    fixed_k0_fpr,
                    saved["methods"]["fixed_per_class"]["k0_fpr"],
                ),
                "pair_strict_equal": close(
                    pair_strict,
                    saved["counterfactual"]["overall"][
                        "pair_strict_all_positive"
                    ]["mean"],
                ),
                "triple_strict_equal": close(
                    triple_strict,
                    saved["counterfactual"]["overall"][
                        "triple_strict_all_positive"
                    ]["mean"],
                ),
                "model_present": model.is_file(),
                "model_hash_equal": bool(
                    model.is_file() and file_hash(model) == model_artifact["sha256"]
                ),
                "model_reload_equal": bool(
                    model_artifact["reload_raw_class_sums_equal"]
                ),
                "encoder_config_present": (seed_dir / "encoder_config.json").is_file(),
            }
        report["encodings"][encoding] = {
            "feature_width": width,
            "worker_runtime_seconds": variant_summary["total_runtime_seconds"],
            "seed_runtime_seconds": {
                str(item["model_seed"]): item["runtime_seconds"]
                for item in variant_summary["seed_results"]
            },
            "encoded_arrays": encoded_checks,
            "seeds": seed_checks,
        }

    revision = read_json(output_dir / "report_revision.json")
    manifest = encoding_manifest(output_dir)
    summary = read_json(output_dir / "encoding_summary.json")["summary_rows"]
    iso_positive = [
        row
        for row in summary
        if row["split"] == "test" and row["metric"] == "E_iso_positive"
    ]
    report["derived_report"] = {
        "training_repeated": revision["training_repeated"],
        "frozen_file_count_equal": len(manifest) == revision["frozen_file_count"],
        "frozen_manifest_equal": (
            canonical_hash(manifest) == revision["frozen_manifest_sha256"]
        ),
        "isolated_positive_rows_present": len(iso_positive) == len(ENCODINGS) * 4,
        "strict_route_table_present": "Route-level strict joint evidence"
        in (output_dir / "final_report.md").read_text(encoding="utf-8"),
    }

    booleans = [report["baseline_parity"], report["rng_reproducibility"]]
    booleans.extend(report["baseline_files_unchanged"].values())
    for encoding in report["encodings"].values():
        booleans.extend(item["valid"] for item in encoding["encoded_arrays"].values())
        for seed in encoding["seeds"].values():
            booleans.extend(seed.values())
    booleans.extend(
        value is False if key == "training_repeated" else value
        for key, value in report["derived_report"].items()
    )
    report["passed"] = bool(all(booleans))
    write_json(output_dir / "independent_verification.json", report)
    if not report["passed"]:
        raise RuntimeError("encoding 产物独立复核失败")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="复核 encoding 消融产物")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("temp/class_sum_tmu_encoding_ablation"),
    )
    parser.add_argument(
        "--baseline-dir", type=Path, default=Path("temp/class_sum_tmu")
    )
    args = parser.parse_args()
    report = verify(args.output_dir, args.baseline_dir)
    print(f"verification: {'PASS' if report['passed'] else 'FAIL'}")


if __name__ == "__main__":
    main()
