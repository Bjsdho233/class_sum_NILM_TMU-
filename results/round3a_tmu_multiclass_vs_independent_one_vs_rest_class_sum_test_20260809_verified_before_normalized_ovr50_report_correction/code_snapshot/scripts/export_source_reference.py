"""从源流程导出参考数组。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True


RELEVANT_FILES = (
    "simulator.py",
    "class_sum_pipeline.py",
    "run_class_sum_mvp.py",
    "tests/test_simulator.py",
    "tests/test_class_sum_pipeline.py",
    "tsetlin/utils/booleanize.py",
)


def file_hashes(root: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in RELEVANT_FILES
    }


def git_status(root: Path) -> dict:
    completed = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == source or source in output_dir.parents:
        raise ValueError("reference output must be outside the read-only source project")
    before = file_hashes(source)
    status_before = git_status(source)
    sys.path.insert(0, str(source))
    import class_sum_pipeline as source_pipeline

    config = source_pipeline.make_config()
    traces = source_pipeline.generate_traces(config)
    datasets, encoder = source_pipeline.prepare_data(
        traces, config["window"], int(config["preprocessor"]["n_bit"])
    )
    after = file_hashes(source)
    status_after = git_status(source)
    if before != after:
        raise RuntimeError("source files changed while reference arrays were being generated")
    arrays = {
        "X_train": np.ascontiguousarray(datasets["train"]["encoded"], dtype=np.uint32),
        "y_train": np.ascontiguousarray(datasets["train"]["class_ids"], dtype=np.uint32),
        "Y_train": np.ascontiguousarray(datasets["train"]["labels"], dtype=np.uint32),
        "X_validation": np.ascontiguousarray(
            datasets["validation"]["encoded"], dtype=np.uint32
        ),
        "Y_validation": np.ascontiguousarray(
            datasets["validation"]["labels"], dtype=np.uint32
        ),
        "X_test": np.ascontiguousarray(datasets["test"]["encoded"], dtype=np.uint32),
        "Y_test": np.ascontiguousarray(datasets["test"]["labels"], dtype=np.uint32),
        "train_continuous": np.asarray(datasets["train"]["continuous"], dtype=np.float64),
        "validation_continuous": np.asarray(
            datasets["validation"]["continuous"], dtype=np.float64
        ),
        "test_continuous": np.asarray(datasets["test"]["continuous"], dtype=np.float64),
        "encoder_mean": np.asarray(encoder["mean"], dtype=np.float64),
        "encoder_std": np.asarray(encoder["std"], dtype=np.float64),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "source_reference_arrays.npz", **arrays)
    metadata = {
        "source_root": str(source),
        "source_files_sha256_before": before,
        "source_files_sha256_after": after,
        "source_files_stable_during_export": before == after,
        "source_git_status_before": status_before,
        "source_git_status_after": status_after,
        "source_git_status_stable_during_export": status_before == status_after,
        "source_python": sys.version,
        "source_numpy": np.__version__,
        "class_mapping": source_pipeline.CLASS_TO_ID,
        "config": config,
        "counterfactual_metadata": {
            split: dataset["info"] for split, dataset in datasets.items()
        },
    }
    (output_dir / "source_reference_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
