"""归档 encoding 消融结果与对应代码。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "temp" / "class_sum_tmu_encoding_ablation"
DEFAULT_DESTINATION = (
    PROJECT_ROOT / "results" / "phase2_tmu_encoding_ablation_20260809_verified"
)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_records(root: Path) -> dict[str, dict]:
    return {
        path.relative_to(root).as_posix(): {
            "size": path.stat().st_size,
            "sha256": file_hash(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def canonical_hash(value: object) -> str:
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def code_files() -> list[Path]:
    files = [
        PROJECT_ROOT / name
        for name in (
            ".python-version",
            "README.md",
            "pyproject.toml",
            "uv.lock",
            "simulator.py",
            "run_tmu_class_sum_multiseed.py",
            "run_tmu_encoding_ablation.py",
        )
    ]
    for folder in ("src", "scripts", "tests"):
        files.extend((PROJECT_ROOT / folder).rglob("*.py"))
    return sorted(set(files))


def archive(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    if not (source / "run_complete.json").is_file():
        raise FileNotFoundError("源结果目录没有 run_complete.json")
    if destination.exists():
        raise FileExistsError(f"归档已存在，拒绝覆盖: {destination}")

    source_records = file_records(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    copied_records = file_records(destination)
    if source_records != copied_records:
        raise RuntimeError("结果目录复制后 hash 不一致")

    snapshot = destination / "code_snapshot"
    for path in code_files():
        target = snapshot / path.relative_to(PROJECT_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)

    parity = {
        "source": str(source),
        "archive": str(destination),
        "file_count": len(source_records),
        "bytes": sum(item["size"] for item in source_records.values()),
        "manifest_sha256": canonical_hash(source_records),
        "all_files_equal": True,
        "files": source_records,
    }
    (destination / "source_to_archive_parity.json").write_text(
        json.dumps(parity, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destination / "ARCHIVE_README.md").write_text(
        "# TMU encoding-only 消融归档\n\n"
        "完整实验结果来自 `temp/class_sum_tmu_encoding_ablation`。\n\n"
        "本归档在正式训练结束后只重算了派生报告，补入 `E_iso > 0`、"
        "route strict、paired prediction、per-k 与 runtime 表；没有重训模型。\n\n"
        "原始首次归档 `results/phase2_tmu_encoding_ablation_20260809` 保留不变。"
        "稳定 baseline 归档位于 `results/phase2_tmu_multiclass_20260809`。\n\n"
        "`code_snapshot/` 保存本轮 runner、处理逻辑、测试与依赖锁；"
        "`source_to_archive_parity.json` 保存源结果逐文件 hash。\n",
        encoding="utf-8",
    )

    payload = file_records(destination)
    manifest = {
        "kind": "phase2-tmu-encoding-ablation",
        "training_repeated_for_report_revision": False,
        "source_result_manifest_sha256": parity["manifest_sha256"],
        "source_result_file_count": parity["file_count"],
        "source_result_bytes": parity["bytes"],
        "code_snapshot_file_count": len(code_files()),
        "archive_payload_manifest_sha256": canonical_hash(payload),
        "archive_payload_files": payload,
        "commands": {
            "experiment": "uv run python -B run_tmu_encoding_ablation.py",
            "report_only": "uv run python -B run_tmu_encoding_ablation.py --summarize-existing",
            "tests": "uv run python -B -m unittest discover -s tests -p test_*.py -v",
            "verification": "uv run python -B scripts/verify_encoding_results.py",
        },
    }
    (destination / "archive_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="归档 encoding 消融")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    result = archive(args.source, args.destination)
    print(
        f"archive: {args.destination.resolve()} "
        f"({result['source_result_file_count']} result files)"
    )


if __name__ == "__main__":
    main()
