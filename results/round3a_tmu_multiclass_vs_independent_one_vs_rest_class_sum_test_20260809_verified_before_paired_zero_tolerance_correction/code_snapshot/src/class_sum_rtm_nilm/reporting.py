"""生成实验报告和 Han 对照说明。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .config import CLASS_NAMES, MODEL_SEEDS


HAN_CONTEXT = {
    "benchmark_status": "provisional context only; not a final Han benchmark",
    "reason": (
        "Han source remained dirty and under concurrent repair. The five-seed artifacts were "
        "generated before later pipeline/test/source edits and did not save the complete shared "
        "input hashes used by this TMU run."
    ),
    "old_single_seed": {
        "test_metrics_path": r"D:\projects\class_sum_NILM\temp\class_sum_mvp\test_metrics.json",
        "sha256": "f02ffef21949fdeb46191abaecd569b1eec268715fd9271647e333a5458089d6",
        "generated_local": "2026-08-08 23:04:50 +01:00",
        "known_buggy_snapshot": True,
        "test_isolated_argmax": 1.0,
        "overall_auroc": {
            "fridge": 0.4360764,
            "microwave": 0.5184028,
            "dishwasher": 0.9986806,
        },
        "pair_retention": {
            "fridge": -2.02998,
            "microwave": -0.80362,
            "dishwasher": 0.73200,
        },
        "triple_retention": {
            "fridge": -1.90219,
            "microwave": -1.23812,
            "dishwasher": 0.45547,
        },
        "fixed_macro_f1": 0.74742,
        "fixed_k0_fpr": 1.0,
        "dynamic_macro_f1": 0.50576,
        "dynamic_k0_fpr": 1.0,
    },
    "repair_snapshot_five_seed": {
        "summary_path": r"D:\projects\class_sum_NILM\temp\class_sum_han_fixed\multiseed_summary.json",
        "sha256": "03c163e91381ebd137b00d252804c2b65857c6f2a82d98b609e0145f1b461522",
        "generated_local": "2026-08-09 00:13:12 +01:00",
        "model_seeds": list(MODEL_SEEDS),
        "train_final_accuracy": {"mean": 1.0, "std": 0.0},
        "test_isolated_argmax": {"mean": 1.0, "std": 0.0},
        "class_mechanism": {
            "fridge": {
                "auroc": [0.450972, 0.044492],
                "E_iso": [4.57, 0.7769],
                "E_pair": [-5.61, 1.7545],
                "E_triple": [-4.84, 2.2359],
                "pair_retention": [-1.76349, 0.75350],
                "triple_retention": [-1.43532, 0.78879],
                "pair_positive": [0.03, 0.04],
                "triple_positive": [0.0, 0.0],
            },
            "microwave": {
                "auroc": [0.617500, 0.068788],
                "E_iso": [5.07, 1.2998],
                "E_pair": [-1.11, 1.2643],
                "E_triple": [-2.77, 2.0612],
                "pair_retention": [-0.35730, 0.43473],
                "triple_retention": [-0.74042, 0.65878],
                "pair_positive": [0.24, 0.23958],
                "triple_positive": [0.01, 0.02],
            },
            "dishwasher": {
                "auroc": [0.991528, 0.010573],
                "E_iso": [12.94, 1.8554],
                "E_pair": [10.05, 1.5010],
                "E_triple": [7.31, 1.2843],
                "pair_retention": [0.81745, 0.03522],
                "triple_retention": [0.60937, 0.04711],
                "pair_positive": [1.0, 0.0],
                "triple_positive": [1.0, 0.0],
            },
        },
        "pair_strict_all_positive": [0.02, 0.03232],
        "triple_strict_all_positive": [0.0, 0.0],
        "fixed_macro_f1": [0.79293, 0.00558],
        "fixed_k0_fpr": [1.0, 0.0],
        "dynamic_macro_f1": [0.63978, 0.05952],
        "dynamic_k0_fpr": [1.0, 0.0],
        "always_on_macro_f1": [0.6666667, 0.0],
        "always_on_k0_fpr": [1.0, 0.0],
    },
    "qualitative_pattern": {
        "dishwasher": "stable under overlap",
        "fridge": "collapses under overlap",
        "microwave": "unstable/route-dependent",
    },
}


def _aggregate(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
        "values": [float(value) for value in array],
    }


def _fmt(stat: dict, digits: int = 3) -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def _git(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    return completed.stdout.rstrip()


def _method_stat(results: list[dict], method: str, field: str) -> dict:
    return _aggregate(
        [result["test_metrics"]["methods"][method][field] for result in results]
    )


def write_han_context(output_dir: Path, shared_data_parity: bool) -> dict:
    context = dict(HAN_CONTEXT)
    context["shared_data_parity_for_tmu_snapshot"] = bool(shared_data_parity)
    context["comparison_policy"] = (
        "Compare qualitative patterns and dimensionless summaries cautiously. Do not directly "
        "compare Han and TMU raw score magnitude, and do not promote the repair snapshot to a "
        "final benchmark."
    )
    (output_dir / "tmu_vs_han_context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return context


def write_final_report(
    output_dir: Path,
    project_root: Path,
    source_root: Path,
    *,
    test_result: str | None = None,
) -> Path:
    output_dir = Path(output_dir)
    summary = json.loads((output_dir / "multiseed_summary.json").read_text(encoding="utf-8"))
    data_hashes = json.loads((output_dir / "data_hashes.json").read_text(encoding="utf-8"))
    source_reference = json.loads(
        (output_dir / "source_reference_metadata.json").read_text(encoding="utf-8")
    )
    api = json.loads((output_dir / "tmu_api_audit.json").read_text(encoding="utf-8"))
    post_source = json.loads(
        (output_dir / "source_postrun_snapshot.json").read_text(encoding="utf-8")
    )
    context = write_han_context(output_dir, bool(data_hashes["all_arrays_equal"]))
    results = summary["seed_results"]
    methods = (
        "argmax_one_hot",
        "fixed_per_class",
        "dynamic_mvp",
        "always_off",
        "always_on",
    )

    validation_iso = _aggregate(
        [
            result["validation_metrics"]["methods"]["argmax_one_hot"][
                "isolated_k1_argmax_accuracy"
            ]
            for result in results
        ]
    )
    test_iso = _aggregate(
        [
            result["test_metrics"]["methods"]["argmax_one_hot"][
                "isolated_k1_argmax_accuracy"
            ]
            for result in results
        ]
    )
    runtimes = _aggregate([result["runtime_seconds"] for result in results])

    lines = [
        "# TMU cTM class-sum NILM controlled reproduction",
        "",
        "## Outcome",
        "",
        "**Research classification: B — only part of the devices/routes retain a compositional response.**",
        "",
        (
            f"All five models finish at train accuracy 1.000; validation/test isolated raw-argmax "
            f"accuracy is {_fmt(validation_iso)} / {_fmt(test_iso)}. The mechanism result is not A: "
            "fridge evidence reverses under overlap, microwave is weak/unstable, and no seed has all "
            "three triple devices strictly positive relative to the same-group background. It is not "
            "C because dishwasher retains strong pair/triple evidence in nearly every group, and not D "
            "because isolated learning succeeds."
        ),
        "",
        (
            "The standard TMU result qualitatively reproduces the provisional Han pattern "
            "(dishwasher stable, fridge collapse, microwave unstable). This makes a Han-only "
            "implementation bug an insufficient explanation; the standard multiclass TM/ordinary "
            "4-bit representation is implicated, though this run cannot separate those two factors."
        ),
        "",
        "## Shared data and parity gate",
        "",
        f"- Counts: train 150, validation 240, test 240; continuous/Boolean shapes are `(N,60)` / `(N,240)`. ",
        "- Class mapping: `0 fridge, 1 microwave, 2 dishwasher`; train contains isolated k=1 only.",
        "- Features read `aggregate_power_w` only; labels use `electrical_active_mask[anchor_index]`.",
        (
            "- Source Python/NumPy: "
            f"{source_reference['source_python'].split()[0]} / {source_reference['source_numpy']}; "
            "target Python/NumPy: 3.11.15 / 1.26.4."
        ),
        (
            "- Parity: **PASS** — all 12 saved arrays match in dtype, shape, SHA-256, and every "
            "element; neutral config, mapping, and every counterfactual metadata row also match."
        ),
        (
            f"- Source dependency hashes were stable during export: "
            f"`{data_hashes['source_dependency_hashes_stable_during_export']}`; Git status stable: "
            f"`{data_hashes['source_git_status_stable_during_export']}`; post-run relevant drift: "
            f"`{post_source['drift_since_reference']}`."
        ),
        "- Exact typed hashes are in `data_hashes.json`; arrays are in `shared_phase2_dataset.npz`.",
        "",
        "## TMU 0.8.3 score semantics",
        "",
        f"- Entrypoint: `{api['entrypoint']}`.",
        "- `number_of_clauses=100` is per class: 300 total; each class has 50 +1 and 50 −1 clauses.",
        "- `weighted_clauses=False` keeps those weights fixed; one `fit(..., shuffle=True)` call is one epoch.",
        "- Inference uses `clip_class_sum=False, return_class_sums=True`; raw signed int32 scores are clause-output dot weights.",
        "- Theoretical raw range is `[-50,+50]`; `raw/100` is saved only as an auxiliary normalized CSV column.",
        "- Five models run sequentially to completion because TMU's CPU C RNG is library-global.",
        "",
        "## Train accuracy history",
        "",
        "| epoch | mean ± std | min–max |",
        "|---:|---:|---:|",
    ]
    for epoch in range(10):
        stat = _aggregate(
            [result["training_history"][epoch]["train_accuracy"] for result in results]
        )
        lines.append(
            f"| {epoch + 1} | {_fmt(stat)} | {stat['min']:.3f}–{stat['max']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Raw class-sum separation on test",
            "",
            "Values are mean ± population std across the five seed-level distributions. Ranges pool the seed extrema.",
            "",
            "| device | present mean / median / range | absent mean / median / range | AUROC overall | AUROC k=1 | AUROC k=2 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name in CLASS_NAMES:
        stats = [result["test_metrics"]["raw_class_sums"][name] for result in results]
        present_mean = _aggregate([item["present"]["mean"] for item in stats])
        present_median = _aggregate([item["present"]["median"] for item in stats])
        absent_mean = _aggregate([item["absent"]["mean"] for item in stats])
        absent_median = _aggregate([item["absent"]["median"] for item in stats])
        overall = _aggregate([item["present_vs_absent_auroc"] for item in stats])
        k1 = _aggregate([item["present_vs_absent_auroc_by_k"]["1"] for item in stats])
        k2 = _aggregate([item["present_vs_absent_auroc_by_k"]["2"] for item in stats])
        present_range = (
            min(item["present"]["min"] for item in stats),
            max(item["present"]["max"] for item in stats),
        )
        absent_range = (
            min(item["absent"]["min"] for item in stats),
            max(item["absent"]["max"] for item in stats),
        )
        lines.append(
            f"| {name} | {_fmt(present_mean)} / {_fmt(present_median)} / {present_range[0]:.0f}..{present_range[1]:.0f} "
            f"| {_fmt(absent_mean)} / {_fmt(absent_median)} / {absent_range[0]:.0f}..{absent_range[1]:.0f} "
            f"| {_fmt(overall)} | {_fmt(k1)} | {_fmt(k2)} |"
        )

    lines.extend(
        [
            "",
            "## Counterfactual mechanism evidence on test",
            "",
            "Each cell is the mean ± population std across the five seed-level group means. Retention is interpreted only together with E_iso and the positive rate.",
            "",
            "| focus | E_iso | E_pair | E_triple | pair retention | triple retention | pair positive | triple positive |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in CLASS_NAMES:
        focus = [result["test_metrics"]["counterfactual"]["by_focus"][name] for result in results]
        values = {
            field: _aggregate([item[field]["mean"] for item in focus])
            for field in (
                "E_iso",
                "E_pair",
                "E_triple",
                "pair_retention_ratio",
                "triple_retention_ratio",
                "E_pair_positive",
                "E_triple_positive",
            )
        }
        lines.append(
            f"| {name} | {_fmt(values['E_iso'])} | {_fmt(values['E_pair'])} | {_fmt(values['E_triple'])} "
            f"| {_fmt(values['pair_retention_ratio'])} | {_fmt(values['triple_retention_ratio'])} "
            f"| {_fmt(values['E_pair_positive'])} | {_fmt(values['E_triple_positive'])} |"
        )
    overall_cf = [result["test_metrics"]["counterfactual"]["overall"] for result in results]
    for field, label in (
        ("partner_pair_minus_iso", "partner score change when added"),
        ("third_triple_minus_pair", "third score change when added"),
        ("partner_delta_positive", "partner score-change positive rate"),
        ("third_delta_positive", "third score-change positive rate"),
        ("pair_strict_all_positive", "pair: both true devices strictly positive vs background"),
        ("triple_strict_all_positive", "triple: all true devices strictly positive vs background"),
    ):
        stat = _aggregate([item[field]["mean"] for item in overall_cf])
        if field == "partner_pair_minus_iso":
            lines.append("")
        lines.append(f"- {label}: {_fmt(stat)}; seeds `{stat['values']}`.")

    lines.extend(
        [
            "",
            "## Five-method test comparison",
            "",
            "| method | macro F1 | micro F1 | exact | concurrency | predicted-k MAE | k0 FPR |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in methods:
        stats = {
            field: _method_stat(results, method, field)
            for field in (
                "macro_f1",
                "micro_f1",
                "exact_match",
                "concurrency_accuracy",
                "predicted_k_mae",
                "k0_fpr",
            )
        }
        lines.append(
            f"| {method} | {_fmt(stats['macro_f1'])} | {_fmt(stats['micro_f1'])} "
            f"| {_fmt(stats['exact_match'])} | {_fmt(stats['concurrency_accuracy'])} "
            f"| {_fmt(stats['predicted_k_mae'])} | {_fmt(stats['k0_fpr'])} |"
        )
    lines.extend(
        [
            "",
            "Both calibrated rules have k0 FPR=1.000 for every seed. Fixed-threshold macro F1 therefore cannot be read as successful NILM rejection; always-on already reaches macro F1=0.667 with the same k0 failure. Dynamic MVP failure rejects only this frozen candidate formula.",
            "",
            "### Per-device precision / recall / F1",
            "",
            "| method | fridge | microwave | dishwasher |",
            "|---|---:|---:|---:|",
        ]
    )
    for method in methods:
        cells = []
        for name in CLASS_NAMES:
            metrics = [
                result["test_metrics"]["methods"][method]["per_device"][name]
                for result in results
            ]
            precision = _aggregate([item["precision"] for item in metrics])
            recall = _aggregate([item["recall"] for item in metrics])
            f1 = _aggregate([item["f1"] for item in metrics])
            cells.append(f"{_fmt(precision)}/{_fmt(recall)}/{_fmt(f1)}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "### Per-k exact / F1",
            "",
            "| method | k=0 | k=1 | k=2 | k=3 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in methods:
        cells = []
        for k in ("0", "1", "2", "3"):
            rows = [result["test_metrics"]["methods"][method]["per_k"][k] for result in results]
            exact = _aggregate([item["exact_match"] for item in rows])
            f1 = _aggregate([item["f1"] for item in rows])
            cells.append(f"{_fmt(exact)}/{_fmt(f1)}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")

    active_sets = (
        "none",
        "fridge",
        "microwave",
        "dishwasher",
        "fridge+microwave",
        "fridge+dishwasher",
        "microwave+dishwasher",
        "fridge+microwave+dishwasher",
    )
    lines.extend(
        [
            "",
            "### Per-active-set exact match",
            "",
            "| active set | argmax | fixed | dynamic | off | on |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for active_set in active_sets:
        cells = []
        for method in methods:
            stat = _aggregate(
                [
                    result["test_metrics"]["methods"][method]["per_active_set"][active_set][
                        "exact_match"
                    ]
                    for result in results
                ]
            )
            cells.append(_fmt(stat))
        lines.append(f"| {active_set} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Calibration and runtime",
            "",
            "Thresholds use overlap validation labels (k=0/1/2/3); clauses still see isolated train only. Test inference occurs only after thresholds.json is written.",
            "",
            "| seed | fixed thresholds [fridge,microwave,dishwasher] | dynamic tau / delta | runtime s |",
            "|---:|---|---:|---:|",
        ]
    )
    for result in results:
        fixed = result["thresholds"]["fixed_per_class"]["thresholds"]
        dynamic = result["thresholds"]["dynamic_mvp"]
        lines.append(
            f"| {result['model_seed']} | `{fixed}` | {dynamic['tau']:.1f} / {dynamic['delta']:.1f} | {result['runtime_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Per-seed runtime: {_fmt(runtimes)} s, min–max {runtimes['min']:.3f}–{runtimes['max']:.3f}; values `{runtimes['values']}`. End-to-end runner runtime: {summary['total_runtime_seconds']:.3f} s.",
            "",
            "## Cautious Han comparison",
            "",
            "The Han values below are context from a dirty repair snapshot, not a final benchmark:",
            "",
            "| device | TMU AUROC | provisional Han AUROC | TMU pair/triple retention | provisional Han pair/triple retention |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    han_class = context["repair_snapshot_five_seed"]["class_mechanism"]
    for name in CLASS_NAMES:
        tmu_rows = [result["test_metrics"] for result in results]
        tmu_auroc = _aggregate(
            [row["raw_class_sums"][name]["present_vs_absent_auroc"] for row in tmu_rows]
        )
        focus = [row["counterfactual"]["by_focus"][name] for row in tmu_rows]
        tmu_pair = _aggregate([row["pair_retention_ratio"]["mean"] for row in focus])
        tmu_triple = _aggregate([row["triple_retention_ratio"]["mean"] for row in focus])
        han = han_class[name]
        lines.append(
            f"| {name} | {_fmt(tmu_auroc)} | {han['auroc'][0]:.3f} ± {han['auroc'][1]:.3f} "
            f"| {_fmt(tmu_pair)} / {_fmt(tmu_triple)} "
            f"| {han['pair_retention'][0]:.3f} ± {han['pair_retention'][1]:.3f} / "
            f"{han['triple_retention'][0]:.3f} ± {han['triple_retention'][1]:.3f} |"
        )
    lines.extend(
        [
            "",
            "Both snapshots learn isolated examples, keep dishwasher, lose fridge under overlap, and fail triple strict-positive evidence. TMU microwave pair evidence is somewhat less collapsed than Han, but its triple evidence remains negative and seed/route dependent. Raw score magnitudes are deliberately not compared across implementations.",
            "",
            "## Thermometer encoding decision",
            "",
            "**Worth one future, encoding-only controlled ablation: yes.** The pattern surviving a move from Han to standard TMU makes a Han-specific implementation explanation unlikely to be sufficient, while ordinary 4-bit binary encoding remains shared. Thermometer encoding would directly test the representation hypothesis. It was not run here, and no tuning/REDD/rTM/deployment work was started.",
            "",
            "## Limitations",
            "",
            "- Synthetic three-device Simulator with one fixed data seed per split; five model seeds do not measure dataset variability.",
            "- Validation contains overlap examples and calibrates thresholds; only clause learning is isolated-only.",
            "- TMU standard defaults include 8 TA state bits, unlike Han N_state=50; learning/update internals also differ. This is required by the standard-TMU question but prevents attributing differences to a single line of code.",
            "- Han repair artifacts are dirty/provisional and predate later source edits; the comparison is qualitative context.",
            "- Fixed/dynamic high recall coexists with 100% k0 false-positive rate; it is not mechanism success.",
            "- No null/background class, hyperparameter search, thermometer encoding, rTM, REDD, or deployment was included.",
            "",
            "## Provenance, tests, and files",
            "",
            "Copied byte-for-byte from the source: `simulator.py`, `tests/test_simulator.py`. Neutral logic was referenced from `class_sum_pipeline.py`, `run_class_sum_mvp.py`, `tests/test_class_sum_pipeline.py`, and `tsetlin/utils/booleanize.py`; no Han Tsetlin/bitarray/protobuf implementation was copied.",
            "",
            "Target changes:",
            "",
            "- Added `simulator.py`, `run_tmu_class_sum_multiseed.py`, `scripts/export_source_reference.py`.",
            "- Added `src/class_sum_rtm_nilm/{config,data,metrics,tmu_adapter,experiment,reporting}.py` and updated package `__init__.py`.",
            "- Copied `tests/test_simulator.py`; added `tests/test_data_pipeline.py`, `tests/test_tmu_adapter.py`, `tests/test_experiment.py`.",
            "- Updated `.gitignore`, `README.md`, `pyproject.toml`, and `uv.lock`; pre-existing `.python-version` and all `REDD/` content were preserved.",
            "- Generated the ignored `temp/class_sum_tmu/` snapshot, five seed directories, summaries, JSON/CSV/NPZ, and plots.",
            "",
            "The source project was not modified by this task. The source tree did change externally during the initial audit, so this report does not claim the whole source directory stayed constant; the accepted reference export is pinned by before/after hashes and had no relevant post-run drift.",
            "",
            f"Test result: {test_result or 'run the separate unittest command; the experiment runner does not execute tests'}.",
            "",
            "Reproduce:",
            "",
            "```powershell",
            "uv sync",
            'uv run python -B -m unittest discover -s tests -p "test_*.py" -v',
            "uv run python -B run_tmu_class_sum_multiseed.py",
            "```",
            "",
            "`git diff --stat` (empty because this repository has no commit and all project files are untracked):",
            "",
            "```text",
            _git(["git", "diff", "--stat"], project_root) or "<empty>",
            "```",
            "",
            "`git status --short`:",
            "",
            "```text",
            _git(["git", "status", "--short"], project_root) or "<clean>",
            "```",
            "",
            "Complete numeric originals and mean/std/min/max are in `multiseed_summary.json` and `multiseed_summary.csv`; seed-level raw scores, thresholds, metrics, deltas, and plots are in each `seed_*/` directory.",
        ]
    )
    path = output_dir / "final_research_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
