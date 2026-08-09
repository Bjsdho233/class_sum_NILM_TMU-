# Standard TMU class-sum NILM reproduction

This project is a controlled reproduction of the Phase 2 class-sum NILM experiment with one standard TMU 0.8.3 three-class `TMClassifier`. It copies only the source Simulator and neutral data/evaluation contract; it does not import Han's Tsetlin implementation, use one-vs-rest models, add a background class, tune hyperparameters, or touch REDD.

The formal run first regenerates a source-environment reference outside the read-only source tree, verifies dtype/shape/element/hash/config/metadata parity, and only then trains seeds 4001–4005 sequentially.

```powershell
uv sync
uv run python -B -m unittest discover -s tests -p "test_*.py" -v
uv run python -B run_tmu_class_sum_multiseed.py
```

Missing `pycuda` warnings are expected: the fixed configuration uses `platform="CPU"`. Results are written to `temp/class_sum_tmu/`; the human-readable conclusion is `temp/class_sum_tmu/final_research_report.md`, and all seed originals plus mean/std/min/max are in `multiseed_summary.json` and `.csv`.

The source project is `D:\projects\class_sum_NILM` and is treated as read-only. The reference exporter rejects output paths inside that tree and disables bytecode generation.
