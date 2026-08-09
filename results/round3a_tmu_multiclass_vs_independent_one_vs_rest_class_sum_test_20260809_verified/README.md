# Round 3A — TMU multiclass versus independent one-vs-rest class-sum test

This directory preserves the six-condition, five-root-seed objective ablation with frozen data and multiclass references.

- Scientific report: `final_report.md`
- Machine-readable summary: `objective_summary.json`
- Raw paired rows: `paired_comparison.csv`
- Reproduce: `uv run python -B run_tmu_objective_ablation.py`
- Verify: `uv run python -B scripts/verify_round3a_results.py --results-dir D:\projects\class_sum_rTM_NILM\temp\round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809`

Primary mechanism score is OVR class-1 `S_present`; binary margin is secondary and is never substituted for raw class-sum evidence.
