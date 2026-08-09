# TMU Phase 2 实验归档

运行日期：2026-08-09

这份目录原样保留 `temp/class_sum_tmu` 的正式五 seed 结果。复制时共 82 个文件、5,357,604 字节，逐文件 SHA-256 一致。归档后新增了本说明文件。

主要入口：

- `final_research_report.md`：研究结论和限制
- `multiseed_summary.json`：完整五 seed 指标
- `multiseed_summary.csv`：便于论文制表的扁平结果
- `data_hashes.json`、`data_parity.json`：共享数据与源参考校验
- `shared_phase2_dataset.npz`：实验输入快照
- `seed_4001` 至 `seed_4005`：各 seed 原始结果

复现命令：

```powershell
uv run python -B run_tmu_class_sum_multiseed.py
```

后续实验使用新的日期目录，不覆盖本次结果。本次正式运行完成后，代码只调整过注释，没有改实验逻辑。
