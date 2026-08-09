# TMU encoding-only 消融归档

完整实验结果来自 `temp/class_sum_tmu_encoding_ablation`。

本归档在正式训练结束后只重算了派生报告，补入 `E_iso > 0`、route strict、paired prediction、per-k 与 runtime 表；没有重训模型。

原始首次归档 `results/phase2_tmu_encoding_ablation_20260809` 保留不变。稳定 baseline 归档位于 `results/phase2_tmu_multiclass_20260809`。

`code_snapshot/` 保存本轮 runner、处理逻辑、测试与依赖锁；`source_to_archive_parity.json` 保存源结果逐文件 hash。
