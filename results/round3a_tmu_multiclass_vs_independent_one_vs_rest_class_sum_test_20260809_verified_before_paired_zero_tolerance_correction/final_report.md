# Round 3A — TMU multiclass versus independent one-vs-rest class-sum test

## Gates

- Frozen source: `D:\projects\class_sum_rTM_NILM\results\phase2_tmu_encoding_ablation_20260809_verified`.
- Tests: 74 passed; return code 0.
- Data/hash parity: `True`.
- Frozen multiclass parity: `True`.
- Independent-process RNG order/repeat parity: `True`.
- Six conditions × five root seeds complete: `True`.
- Protected baseline/result directories unchanged: `True`.

数据直接加载冻结的 150 条 isolated train、240 条 validation 和 240 条 test；未重建 simulator 数据。两个 multiclass 条件严格复用冻结五-seed模型与 raw sums，没有重训。OVR 的每个 condition × root seed × device 使用独立 Python 进程，10 epochs 完整训练，不交错 epoch。

## Conditions and resources

| Human-readable condition | models | clauses/class | total class clauses | rows/model/epoch | rows/ensemble/epoch | seed runtime mean±SD | model bytes mean±SD | sum of five seed runtimes |
|---|---|---|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | 1 | 100 | 300 | 150 | 150 | 0.466 ± 0.011 | 1.00 ± 0.00 MiB | 2.330s |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | 1 | 100 | 300 | 150 | 150 | 0.451 ± 0.010 | 1.00 ± 0.00 MiB | 2.253s |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | 3 | 100 | 600 | 150 | 450 | 0.886 ± 0.020 | 2.01 ± 0.00 MiB | 4.431s |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | 3 | 100 | 600 | 150 | 450 | 0.873 ± 0.059 | 2.01 ± 0.00 MiB | 4.366s |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | 3 | 50 | 300 | 150 | 450 | 0.830 ± 0.029 | 1.05 ± 0.00 MiB | 4.151s |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | 3 | 50 | 300 | 150 | 450 | 0.790 ± 0.021 | 1.05 ± 0.00 MiB | 3.950s |

Multiclass runtime 是冻结实验记录；OVR seed runtime 是三台 detector runtime 之和。每个 condition 的当前 runner wall time 另存在 `condition_summary.json`。

## OVR isolated implementation gate

| Human-readable condition | device | final train accuracy | validation k=1 margin AUROC | validation k=1 S_present AUROC | AUROC gate roots | reload parity roots |
|---|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | fridge | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.993 ± 0.008 | 5/5 | 5/5 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | microwave | 1.000 ± 0.000 | 0.984 ± 0.012 | 0.952 ± 0.041 | 5/5 | 5/5 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | dishwasher | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.974 ± 0.032 | 5/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | fridge | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.001 | 5/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | microwave | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 5/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | dishwasher | 1.000 ± 0.000 | 1.000 ± 0.001 | 0.999 ± 0.001 | 5/5 | 5/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | fridge | 1.000 ± 0.000 | 0.978 ± 0.019 | 0.944 ± 0.033 | 5/5 | 5/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | microwave | 0.996 ± 0.008 | 0.944 ± 0.013 | 0.897 ± 0.042 | 3/5 | 5/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | dishwasher | 0.999 ± 0.003 | 0.983 ± 0.029 | 0.954 ± 0.035 | 4/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | fridge | 0.996 ± 0.003 | 0.996 ± 0.006 | 0.979 ± 0.020 | 5/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | microwave | 0.996 ± 0.003 | 0.996 ± 0.005 | 0.991 ± 0.005 | 5/5 | 5/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | dishwasher | 0.997 ± 0.005 | 0.995 ± 0.005 | 0.985 ± 0.010 | 5/5 | 5/5 |

OVR100 的有效性门槛是每台 detector 在每个 root seed 上 validation k=1 target-vs-rest margin AUROC ≥ 0.95。OVR50 同样完整保留结果，但不决定整轮有效性。

## Primary raw class-sum mechanism: S_present

| Human-readable condition | P(E_iso>0) | pair strict | triple strict |
|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | 0.950 ± 0.046 | 0.053 ± 0.016 | 0.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | 0.720 ± 0.029 | 0.303 ± 0.022 | 0.000 ± 0.000 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | 0.943 ± 0.017 | 0.117 ± 0.126 | 0.047 ± 0.093 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | 0.720 ± 0.019 | 0.287 ± 0.057 | 0.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | 0.820 ± 0.062 | 0.020 ± 0.032 | 0.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | 0.667 ± 0.018 | 0.207 ± 0.076 | 0.000 ± 0.000 |

| Human-readable condition | device | E_iso | E_pair | E_triple | pair retention median | triple retention median |
|---|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | fridge | 4.110 ± 0.793 | -3.770 ± 0.698 | -3.040 ± 1.061 | -0.443 ± 0.191 | -0.793 ± 0.392 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | microwave | 4.710 ± 0.673 | 0.260 ± 0.348 | -0.730 ± 0.240 | 0.033 ± 0.067 | -0.114 ± 0.061 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | dishwasher | 10.040 ± 2.022 | 7.400 ± 1.646 | 5.010 ± 1.746 | 0.819 ± 0.096 | 0.528 ± 0.112 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | fridge | 0.310 ± 0.265 | -12.340 ± 1.705 | -9.710 ± 2.535 | -7.777 ± 5.013 | -6.000 ± 3.450 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | microwave | 12.050 ± 2.350 | 7.340 ± 2.274 | 4.870 ± 2.947 | 0.587 ± 0.118 | 0.421 ± 0.194 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | dishwasher | 15.360 ± 3.722 | 11.150 ± 2.558 | 7.110 ± 2.211 | 0.950 ± 0.047 | 0.452 ± 0.139 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | fridge | 3.850 ± 0.749 | -3.570 ± 1.131 | -1.700 ± 1.304 | -0.521 ± 0.419 | -0.560 ± 0.553 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | microwave | 3.800 ± 0.837 | -0.380 ± 1.197 | -1.570 ± 2.789 | 0.029 ± 0.131 | -0.405 ± 0.685 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | dishwasher | 9.060 ± 1.093 | 6.900 ± 1.188 | 4.930 ± 1.222 | 0.782 ± 0.172 | 0.556 ± 0.113 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | fridge | 0.290 ± 0.159 | -12.400 ± 1.027 | -9.360 ± 1.562 | -6.500 ± 2.349 | -4.667 ± 1.900 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | microwave | 14.380 ± 3.532 | 8.890 ± 3.950 | 5.940 ± 4.361 | 0.639 ± 0.154 | 0.398 ± 0.189 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | dishwasher | 13.640 ± 2.759 | 10.850 ± 1.637 | 8.160 ± 1.257 | 0.955 ± 0.056 | 0.602 ± 0.098 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | fridge | 2.170 ± 0.406 | -1.310 ± 0.452 | -0.500 ± 0.528 | -0.100 ± 0.133 | -0.137 ± 0.195 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | microwave | 1.430 ± 0.404 | -0.120 ± 0.326 | -0.240 ± 0.224 | -0.029 ± 0.057 | -0.029 ± 0.057 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | dishwasher | 4.670 ± 0.569 | 3.530 ± 0.933 | 2.440 ± 1.130 | 0.967 ± 0.067 | 0.489 ± 0.178 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | fridge | 0.090 ± 0.020 | -7.060 ± 1.215 | -4.290 ± 1.797 | -7.200 ± 2.857 | -3.800 ± 2.731 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | microwave | 4.040 ± 1.166 | 1.950 ± 0.597 | 1.180 ± 0.671 | 0.570 ± 0.144 | 0.262 ± 0.148 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | dishwasher | 8.720 ± 1.547 | 6.040 ± 1.101 | 3.150 ± 1.227 | 1.000 ± 0.000 | 0.351 ± 0.166 |

Retention 只对 `E_iso > 0` 的 matched groups 计算；表中是每个 seed 的 conditional median 再做五-seed mean±population SD。原始整数、归一化值、有效 n、Q1/Q3 均保存在 seed JSON/CSV 和 root summary。

## OVR100 versus multiclass by route

| encoding | directed route | MC pair strict | OVR100 pair strict | pair strict delta | E_pair delta | E_triple delta |
|---|---|---|---|---|---|---|
| Ordinary binary 4-bit | fridge->microwave | 0.040 | 0.020 | -0.020 | +0.000 | +1.120 |
| Ordinary binary 4-bit | fridge->dishwasher | 0.000 | 0.040 | +0.040 | +0.400 | +1.560 |
| Ordinary binary 4-bit | microwave->fridge | 0.100 | 0.160 | +0.060 | -0.240 | -0.840 |
| Ordinary binary 4-bit | microwave->dishwasher | 0.060 | 0.260 | +0.200 | -1.040 | -0.840 |
| Ordinary binary 4-bit | dishwasher->fridge | 0.000 | 0.020 | +0.020 | -1.140 | -0.280 |
| Ordinary binary 4-bit | dishwasher->microwave | 0.120 | 0.200 | +0.080 | +0.140 | +0.120 |
| Thermometer 4-bit feature-matched | fridge->microwave | 0.000 | 0.000 | +0.000 | +0.740 | +0.720 |
| Thermometer 4-bit feature-matched | fridge->dishwasher | 0.000 | 0.000 | +0.000 | -0.860 | -0.020 |
| Thermometer 4-bit feature-matched | microwave->fridge | 0.000 | 0.000 | +0.000 | +2.680 | +1.720 |
| Thermometer 4-bit feature-matched | microwave->dishwasher | 0.900 | 0.840 | -0.060 | +0.420 | +0.420 |
| Thermometer 4-bit feature-matched | dishwasher->fridge | 0.000 | 0.000 | +0.000 | -1.000 | +1.740 |
| Thermometer 4-bit feature-matched | dishwasher->microwave | 0.920 | 0.880 | -0.040 | +0.400 | +0.360 |

## Inactive-device cross-talk

| Human-readable condition | variant | active E>0 rate | inactive E>0 rate | active-minus-max-inactive >0 rate |
|---|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | isolated | 0.950 ± 0.046 | 0.107 ± 0.048 | 0.893 ± 0.050 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | pair | 0.473 ± 0.036 | 0.283 ± 0.026 | 0.567 ± 0.075 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | isolated | 0.720 ± 0.029 | 0.100 ± 0.052 | 0.717 ± 0.035 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | pair | 0.650 ± 0.012 | 0.273 ± 0.131 | 0.635 ± 0.023 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | isolated | 0.943 ± 0.017 | 0.123 ± 0.048 | 0.867 ± 0.067 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | pair | 0.502 ± 0.089 | 0.303 ± 0.103 | 0.522 ± 0.048 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | isolated | 0.720 ± 0.019 | 0.147 ± 0.064 | 0.727 ± 0.013 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | pair | 0.638 ± 0.031 | 0.410 ± 0.120 | 0.662 ± 0.011 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | isolated | 0.820 ± 0.062 | 0.115 ± 0.034 | 0.743 ± 0.107 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | pair | 0.357 ± 0.042 | 0.227 ± 0.054 | 0.435 ± 0.028 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | isolated | 0.667 ± 0.018 | 0.102 ± 0.043 | 0.640 ± 0.040 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | pair | 0.562 ± 0.036 | 0.287 ± 0.054 | 0.585 ± 0.041 |

逐 group、variant、device 的 active/inactive evidence 与 paired delta 在 `inactive_device_cross_talk.csv`、`cross_talk_paired_rows.csv` 和 `cross_talk_paired_summary.csv` 中。pair/triple strict 若伴随 inactive 分数普遍上升，不按选择性 compositionality 解读。

## Registered paired mechanism comparisons

| comparison | scope | metric | reference | candidate | paired delta mean±SD | positive roots |
|---|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | overall:all | pair_strict_all_positive | 0.053 | 0.117 | +0.063 ± 0.127 | 2/5 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | overall:all | triple_strict_all_positive | 0.000 | 0.047 | +0.047 ± 0.093 | 1/5 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_pair | -3.770 | -3.570 | +0.200 ± 0.612 | 2/5 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_triple | -3.040 | -1.700 | +1.340 ± 1.302 | 4/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | overall:all | pair_strict_all_positive | 0.053 | 0.020 | -0.033 ± 0.043 | 1/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | overall:all | triple_strict_all_positive | 0.000 | 0.000 | +0.000 ± 0.000 | 0/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_pair_normalized | -0.075 | -0.052 | +0.023 ± 0.022 | 4/5 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_triple_normalized | -0.061 | -0.020 | +0.041 ± 0.033 | 5/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | overall:all | pair_strict_all_positive | 0.303 | 0.287 | -0.017 ± 0.065 | 2/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | overall:all | triple_strict_all_positive | 0.000 | 0.000 | +0.000 ± 0.000 | 0/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_pair | -12.340 | -12.400 | -0.060 ± 1.449 | 2/5 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_triple | -9.710 | -9.360 | +0.350 ± 2.022 | 4/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | overall:all | pair_strict_all_positive | 0.303 | 0.207 | -0.097 ± 0.085 | 1/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | overall:all | triple_strict_all_positive | 0.000 | 0.000 | +0.000 ± 0.000 | 0/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_pair_normalized | -0.247 | -0.282 | -0.036 ± 0.070 | 2/5 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class minus Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class | device:fridge | E_triple_normalized | -0.194 | -0.172 | +0.023 ± 0.107 | 3/5 |

比较以同 root seed、counterfactual group、route 和 row 配对。五个 roots 是推断单位；没有把 `5 × 60` groups 当成 300 个独立 seed，也没有作显著性声明或结果后 bootstrap。OVR50 与 multiclass 的 E 大小比较使用 `raw / (number_of_clauses / 2)`；原始整数 raw E 仍完整保留。

## Prediction metrics

| Human-readable condition | score | split | method | macro F1 | exact | predicted-k MAE | k0 family-wise FPR |
|---|---|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | validation | Validation fixed per-device thresholds | 0.793 ± 0.017 | 0.423 ± 0.053 | 0.854 ± 0.068 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | validation | Frozen dynamic MVP formula | 0.689 ± 0.024 | 0.326 ± 0.058 | 1.198 ± 0.052 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | validation | Validation background-constrained thresholds | 0.460 ± 0.082 | 0.432 ± 0.006 | 0.943 ± 0.153 | 0.073 ± 0.037 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | test | Validation fixed per-device thresholds | 0.780 ± 0.013 | 0.427 ± 0.037 | 0.819 ± 0.034 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | test | Frozen dynamic MVP formula | 0.696 ± 0.025 | 0.347 ± 0.051 | 1.114 ± 0.071 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | multiclass appliance raw sum | test | Validation background-constrained thresholds | 0.480 ± 0.043 | 0.438 ± 0.019 | 0.966 ± 0.092 | 0.147 ± 0.095 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | validation | Validation fixed per-device thresholds | 0.877 ± 0.010 | 0.485 ± 0.013 | 0.535 ± 0.030 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | validation | Frozen dynamic MVP formula | 0.700 ± 0.019 | 0.380 ± 0.010 | 0.893 ± 0.240 | 0.857 ± 0.176 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | validation | Validation background-constrained thresholds | 0.650 ± 0.010 | 0.477 ± 0.006 | 0.544 ± 0.035 | 0.067 ± 0.024 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | test | Validation fixed per-device thresholds | 0.862 ± 0.018 | 0.463 ± 0.029 | 0.567 ± 0.049 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | test | Frozen dynamic MVP formula | 0.695 ± 0.015 | 0.375 ± 0.015 | 0.888 ± 0.219 | 0.887 ± 0.139 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | multiclass appliance raw sum | test | Validation background-constrained thresholds | 0.619 ± 0.029 | 0.446 ± 0.026 | 0.605 ± 0.089 | 0.137 ± 0.072 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | validation | Validation fixed per-device thresholds | 0.794 ± 0.047 | 0.446 ± 0.116 | 0.805 ± 0.216 | 0.910 ± 0.180 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | validation | Frozen dynamic MVP formula | 0.690 ± 0.083 | 0.331 ± 0.130 | 1.053 ± 0.260 | 0.937 ± 0.127 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | validation | Validation background-constrained thresholds | 0.396 ± 0.130 | 0.433 ± 0.032 | 1.066 ± 0.196 | 0.023 ± 0.013 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | test | Validation fixed per-device thresholds | 0.789 ± 0.032 | 0.444 ± 0.067 | 0.755 ± 0.137 | 0.947 ± 0.107 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | test | Frozen dynamic MVP formula | 0.695 ± 0.064 | 0.337 ± 0.094 | 0.988 ± 0.189 | 0.953 ± 0.093 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR S_present | test | Validation background-constrained thresholds | 0.450 ± 0.091 | 0.455 ± 0.007 | 0.995 ± 0.151 | 0.040 ± 0.043 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | validation | Native independent binary decisions | 0.490 ± 0.050 | 0.340 ± 0.061 | 1.063 ± 0.078 | 0.587 ± 0.264 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | validation | Validation fixed per-device thresholds | 0.800 ± 0.024 | 0.463 ± 0.067 | 0.802 ± 0.100 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | validation | Validation background-constrained thresholds | 0.468 ± 0.028 | 0.450 ± 0.016 | 0.947 ± 0.065 | 0.067 ± 0.039 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | test | Native independent binary decisions | 0.525 ± 0.036 | 0.351 ± 0.061 | 1.018 ± 0.060 | 0.620 ± 0.244 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | test | Validation fixed per-device thresholds | 0.789 ± 0.013 | 0.462 ± 0.046 | 0.774 ± 0.051 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | OVR margin | test | Validation background-constrained thresholds | 0.511 ± 0.026 | 0.467 ± 0.012 | 0.882 ± 0.041 | 0.083 ± 0.073 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | validation | Validation fixed per-device thresholds | 0.873 ± 0.010 | 0.473 ± 0.019 | 0.539 ± 0.030 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | validation | Frozen dynamic MVP formula | 0.703 ± 0.033 | 0.342 ± 0.055 | 1.062 ± 0.132 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | validation | Validation background-constrained thresholds | 0.619 ± 0.061 | 0.466 ± 0.032 | 0.597 ± 0.123 | 0.057 ± 0.029 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | test | Validation fixed per-device thresholds | 0.808 ± 0.062 | 0.383 ± 0.077 | 0.631 ± 0.100 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | test | Frozen dynamic MVP formula | 0.713 ± 0.037 | 0.358 ± 0.055 | 1.043 ± 0.175 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR S_present | test | Validation background-constrained thresholds | 0.562 ± 0.073 | 0.412 ± 0.051 | 0.720 ± 0.150 | 0.153 ± 0.103 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | validation | Native independent binary decisions | 0.580 ± 0.069 | 0.258 ± 0.035 | 0.972 ± 0.130 | 0.997 ± 0.007 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | validation | Validation fixed per-device thresholds | 0.852 ± 0.035 | 0.462 ± 0.037 | 0.631 ± 0.139 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | validation | Validation background-constrained thresholds | 0.585 ± 0.076 | 0.434 ± 0.044 | 0.676 ± 0.166 | 0.100 ± 0.059 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | test | Native independent binary decisions | 0.558 ± 0.051 | 0.260 ± 0.020 | 1.038 ± 0.092 | 0.993 ± 0.008 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | test | Validation fixed per-device thresholds | 0.827 ± 0.036 | 0.424 ± 0.036 | 0.677 ± 0.140 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | OVR margin | test | Validation background-constrained thresholds | 0.555 ± 0.076 | 0.403 ± 0.064 | 0.734 ± 0.157 | 0.180 ± 0.129 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | validation | Validation fixed per-device thresholds | 0.726 ± 0.008 | 0.338 ± 0.016 | 1.134 ± 0.039 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | validation | Frozen dynamic MVP formula | 0.722 ± 0.025 | 0.343 ± 0.050 | 1.092 ± 0.172 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | validation | Validation background-constrained thresholds | 0.258 ± 0.026 | 0.416 ± 0.017 | 1.264 ± 0.035 | 0.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | test | Validation fixed per-device thresholds | 0.752 ± 0.008 | 0.390 ± 0.017 | 0.963 ± 0.030 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | test | Frozen dynamic MVP formula | 0.735 ± 0.036 | 0.383 ± 0.064 | 1.002 ± 0.175 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR S_present | test | Validation background-constrained thresholds | 0.298 ± 0.041 | 0.416 ± 0.023 | 1.223 ± 0.056 | 0.017 ± 0.033 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | validation | Native independent binary decisions | 0.359 ± 0.023 | 0.352 ± 0.075 | 1.228 ± 0.098 | 0.463 ± 0.327 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | validation | Validation fixed per-device thresholds | 0.744 ± 0.016 | 0.365 ± 0.012 | 1.055 ± 0.072 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | validation | Validation background-constrained thresholds | 0.323 ± 0.049 | 0.445 ± 0.014 | 1.192 ± 0.072 | 0.023 ± 0.033 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | test | Native independent binary decisions | 0.382 ± 0.034 | 0.378 ± 0.055 | 1.208 ± 0.088 | 0.393 ± 0.254 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | test | Validation fixed per-device thresholds | 0.770 ± 0.012 | 0.420 ± 0.020 | 0.886 ± 0.041 | 1.000 ± 0.000 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | OVR margin | test | Validation background-constrained thresholds | 0.360 ± 0.030 | 0.448 ± 0.016 | 1.162 ± 0.056 | 0.057 ± 0.084 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | validation | Validation fixed per-device thresholds | 0.831 ± 0.028 | 0.422 ± 0.041 | 0.682 ± 0.103 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | validation | Frozen dynamic MVP formula | 0.712 ± 0.030 | 0.359 ± 0.038 | 1.054 ± 0.196 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | validation | Validation background-constrained thresholds | 0.433 ± 0.083 | 0.397 ± 0.010 | 0.963 ± 0.144 | 0.017 ± 0.018 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | test | Validation fixed per-device thresholds | 0.784 ± 0.040 | 0.361 ± 0.063 | 0.724 ± 0.068 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | test | Frozen dynamic MVP formula | 0.708 ± 0.029 | 0.352 ± 0.040 | 1.061 ± 0.189 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR S_present | test | Validation background-constrained thresholds | 0.402 ± 0.059 | 0.381 ± 0.019 | 1.031 ± 0.111 | 0.073 ± 0.090 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | validation | Native independent binary decisions | 0.462 ± 0.074 | 0.236 ± 0.031 | 1.160 ± 0.148 | 0.937 ± 0.086 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | validation | Validation fixed per-device thresholds | 0.862 ± 0.015 | 0.458 ± 0.023 | 0.580 ± 0.045 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | validation | Validation background-constrained thresholds | 0.519 ± 0.070 | 0.422 ± 0.037 | 0.792 ± 0.138 | 0.017 ± 0.011 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | test | Native independent binary decisions | 0.441 ± 0.058 | 0.249 ± 0.012 | 1.222 ± 0.106 | 0.920 ± 0.040 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | test | Validation fixed per-device thresholds | 0.825 ± 0.032 | 0.404 ± 0.051 | 0.620 ± 0.051 | 1.000 ± 0.000 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | OVR margin | test | Validation background-constrained thresholds | 0.493 ± 0.066 | 0.399 ± 0.032 | 0.858 ± 0.127 | 0.093 ± 0.075 |

Primary `S_present` 与 secondary margin 始终分开。完整五方法、OVR native/margin>0、per-k、per-active-set、k0 predicted-k distribution、AUROC/AUPRC 和 per-device absent FPR 在 `prediction_method_summary.csv`、`per_device_prediction_summary.csv`、`per_k_prediction_summary.csv`、`per_active_set_prediction_summary.csv` 与 seed metrics 中。

### Fixed-threshold per-device test metrics on primary score

| Human-readable condition | device | precision | recall | F1 | absent FPR |
|---|---|---|---|---|---|
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | fridge | 0.518 ± 0.017 | 0.895 ± 0.017 | 0.656 ± 0.012 | 0.833 ± 0.062 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | microwave | 0.610 ± 0.023 | 0.973 ± 0.038 | 0.749 ± 0.024 | 0.625 ± 0.058 |
| Ordinary binary 4-bit encoding with one three-class multiclass TM, 100 clauses per class (`binary4_multiclass100`) | dishwasher | 0.973 ± 0.031 | 0.907 ± 0.100 | 0.934 ± 0.049 | 0.028 ± 0.034 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | fridge | 0.502 ± 0.001 | 0.997 ± 0.007 | 0.668 ± 0.002 | 0.988 ± 0.008 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | microwave | 0.922 ± 0.061 | 0.983 ± 0.023 | 0.950 ± 0.032 | 0.088 ± 0.071 |
| Thermometer 4-bit feature-matched encoding with one three-class multiclass TM, 100 clauses per class (`thermometer4_multiclass100`) | dishwasher | 0.989 ± 0.019 | 0.952 ± 0.071 | 0.968 ± 0.036 | 0.012 ± 0.019 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | fridge | 0.547 ± 0.053 | 0.830 ± 0.086 | 0.653 ± 0.012 | 0.713 ± 0.180 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | microwave | 0.655 ± 0.077 | 0.942 ± 0.083 | 0.771 ± 0.078 | 0.505 ± 0.137 |
| Ordinary binary 4-bit encoding with three independent one-vs-rest TMs, 100 clauses per class (`binary4_ovr100`) | dishwasher | 0.922 ± 0.062 | 0.973 ± 0.053 | 0.944 ± 0.028 | 0.090 ± 0.076 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | fridge | 0.504 ± 0.006 | 0.988 ± 0.015 | 0.668 ± 0.006 | 0.972 ± 0.026 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | microwave | 0.879 ± 0.129 | 0.847 ± 0.239 | 0.855 ± 0.195 | 0.097 ± 0.093 |
| Thermometer 4-bit feature-matched encoding with three independent one-vs-rest TMs, 100 clauses per class (`thermometer4_ovr100`) | dishwasher | 0.982 ± 0.036 | 0.842 ± 0.088 | 0.902 ± 0.035 | 0.020 ± 0.040 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | fridge | 0.523 ± 0.014 | 0.888 ± 0.008 | 0.659 ± 0.011 | 0.810 ± 0.046 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | microwave | 0.599 ± 0.009 | 0.998 ± 0.003 | 0.748 ± 0.007 | 0.670 ± 0.024 |
| Ordinary binary 4-bit encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`binary4_ovr50_total_capacity_matched`) | dishwasher | 0.738 ± 0.034 | 1.000 ± 0.000 | 0.849 ± 0.022 | 0.358 ± 0.061 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | fridge | 0.500 ± 0.001 | 0.973 ± 0.033 | 0.660 ± 0.008 | 0.973 ± 0.033 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | microwave | 0.791 ± 0.082 | 0.990 ± 0.012 | 0.877 ± 0.055 | 0.277 ± 0.144 |
| Thermometer 4-bit feature-matched encoding with total-capacity-matched three independent one-vs-rest TMs, 50 clauses per class (`thermometer4_ovr50_total_capacity_matched`) | dishwasher | 0.932 ± 0.083 | 0.763 ± 0.197 | 0.815 ± 0.082 | 0.082 ± 0.100 |

Background-constrained thresholds只在 validation device-absent rows 上选择，约束 per-device FPR ≤ 5%，再最大化 recall；test 没有参与选择。dynamic MVP 使用冻结公式和候选网格，结果只代表该候选公式。

## Interpretation

- Registered category: **partial support**.
- Raw `S_present`: Independent one-vs-rest training gives local raw S_present improvement, but the registered general compositional-response criteria are not all met.
- Failed strong checks, ordinary binary 4-bit: `['pair_strict_improves_at_least_4_of_5_roots', 'triple_strict_improves_at_least_4_of_5_roots', 'triple_strict_nonzero_at_least_4_of_5_roots', 'fridge_E_pair_improves_at_least_4_of_5_roots', 'two_stable_fridge_routes', 'OVR50_same_direction']`.
- Failed strong checks, thermometer 4-bit feature-matched: `['pair_strict_improves_at_least_4_of_5_roots', 'triple_strict_improves_at_least_4_of_5_roots', 'triple_strict_nonzero_at_least_4_of_5_roots', 'fridge_E_pair_improves_at_least_4_of_5_roots', 'two_stable_fridge_routes', 'isolated_evidence_intact', 'inactive_cross_talk_increase_at_most_0_10', 'OVR50_same_direction']`.
- Secondary margin/native comparison is descriptive and stored in `secondary_detection_summary.csv`; margin success is not relabeled as raw class-sum success.
- Next registered experiment worth running: `True` — Round 3B — Train-only background-negative rejection test.

OVR同时拆除 multiclass 竞争并让每个 detector 对全部 100 个 rest examples 接收反馈；即使成功，本轮也只能归因于 independent binary objective / complete rest feedback 的整体变化，不能唯一归因于 random non-target 更新。

## Scope and reproducibility

- Formal output: `D:\projects\class_sum_rTM_NILM\temp\round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809`.
- Verified archive: `D:\projects\class_sum_rTM_NILM\results\round3a_tmu_multiclass_vs_independent_one_vs_rest_class_sum_test_20260809_verified`.
- Reproduction: `uv run python -B run_tmu_objective_ablation.py`.
- Read-only verification: `uv run python -B scripts/verify_round3a_results.py --results-dir <output-or-archive>`.
- Exact code snapshot: `code_snapshot/`.
- Full payload hashes: verified archive `archive_manifest.json`.

没有运行 background training、overlap training、thermometer15、REDD、rTM、streaming、Round 3B 或参数搜索。没有修改 simulator、旧 baseline、旧 encoding-ablation 结果或 Han 项目。没有 commit、push 或 PR。
