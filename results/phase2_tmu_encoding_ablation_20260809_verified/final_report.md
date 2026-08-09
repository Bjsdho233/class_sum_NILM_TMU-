# TMU cTM encoding-only 消融

## 结论

有局部改善，但仍不支持一般共同响应。 fixed threshold 的 k=0 FPR 仍为 1.0：thermometer4_feature_matched、thermometer15_level_matched；背景拒识未解决。

## 核心结果

| encoding | isolated argmax | isolated E>0 | pair strict | triple strict | fixed macro F1 | fixed k0 FPR |
|---|---:|---:|---:|---:|---:|---:|
| binary4_reference | 0.983 | 0.950 | 0.053 | 0.000 | 0.780 | 1.000 |
| thermometer4_feature_matched | 1.000 | 0.720 | 0.303 | 0.000 | 0.862 | 1.000 |
| thermometer15_level_matched | 0.993 | 0.863 | 0.243 | 0.007 | 0.839 | 1.000 |

class-sum 机制判断以 test counterfactual raw evidence 为主，threshold F1 仅作预测表现参考。

### 新设备加入时的自身 score 变化

| encoding | partner 加入时自身 score Δ | third 加入时自身 score Δ |
|---|---:|---:|
| binary4_reference | 5.093±0.720 | 2.433±0.568 |
| thermometer4_feature_matched | 7.190±0.773 | 4.257±0.701 |
| thermometer15_level_matched | 4.123±0.558 | 3.023±1.062 |

## Per-device raw evidence

| encoding | device | E_iso | iso positive | E_pair | E_triple | pair retention | triple retention | pair positive | triple positive | AUROC | k1 | k2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binary4_reference | fridge | 4.110±0.793 | 0.890±0.132 | -3.770±0.698 | -3.040±1.061 | -1.311±0.670 | -1.172±0.584 | 0.040±0.037 | 0.000±0.000 | 0.458±0.036 | 0.991±0.010 | 0.532±0.051 |
| binary4_reference | microwave | 4.710±0.673 | 0.960±0.037 | 0.260±0.348 | -0.730±0.240 | 0.077±0.077 | -0.209±0.111 | 0.390±0.107 | 0.070±0.098 | 0.697±0.026 | 0.997±0.004 | 0.949±0.049 |
| binary4_reference | dishwasher | 10.040±2.022 | 1.000±0.000 | 7.400±1.646 | 5.010±1.746 | 0.793±0.078 | 0.547±0.126 | 0.990±0.020 | 0.990±0.020 | 0.987±0.009 | 1.000±0.000 | 0.959±0.024 |
| thermometer4_feature_matched | fridge | 0.310±0.265 | 0.160±0.086 | -12.340±1.705 | -9.710±2.535 | -8.174±4.833 | -6.149±3.341 | 0.000±0.000 | 0.000±0.000 | 0.388±0.012 | 1.000±0.000 | 0.220±0.159 |
| thermometer4_feature_matched | microwave | 12.050±2.350 | 1.000±0.000 | 7.340±2.274 | 4.870±2.947 | 0.604±0.105 | 0.381±0.190 | 0.950±0.045 | 0.910±0.080 | 0.969±0.026 | 1.000±0.000 | 1.000±0.000 |
| thermometer4_feature_matched | dishwasher | 15.360±3.722 | 1.000±0.000 | 11.150±2.558 | 7.110±2.211 | 0.758±0.058 | 0.530±0.119 | 1.000±0.000 | 1.000±0.000 | 0.998±0.002 | 1.000±0.000 | 0.994±0.010 |
| thermometer15_level_matched | fridge | 1.250±0.657 | 0.600±0.173 | -7.620±2.711 | -6.330±4.491 | -3.249±2.779 | -3.112±3.547 | 0.000±0.000 | 0.000±0.000 | 0.394±0.048 | 1.000±0.000 | 0.323±0.197 |
| thermometer15_level_matched | microwave | 6.670±1.263 | 1.000±0.000 | 3.550±1.205 | 2.020±1.956 | 0.638±0.200 | 0.330±0.405 | 0.870±0.189 | 0.720±0.371 | 0.897±0.152 | 0.999±0.002 | 0.988±0.025 |
| thermometer15_level_matched | dishwasher | 6.170±1.675 | 0.990±0.020 | 5.340±1.316 | 4.450±0.782 | 0.894±0.035 | 0.742±0.069 | 0.990±0.020 | 0.970±0.024 | 0.969±0.029 | 0.985±0.018 | 0.938±0.093 |

## 六条 route 的 paired evidence

括号为五个 seed 中 delta>0 的数量。

| route | binary E_pair | therm4 Δ | therm15 Δ | binary E_triple | therm4 Δ | therm15 Δ |
|---|---:|---:|---:|---:|---:|---:|
| fridge->microwave | -0.540 | -8.380 (0/5+) | -3.480 (0/5+) | -2.700 | -5.660 (0/5+) | -3.340 (2/5+) |
| fridge->dishwasher | -7.000 | -8.760 (0/5+) | -4.220 (2/5+) | -3.380 | -7.680 (0/5+) | -3.240 (2/5+) |
| microwave->fridge | 1.060 | +8.540 (5/5+) | +3.700 (5/5+) | -0.700 | +5.360 (5/5+) | +2.400 (4/5+) |
| microwave->dishwasher | -0.540 | +5.620 (5/5+) | +2.880 (4/5+) | -0.760 | +5.840 (5/5+) | +3.100 (4/5+) |
| dishwasher->fridge | 10.040 | +5.540 (4/5+) | -4.420 (0/5+) | 5.240 | +2.220 (4/5+) | -1.400 (1/5+) |
| dishwasher->microwave | 4.760 | +1.960 (4/5+) | +0.300 (4/5+) | 4.780 | +1.980 (4/5+) | +0.280 (4/5+) |

### Route-level strict joint evidence

| route | binary pair | therm4 pair | therm15 pair | binary triple | therm4 triple | therm15 triple |
|---|---:|---:|---:|---:|---:|---:|
| fridge->microwave | 0.040±0.049 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 |
| fridge->dishwasher | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 |
| microwave->fridge | 0.100±0.089 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.020±0.040 |
| microwave->dishwasher | 0.060±0.080 | 0.900±0.089 | 0.720±0.366 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 |
| dishwasher->fridge | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 | 0.020±0.040 |
| dishwasher->microwave | 0.120±0.117 | 0.920±0.075 | 0.740±0.377 | 0.000±0.000 | 0.000±0.000 | 0.000±0.000 |

- thermometer4_feature_matched 的 pair strict 非零 route：microwave->dishwasher、dishwasher->microwave。
- thermometer15_level_matched 的 pair strict 非零 route：microwave->dishwasher、dishwasher->microwave。
- 两个 thermometer 的非零 pair strict 都只来自 microwave 与 dishwasher；所有涉及 fridge 的 route 均为 0。
- thermometer4_feature_matched 的 triple strict 非零 seed：0/5。
- thermometer15_level_matched 的 triple strict 非零 seed：1/5。

## Paired 核心差异

| comparison | scope | metric | mean delta | positive seeds | paired rows |
|---|---|---|---:|---:|---:|
| thermometer4_feature_matched - binary4_reference | overall | E_iso_positive | -0.230 | 0/5 | 5 |
| thermometer4_feature_matched - binary4_reference | overall | pair_strict_all_positive | +0.250 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | overall | triple_strict_all_positive | +0.000 | 0/5 | 5 |
| thermometer4_feature_matched - binary4_reference | overall | partner_pair_minus_iso | +2.097 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | overall | third_triple_minus_pair | +1.823 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | overall | pair_retention_ratio | -0.127 | 2/5 | 211 |
| thermometer4_feature_matched - binary4_reference | overall | triple_retention_ratio | -0.019 | 2/5 | 211 |
| thermometer4_feature_matched - binary4_reference | isolated argmax | isolated_k1_argmax_accuracy | +0.017 | 3/5 | 5 |
| thermometer4_feature_matched - binary4_reference | fixed | macro_f1 | +0.082 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | fixed | exact_match | +0.036 | 2/5 | 5 |
| thermometer4_feature_matched - binary4_reference | fixed | k0_fpr | +0.000 | 0/5 | 5 |
| thermometer4_feature_matched - binary4_reference | fridge | E_pair | -8.570 | 0/5 | 5 |
| thermometer4_feature_matched - binary4_reference | fridge | E_triple | -6.670 | 0/5 | 5 |
| thermometer4_feature_matched - binary4_reference | microwave | E_pair | +7.080 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | microwave | E_triple | +5.600 | 5/5 | 5 |
| thermometer4_feature_matched - binary4_reference | dishwasher | E_pair | +3.750 | 4/5 | 5 |
| thermometer4_feature_matched - binary4_reference | dishwasher | E_triple | +2.100 | 4/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | E_iso_positive | -0.087 | 0/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | pair_strict_all_positive | +0.190 | 4/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | triple_strict_all_positive | +0.007 | 1/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | partner_pair_minus_iso | -0.970 | 1/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | third_triple_minus_pair | +0.590 | 3/5 | 5 |
| thermometer15_level_matched - binary4_reference | overall | pair_retention_ratio | -0.255 | 2/5 | 262 |
| thermometer15_level_matched - binary4_reference | overall | triple_retention_ratio | -0.152 | 2/5 | 262 |
| thermometer15_level_matched - binary4_reference | isolated argmax | isolated_k1_argmax_accuracy | +0.010 | 2/5 | 5 |
| thermometer15_level_matched - binary4_reference | fixed | macro_f1 | +0.059 | 4/5 | 5 |
| thermometer15_level_matched - binary4_reference | fixed | exact_match | +0.031 | 4/5 | 5 |
| thermometer15_level_matched - binary4_reference | fixed | k0_fpr | +0.000 | 0/5 | 5 |
| thermometer15_level_matched - binary4_reference | fridge | E_pair | -3.850 | 0/5 | 5 |
| thermometer15_level_matched - binary4_reference | fridge | E_triple | -3.290 | 2/5 | 5 |
| thermometer15_level_matched - binary4_reference | microwave | E_pair | +3.290 | 5/5 | 5 |
| thermometer15_level_matched - binary4_reference | microwave | E_triple | +2.750 | 4/5 | 5 |
| thermometer15_level_matched - binary4_reference | dishwasher | E_pair | -2.060 | 1/5 | 5 |
| thermometer15_level_matched - binary4_reference | dishwasher | E_triple | -0.560 | 2/5 | 5 |

## Test 五种预测方法

| encoding | method | macro P | macro R | macro F1 | micro P | micro R | micro F1 | exact | k MAE | k0 FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binary4_reference | argmax_one_hot | 0.746 | 0.496 | 0.569 | 0.743 | 0.496 | 0.595 | 0.246 | 1.000 | 1.000 |
| binary4_reference | fixed_per_class | 0.700 | 0.925 | 0.780 | 0.652 | 0.925 | 0.764 | 0.427 | 0.819 | 1.000 |
| binary4_reference | dynamic_mvp | 0.574 | 0.891 | 0.696 | 0.580 | 0.891 | 0.701 | 0.347 | 1.114 | 1.000 |
| binary4_reference | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| binary4_reference | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |
| thermometer4_feature_matched | argmax_one_hot | 0.760 | 0.496 | 0.579 | 0.744 | 0.496 | 0.595 | 0.250 | 1.000 | 1.000 |
| thermometer4_feature_matched | fixed_per_class | 0.804 | 0.977 | 0.862 | 0.729 | 0.977 | 0.835 | 0.463 | 0.567 | 1.000 |
| thermometer4_feature_matched | dynamic_mvp | 0.635 | 0.811 | 0.695 | 0.683 | 0.811 | 0.725 | 0.375 | 0.888 | 0.887 |
| thermometer4_feature_matched | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| thermometer4_feature_matched | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |
| thermometer15_level_matched | argmax_one_hot | 0.756 | 0.496 | 0.581 | 0.743 | 0.496 | 0.595 | 0.248 | 1.000 | 1.000 |
| thermometer15_level_matched | fixed_per_class | 0.773 | 0.950 | 0.839 | 0.719 | 0.950 | 0.818 | 0.458 | 0.617 | 1.000 |
| thermometer15_level_matched | dynamic_mvp | 0.653 | 0.771 | 0.688 | 0.704 | 0.771 | 0.723 | 0.378 | 0.828 | 0.833 |
| thermometer15_level_matched | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| thermometer15_level_matched | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |

### Test fixed threshold per-class

| encoding | device | precision | recall | F1 |
|---|---|---:|---:|---:|
| binary4_reference | fridge | 0.518 | 0.895 | 0.656 |
| binary4_reference | microwave | 0.610 | 0.973 | 0.749 |
| binary4_reference | dishwasher | 0.973 | 0.907 | 0.934 |
| thermometer4_feature_matched | fridge | 0.502 | 0.997 | 0.668 |
| thermometer4_feature_matched | microwave | 0.922 | 0.983 | 0.950 |
| thermometer4_feature_matched | dishwasher | 0.989 | 0.952 | 0.968 |
| thermometer15_level_matched | fridge | 0.513 | 0.905 | 0.654 |
| thermometer15_level_matched | microwave | 0.870 | 0.977 | 0.913 |
| thermometer15_level_matched | dishwasher | 0.936 | 0.968 | 0.949 |

### Test fixed threshold 按 k 分层

| encoding | k | exact | F1 | predicted-k MAE |
|---|---:|---:|---:|---:|
| binary4_reference | 0 | 0.000 | 0.000 | 2.007 |
| binary4_reference | 1 | 0.533 | 0.798 | 0.517 |
| binary4_reference | 2 | 0.353 | 0.828 | 0.573 |
| binary4_reference | 3 | 0.820 | 0.969 | 0.180 |
| thermometer4_feature_matched | 0 | 0.000 | 0.000 | 1.133 |
| thermometer4_feature_matched | 1 | 0.313 | 0.740 | 0.687 |
| thermometer4_feature_matched | 2 | 0.633 | 0.911 | 0.350 |
| thermometer4_feature_matched | 3 | 0.903 | 0.983 | 0.097 |
| thermometer15_level_matched | 0 | 0.000 | 0.000 | 1.310 |
| thermometer15_level_matched | 1 | 0.503 | 0.794 | 0.513 |
| thermometer15_level_matched | 2 | 0.413 | 0.854 | 0.560 |
| thermometer15_level_matched | 3 | 0.913 | 0.985 | 0.087 |

## Validation 五种预测方法

| encoding | method | macro P | macro R | macro F1 | micro P | micro R | micro F1 | exact | k MAE | k0 FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| binary4_reference | argmax_one_hot | 0.729 | 0.483 | 0.543 | 0.725 | 0.483 | 0.580 | 0.237 | 1.000 | 1.000 |
| binary4_reference | fixed_per_class | 0.681 | 0.991 | 0.793 | 0.639 | 0.991 | 0.777 | 0.423 | 0.854 | 1.000 |
| binary4_reference | dynamic_mvp | 0.551 | 0.927 | 0.689 | 0.553 | 0.927 | 0.693 | 0.326 | 1.198 | 1.000 |
| binary4_reference | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| binary4_reference | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |
| thermometer4_feature_matched | argmax_one_hot | 0.750 | 0.500 | 0.572 | 0.750 | 0.500 | 0.600 | 0.250 | 1.000 | 1.000 |
| thermometer4_feature_matched | fixed_per_class | 0.815 | 0.995 | 0.877 | 0.738 | 0.995 | 0.848 | 0.485 | 0.535 | 1.000 |
| thermometer4_feature_matched | dynamic_mvp | 0.636 | 0.817 | 0.700 | 0.692 | 0.817 | 0.731 | 0.380 | 0.893 | 0.857 |
| thermometer4_feature_matched | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| thermometer4_feature_matched | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |
| thermometer15_level_matched | argmax_one_hot | 0.742 | 0.492 | 0.564 | 0.738 | 0.492 | 0.590 | 0.242 | 1.000 | 1.000 |
| thermometer15_level_matched | fixed_per_class | 0.758 | 0.989 | 0.845 | 0.710 | 0.989 | 0.826 | 0.489 | 0.624 | 1.000 |
| thermometer15_level_matched | dynamic_mvp | 0.616 | 0.781 | 0.665 | 0.687 | 0.781 | 0.712 | 0.361 | 0.858 | 0.760 |
| thermometer15_level_matched | always_off | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 1.500 | 0.000 |
| thermometer15_level_matched | always_on | 0.500 | 1.000 | 0.667 | 0.500 | 1.000 | 0.667 | 0.250 | 1.500 | 1.000 |

### Validation fixed threshold per-class

| encoding | device | precision | recall | F1 |
|---|---|---:|---:|---:|
| binary4_reference | fridge | 0.539 | 0.997 | 0.700 |
| binary4_reference | microwave | 0.567 | 0.988 | 0.720 |
| binary4_reference | dishwasher | 0.937 | 0.988 | 0.960 |
| thermometer4_feature_matched | fridge | 0.500 | 1.000 | 0.667 |
| thermometer4_feature_matched | microwave | 0.967 | 0.997 | 0.981 |
| thermometer4_feature_matched | dishwasher | 0.978 | 0.988 | 0.983 |
| thermometer15_level_matched | fridge | 0.529 | 0.983 | 0.687 |
| thermometer15_level_matched | microwave | 0.855 | 0.997 | 0.914 |
| thermometer15_level_matched | dishwasher | 0.889 | 0.988 | 0.934 |

### Validation fixed threshold 按 k 分层

| encoding | k | exact | F1 | predicted-k MAE |
|---|---:|---:|---:|---:|
| binary4_reference | 0 | 0.000 | 0.000 | 2.000 |
| binary4_reference | 1 | 0.403 | 0.740 | 0.707 |
| binary4_reference | 2 | 0.337 | 0.858 | 0.660 |
| binary4_reference | 3 | 0.950 | 0.992 | 0.050 |
| thermometer4_feature_matched | 0 | 0.000 | 0.000 | 1.080 |
| thermometer4_feature_matched | 1 | 0.307 | 0.742 | 0.697 |
| thermometer4_feature_matched | 2 | 0.660 | 0.921 | 0.337 |
| thermometer4_feature_matched | 3 | 0.973 | 0.995 | 0.027 |
| thermometer15_level_matched | 0 | 0.000 | 0.000 | 1.397 |
| thermometer15_level_matched | 1 | 0.457 | 0.770 | 0.603 |
| thermometer15_level_matched | 2 | 0.530 | 0.893 | 0.467 |
| thermometer15_level_matched | 3 | 0.970 | 0.995 | 0.030 |

## 五 seed 运行时间

| encoding | worker total (s) | seed 4001 | seed 4002 | seed 4003 | seed 4004 | seed 4005 |
|---|---:|---:|---:|---:|---:|---:|
| binary4_reference | 2.540 | 0.481 | 0.450 | 0.459 | 0.473 | 0.467 |
| thermometer4_feature_matched | 2.445 | 0.452 | 0.468 | 0.453 | 0.438 | 0.443 |
| thermometer15_level_matched | 3.547 | 0.715 | 0.712 | 0.639 | 0.655 | 0.619 |

## 一致性

- binary4 baseline parity：通过
- 跨进程顺序复现：通过
- continuous、labels、metadata 与 encoder mean/std 三个 encoding 共用一份快照。
- clauses 只见 isolated train；阈值只用 overlap validation labels。

## 编码

- binary4_reference：240 features；q16 后按 MSB→LSB 展开。
- thermometer4_feature_matched：240 features；CDF 以 0.2 为边界量化到 0..4。
- thermometer15_level_matched：900 features；直接复用 binary q16，展开 15 个累计阈值位。

thermometer4 与 binary4 特征数相同但量化分辨率不同；thermometer15 与 binary4 等级相同但特征容量不同。

## 判读门槛

强改善要求 isolated argmax 每个 seed ≥0.9；pair/triple strict paired delta 至少 4/5 seed 为正；triple strict 至少 4/5 seed 非零；改善涉及 fridge 或 microwave，且至少覆盖两条相关 route。未同时满足时只报告局部改善或不支持一般共同响应。

## 已知状态

- 旧 baseline 模型文件：缺失；旧运行只保留 scores/metrics/config
- dynamic MVP 只代表当前冻结公式。
- 结论限于当前 synthetic data、窗口与 isolated multiclass TMU。

## 复现

```powershell
uv run python -B run_tmu_encoding_ablation.py
```

逐 seed、逐 route、逐 group 的原值与 paired delta 见 CSV/JSON。
