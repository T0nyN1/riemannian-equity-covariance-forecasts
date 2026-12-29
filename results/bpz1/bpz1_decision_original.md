# 复评 Bucci 等 BPZ-1（自动生成）

运行于 2026-12-23 16:57:43。括号内是 HAC t（10 阶）。

sha256：preregistration_bpz1.md bc387f7e9d6d6992…；preregistration_bpz1_addendum.md 3662cd0ce87bb4bd…；preregistration_bpz1_addendum2.md 8b0953da9ad9a7ec…；run_bpz1.py 4b4fd0a2ae9754e3…；1.Approx50.csv dda4d68c16d6b9f5…；10.SPDNetM50_5lag.csv 6e74de9c014d8155…；11.SPDNetF50_5lag.csv db2e891a6a3b5748…；12.SPDNetLE50_5lag.csv acf36c817f3fa452…；13.SPDNetM50_10lag.csv 8c8e19c1c96eabc2…；14.SPDNetF50_10lag.csv c8662a0fc0d87189…；15.SPDNetLE50_10lag.csv 32ab2ae599789a9e…；16.SPDNetMHAR.csv e7c54e696fd29afe…；17.SPDNetLEHAR.csv edc35542310f2a78…；18.SPDNetMHARProc.csv a7092240530d4534…；19.SPDNetLEHARProc.csv a34c4f96fdaf11e8…；2.Cholesky50_50PC.csv a5b1b2d6e29531ac…；3.DCC50.csv 4c478741ccd50421…；4.SPDNetM50.csv ce941bdecf3a475d…；5.SPDNetF50.csv 119f9055188e83f4…；6.SPDNetLE50.csv 019b0a80006a43df…；7.SPDNetM50_3lag.csv 1aaa162040984773…；8.SPDNetF50_3lag.csv 1ede048532c41114…；9.SPDNetLE50_3lag.csv 931616cb92713c86…；ytest.RData 8b643f549dd15b40…

## 对齐检查

```
                 bad_days assets_matched_elsewhere order_corr order_corr_max_permuted date_peak corr_at_peak   pass
Approx50              615                        0   0.990941                0.136533        -1     0.932055  False
Cholesky50_50PC         0                        0   0.947157                0.165278        -1     0.981305   True
DCC50                1023                       49        NaN                     NaN       -10          NaN  False
SPDNetM50               0                       49   0.303573                0.202891        -1          1.0   True
SPDNetF50               0                       43   0.297727                 0.20253        -1          1.0   True
SPDNetLE50              0                       38    0.64477                0.169829        -1          1.0   True
SPDNetM50_3lag          0                       49   0.349298                0.229618        -1     0.964189   True
SPDNetF50_3lag          0                       46   0.398251                0.160506        -1     0.963145   True
SPDNetLE50_3lag         0                       15   0.873229                0.146185        -1     0.984625   True
SPDNetM50_5lag          0                       48   0.376945                0.246122        -2     0.958532   True
SPDNetF50_5lag          0                       41   0.451085                0.217186        -2     0.955823   True
SPDNetLE50_5lag         0                        8   0.922895                0.168947        -1     0.967341   True
SPDNetM50_10lag         0                       49   0.405485                0.237642        -2      0.93594   True
SPDNetF50_10lag         0                       42   0.454176                0.170091        -2     0.937254   True
SPDNetLE50_10lag        0                       10   0.915935                 0.14263        -1     0.952361   True
SPDNetMHAR              0                       36   0.733453                0.174723        -1     0.961346   True
SPDNetLEHAR             0                        0   0.984949                0.139573        -3      0.91228   True
SPDNetMHARProc          0                       48    0.53697                 0.18245        -1     0.953666   True
SPDNetLEHARProc         0                       11   0.937104                0.168541        -1     0.988945   True
RandomWalk              0                        0   0.999999                0.132571        -1          1.0   True
```

## 按登记写好的说法（主对照）

- B1：LE 网络在两种损失下都更好；“内蕴训练损失会在 QLIKE 下吃亏”的预期在这组网络上不成立。
- B2_log_trace 平均而言成立，只有 2 对单独显著，2 对方向相反且 |t| ≥ 2。
- B2：内蕴训练损失压低水平，迹和行列式都是。
- B3：不适用（B1 的 QLIKE 一半不成立）。
- 对照：没有发现训练好坏不同的迹象。
- B4：在这篇论文自己的基准（文件 2、3 和随机游走）下，没有未修正的网络显著胜过最好的一个；这些基准里没有 HAR 类，不能推到更强的欧氏方法。
- B4：少了基准 DCC50。

## 主对照（ReSPDNet，LE 对 MSE）

| 统计量 | 合并差 (t) | 单对同向且显著 | 结论 |
|---|---|---|---|
| B1_LE2 | -0.6321 (-50.83) | 4/4 | 确认 |
| B1_QLIKE | -0.3803 (-32.69) | 0/4 | 未确认 |
| B2_log_trace | -0.03545 (-9.16) | 2/4 | 合并成立，单对不完整 |
| B2s_log_det | -0.1904 (-71.90) | 4/4 | 补充，不判定 |
| B3 | — | — | 不适用（B1 的 QLIKE 一半不成立） |

B1 两半都成立：否（确认；未确认）。
平方 Frobenius 差（对照干不干净）：-1180 (-1.69)。
同一批日子上的 QLIKE 差距：修正前 -0.401 (-29.56)，修正后 -0.2426 (-37.95)。

- B1_LE2：SPDNetLE50-SPDNetM50 -0.5133 (-43.80)；SPDNetLE50_3lag-SPDNetM50_3lag -0.5583 (-52.67)；SPDNetLE50_5lag-SPDNetM50_5lag -0.6871 (-50.81)；SPDNetLE50_10lag-SPDNetM50_10lag -0.7699 (-40.31)
- B1_QLIKE：SPDNetLE50-SPDNetM50 -0.7699 (-33.15)；SPDNetLE50_3lag-SPDNetM50_3lag -0.3398 (-30.81)；SPDNetLE50_5lag-SPDNetM50_5lag -0.2615 (-28.04)；SPDNetLE50_10lag-SPDNetM50_10lag -0.15 (-19.12)
- B2_log_trace：SPDNetLE50-SPDNetM50 +1.13e-08 (+5.33)；SPDNetLE50_3lag-SPDNetM50_3lag +0.0638 (+12.40)；SPDNetLE50_5lag-SPDNetM50_5lag -0.01555 (-2.62)；SPDNetLE50_10lag-SPDNetM50_10lag -0.1901 (-34.17)
- B2s_log_det：SPDNetLE50-SPDNetM50 -5.046e-08 (-7.60)；SPDNetLE50_3lag-SPDNetM50_3lag -0.1125 (-52.25)；SPDNetLE50_5lag-SPDNetM50_5lag -0.2485 (-74.31)；SPDNetLE50_10lag-SPDNetM50_10lag -0.4007 (-69.01)

## 次对照（GeoHAR，LE 对 MSE）

| 统计量 | 合并差 (t) | 单对同向且显著 | 结论 |
|---|---|---|---|
| B1_LE2 | -0.6212 (-31.13) | 2/2 | 达到门槛 2 |
| B1_QLIKE | -0.2228 (-7.52) | 0/2 | 未达到门槛 2 |
| B2_log_trace | -0.02493 (-2.16) | 1/2 | 达到门槛 2 |
| B2s_log_det | -0.2631 (-22.84) | 2/2 | 补充，不判定 |
| B3 | — | — | 不适用（B1 的 QLIKE 一半不成立） |


平方 Frobenius 差（对照干不干净）：-5174 (-1.14)。
同一批日子上的 QLIKE 差距：修正前 -0.2392 (-6.15)，修正后 -0.2448 (-7.11)。

- B1_LE2：SPDNetLEHAR-SPDNetMHAR -0.5524 (-27.62)；SPDNetLEHARProc-SPDNetMHARProc -0.69 (-20.13)
- B1_QLIKE：SPDNetLEHAR-SPDNetMHAR -0.2792 (-16.51)；SPDNetLEHARProc-SPDNetMHARProc -0.1665 (-3.03)
- B2_log_trace：SPDNetLEHAR-SPDNetMHAR -0.07534 (-6.01)；SPDNetLEHARProc-SPDNetMHARProc +0.02548 (+1.48)
- B2s_log_det：SPDNetLEHAR-SPDNetMHAR -0.179 (-29.27)；SPDNetLEHARProc-SPDNetMHARProc -0.3471 (-15.73)

## 只报告（ReSPDNet，LE 对不平方 Frobenius）

| 统计量 | 合并差 (t) | 单对同向且显著 | 结论 |
|---|---|---|---|
| B1_LE2 | -0.4458 (-43.27) | 4/4 | 只列数字 |
| B1_QLIKE | -0.3119 (-22.98) | 0/4 | 只列数字 |
| B2_log_trace | -0.03497 (-16.42) | 3/4 | 只列数字 |
| B2s_log_det | -0.1298 (-60.25) | 4/4 | 补充，不判定 |
| B3 | — | — | 只列数字 |


平方 Frobenius 差（对照干不干净）：-3336 (-1.74)。
同一批日子上的 QLIKE 差距：修正前 -0.3448 (-24.01)，修正后 -0.2046 (-29.29)。

- B1_LE2：SPDNetLE50-SPDNetF50 -0.3177 (-35.93)；SPDNetLE50_3lag-SPDNetF50_3lag -0.3721 (-39.34)；SPDNetLE50_5lag-SPDNetF50_5lag -0.5142 (-44.78)；SPDNetLE50_10lag-SPDNetF50_10lag -0.5792 (-35.37)
- B1_QLIKE：SPDNetLE50-SPDNetF50 -0.5226 (-21.85)；SPDNetLE50_3lag-SPDNetF50_3lag -0.3453 (-27.43)；SPDNetLE50_5lag-SPDNetF50_5lag -0.2517 (-20.30)；SPDNetLE50_10lag-SPDNetF50_10lag -0.1281 (-13.51)
- B2_log_trace：SPDNetLE50-SPDNetF50 -2.052e-08 (-12.12)；SPDNetLE50_3lag-SPDNetF50_3lag +0.08536 (+26.82)；SPDNetLE50_5lag-SPDNetF50_5lag -0.02261 (-7.40)；SPDNetLE50_10lag-SPDNetF50_10lag -0.2026 (-39.77)
- B2s_log_det：SPDNetLE50-SPDNetF50 -6.729e-08 (-10.59)；SPDNetLE50_3lag-SPDNetF50_3lag -0.01338 (-8.56)；SPDNetLE50_5lag-SPDNetF50_5lag -0.176 (-64.29)；SPDNetLE50_10lag-SPDNetF50_10lag -0.3296 (-64.88)

## B4 对最好的欧氏基准 Cholesky50_50PC（QLIKE）：维持

SPDNetM50 +2.136 (+51.06)；SPDNetF50 +1.889 (+53.47)；SPDNetLE50 +1.366 (+53.55)；SPDNetM50_3lag +0.5342 (+32.79)；SPDNetF50_3lag +0.5397 (+33.03)；SPDNetLE50_3lag +0.1944 (+23.82)；SPDNetM50_5lag +0.3026 (+22.73)；SPDNetF50_5lag +0.2929 (+20.71)；SPDNetLE50_5lag +0.04116 (+5.69)；SPDNetM50_10lag +0.1447 (+13.24)；SPDNetF50_10lag +0.1228 (+10.00)；SPDNetLE50_10lag -0.005255 (-0.66)；SPDNetMHAR +0.2858 (+12.98)；SPDNetLEHAR +0.006659 (+0.36)；SPDNetMHARProc +0.1837 (+2.92)；SPDNetLEHARProc +0.01724 (+1.37)

## 只报告：主对照的稳健性

| 样本 | LE² | QLIKE | log tr H | log det H/N | 平方 Frobenius |
|---|---|---|---|---|---|
| 全部 | -0.6321 (-50.83) | -0.3803 (-32.69) | -0.03545 (-9.16) | -0.1904 (-71.90) | -1180 (-1.69) |
| 前半 | -0.6319 (-41.54) | -0.3753 (-23.88) | -0.04452 (-9.03) | -0.1925 (-57.49) | -220.2 (-3.46) |
| 后半 | -0.6324 (-32.25) | -0.3853 (-22.51) | -0.0264 (-4.67) | -0.1883 (-46.52) | -2137 (-1.55) |
| 去掉目标迹最大 1% | -0.637 (-54.57) | -0.382 (-32.96) | -0.0366 (-9.91) | -0.1913 (-74.89) | -399.7 (-2.90) |

## 只报告：平均损失和排名

`rho` ≤ 1 恒成立，不是证据。

```
                  qlike  frob2   le2  airm2  qlike_calm  qlike_late  qlike_corrected_late  s_star   s_Q    rho  rank_qlike  rank_frob2  rank_le2  rank_airm2  rank_qlike_corrected_late
SPDNetLE50_10lag  1.069   3041 1.233  1.328       1.031       1.156                 1.054  0.7992 1.539 0.5193           1           3         3           3                          3
Cholesky50_50PC   1.074   3570 1.064   1.15       1.041       1.154                0.9834  0.9337   1.7 0.5493           2           6         2           2                          2
SPDNetLEHAR       1.081   4246 1.055  1.144       1.032       1.137                0.9741  0.9371  1.71  0.548           3          11         1           1                          1
SPDNetLEHARProc   1.092   3199 1.443  1.583       1.051       1.192                  1.09  0.7002 1.429 0.4899           4           4         5           5                          5
SPDNetLE50_5lag   1.116   2813 1.284  1.409       1.082       1.203                 1.081  0.8029  1.59 0.5049           5           1         4           4                          4
SPDNetF50_10lag   1.197   5904 1.812  1.926       1.159       1.308                 1.261  0.5748 1.337 0.4297           6          14        10           9                          9
SPDNetM50_10lag   1.219   4065 2.002  2.087       1.183        1.32                 1.286  0.5353 1.288 0.4155           7           9        13          12                         10
SPDNetMHARProc    1.258   9347 2.133  2.178        1.16        1.38                 1.331  0.4948 1.249 0.3963           8          18        15          14                         12
SPDNetLE50_3lag   1.269   2908 1.499  1.658       1.238       1.363                 1.182  0.7923  1.73  0.458           9           2         6           6                          6
SPDNetMHAR         1.36   8446 1.607  1.711       1.311       1.427                 1.224  0.7835  1.81 0.4328          10          16         8           7                          7
SPDNetF50_5lag    1.367   6328 1.798  1.949       1.331       1.486                 1.323  0.6733 1.666 0.4042          11          15         9          10                         11
SPDNetM50_5lag    1.377   4030 1.971  2.091       1.345       1.481                 1.348  0.6262 1.603 0.3906          12           8        12          13                         13
SPDNetM50_3lag    1.609   4114 2.057  2.222       1.578       1.727                  1.43   0.708 1.957 0.3617          13          10        14          15                         15
SPDNetF50_3lag    1.614   5168 1.871  2.059       1.582       1.743                 1.388  0.7817 2.062 0.3791          14          12        11          11                         14
RandomWalk        1.642   3358 1.581  1.829       1.611       1.725                 1.241       1 2.336 0.4281          15           5         7           8                          8
SPDNetLE50        2.441   3937 2.231  2.551       2.413       2.583                 1.554       1 3.135  0.319          16           7        16          16                         16
SPDNetF50         2.963   8644 2.548  2.905       2.931       3.147                 1.718       1 3.658 0.2734          17          17        17          17                         17
SPDNetM50         3.211   5208 2.744  3.092       3.185       3.381                 1.778       1 3.905 0.2561          18          13        18          18                         18
```

## 只报告：US-1 的 901 个目标日上的平均 QLIKE

US-1 calDet 0.9267；US-1 harDRD_log 0.9436；US-1 ewmaE 0.9596；SPDNetLEHAR 1.1376；SPDNetLE50_10lag 1.1408；Cholesky50_50PC 1.1475；SPDNetLEHARProc 1.1680；SPDNetLE50_5lag 1.1877；SPDNetF50_10lag 1.2856；SPDNetM50_10lag 1.2978；SPDNetMHARProc 1.3407；SPDNetLE50_3lag 1.3447；SPDNetMHAR 1.4231；SPDNetM50_5lag 1.4562；SPDNetF50_5lag 1.4616；SPDNetM50_3lag 1.6940；RandomWalk 1.7081；SPDNetF50_3lag 1.7110；SPDNetLE50 2.5386；SPDNetF50 3.0955；SPDNetM50 3.3207

预印本表 2 的平方 Frobenius 核对（文件 3、16、17 的对应是推测）：SPDNetLE50_5lag 2813.32（表 2：2813.32）；SPDNetLE50_10lag 3040.69（表 2：3040.69）；SPDNetLEHAR 4246.43（表 2：4246.43）；SPDNetMHAR 8445.82（表 2：8445.82）；Cholesky50_50PC 3570.12（表 2：3570.12）；RandomWalk 3358.24（表 2：3358.24）
