# 复评 Matsubara 等 GES-1（自动生成）

预先登记：`notes/preregistration_ges1.md`，sha256 4fce7a82749130cd9a774da5228f375411e8d49620504c31c89040d8466736fb。运行时间：2026-12-25 02:43:12。
作者的代码：提交号 d5439fe，三个文件的 git 校验值与登记一致；`run` 原样执行。括号内是 HAC t（10 阶）。

N = 5，每天 78 个 5 分钟收益，N/m = 0.064，c(N, m) = 0.961。因检查不通过而没有运行的设定：无。

## G1 度量反转（GES − EWMA；负数表示 GES 更好）

| 统计量 | A（主，\|t\| ≥ 3） | B（确认，\|t\| ≥ 2） | C（确认，\|t\| ≥ 2） |
|---|---|---|---|
| AIRM²/N 差，要求 t ≤ −门槛 | -0.0209 (-4.76) ✓ | -0.0242 (-5.32) ✓ | -0.0171 (-5.47) ✓ |
| QLIKE 差，要求 t ≥ +门槛 | +0.0181 (+5.03) ✓ | +0.0177 (+4.37) ✓ | +0.0093 (+4.26) ✓ |

**G1 的 AIRM² 一半：成立**（主设定）；确认设定 B ✓、C ✓。
**G1 的 QLIKE 一半：成立**（主设定）；确认设定 B ✓、C ✓。

## G2 GES 的水平更低

| 统计量 | A（主，\|t\| ≥ 3） | B（确认，\|t\| ≥ 2） | C（确认，\|t\| ≥ 2） |
|---|---|---|---|
| (log det H_GES − log det H_EWMA)/N，要求 t ≤ −门槛 | -0.1270 (-31.47) ✓ | -0.1331 (-31.21) ✓ | -0.1013 (-31.48) ✓ |
| log tr 的差（补充，不判定） | -0.1533 (-26.80) ✓ | -0.1514 (-27.92) ✓ | -0.1172 (-29.57) ✓ |

**G2：成立**（主设定）；确认设定 B ✓、C ✓。

## G3 水平解释一半以上的 QLIKE 差距

| 统计量 | A（主，\|t\| ≥ 3） | B（确认，\|t\| ≥ 2） | C（确认，\|t\| ≥ 2） |
|---|---|---|---|
| (Q[κ·GES] − Q[κ·EWMA]) − 0.5·(Q[GES] − Q[EWMA])，要求 t ≤ −门槛 | -0.0096 (-5.67) ✓ | -0.0100 (-6.15) ✓ | -0.0069 (-6.71) ✓ |

消掉的比例：A 102%；B 104%；C 122%。
**G3：成立**（主设定）。

## G4 没有未修正的几何方法胜过最好的欧氏方法（QLIKE）

| 设定 | QLIKE 最好的欧氏方法 | GES 的差 (t) | Geodesic AR 的差 (t) | Frechet mean 的差 (t) | 结果 |
|---|---|---|---|---|---|
| A | EWMA | +0.0181 (+5.03) | +0.1531 (+7.10) | +2.4693 (+4.99) | 维持 |
| B | EWMA | +0.0177 (+4.37) | +0.1554 (+6.10) | +1.7847 (+4.64) | 维持 |
| C | EWMA | +0.0093 (+4.26) | +0.0824 (+5.30) | +0.7555 (+5.46) | 维持 |

**G4：维持**

## G5 Frobenius 下的优势来自没有平方

| 统计量 | A（主，\|t\| ≥ 3） | B（确认，\|t\| ≥ 2） | C（确认，\|t\| ≥ 2） |
|---|---|---|---|
| 不平方的 Frobenius 差，要求 t ≤ −门槛 | -0.4935 (-2.35) ✗ | -0.3714 (-2.78) ✓ | -0.0834 (-2.42) ✓ |
| 平方 Frobenius 差，要求 t > −3 | +12.2526 (+0.57) ✓ | +9.0088 (+0.63) ✓ | +1.2392 (+1.00) ✓ |

**G5：方向一致，未达门槛**（主设定）；确认设定 B ✓、C ✓。

# 只报告的部分

## 设定 A：BAC, JPM, IBM, MSFT, XOM

目标日 1242 个，2005-01-27 至 2009-12-31。数据检查：{'all_pd': True, 'r2_over_rv': [1.046, 0.955, 0.873, 0.839, 0.804], 'min_eigenvalue': 0.04018070204353097, 'scaled_to_percent': False, 'ordering': 'lower_by_column', 'non_pd_under_stated_ordering': 0, 'days': 2242, 'dates_increasing': True, 'ok': True}。

平均损失（内蕴距离已除以 N）、QLIKE 下的最优常数缩放、作者七种方法之间的名次：

```
                    qlike  airm2    le2    frob     frob2  best_scale  qlike_at_best_scale  rank_qlike  rank_airm2  rank_frob  rank_frob2
HAR-DRD, lognormal 1.2251 0.3716 0.3530  7.9188  526.8678      1.0349               1.2245         NaN         NaN        NaN         NaN
EWMA               1.2330 0.3825 0.3614  8.4412  547.2086      1.0697               1.2307      1.0000      3.0000     4.0000      3.0000
ewmaE (ours)       1.2339 0.3848 0.3636  8.5468  573.5305      1.0674               1.2317         NaN         NaN        NaN         NaN
HAR-DRD            1.2363 0.3493 0.3308  7.7753  545.2885      1.1609               1.2246      2.0000      1.0000     1.0000      2.0000
Scalar vech-HAR    1.2393 0.4163 0.3947  8.3130  544.5048      1.0108               1.2392      3.0000      4.0000     3.0000      1.0000
GES                1.2511 0.3616 0.3422  7.9478  559.4613      1.2148               1.2309      4.0000      2.0000     2.0000      4.0000
Random walk        1.3327 0.5015 0.4668  9.3865  742.0379      1.2950               1.2962      5.0000      6.0000     5.0000      5.0000
Geodesic AR        1.3861 0.4986 0.4764  9.7326  786.4482      1.4599               1.3046      6.0000      5.0000     6.0000      6.0000
Frechet mean       3.7023 1.5930 1.5690 14.1022 1326.1058      3.9667               2.1135      7.0000      7.0000     7.0000      7.0000
```

GES − EWMA 的 t 值：

```
   损失  全样本 t（10 阶）  作者的 5 阶    前一半    后一半  去掉迹最大的 1%
airm2        -4.76    -4.74  -5.24  -2.89      -5.65
qlike        +5.03    +5.29  +4.27  +3.56      +4.80
 frob        -2.35    -2.25  -2.36  -2.32      -2.70
frob2        +0.57    +0.48  +0.95  +0.57      -1.67
   ld       -31.47   -38.16 -26.22 -20.61     -31.72
```

水平修正 κ 之后的 QLIKE 差（GES − EWMA，同一批日子）：修正前 +0.0185，修正后 -0.0003（t = -0.28）。

其他比较（差，t）：

- GES − ewmaE（本项目的算术 EWMA），QLIKE：+0.0172（+4.68）
- EWMA（作者）− ewmaE（本项目），QLIKE：-0.0009（-0.80）
- HAR-DRD 加对数正态修正 − 不加，QLIKE：-0.0112（-4.80）
- HAR-DRD 加对数正态修正 − 不加，AIRM²/N：+0.0223（+7.24）
- GES − HAR-DRD，QLIKE：+0.0148（+5.11）
- GES − HAR-DRD，AIRM²/N：+0.0124（+3.92）

选出的平滑系数（中位数）：GES 0.25，EWMA 0.29，测地自回归 φ 0.72。

作者脚本自己的检验表（`dm_tests.csv`，GES 减基准，带宽 5）：

```
   metric          GES vs  mean diff        z  p-value
    AIRM2     Geodesic AR    -0.6850 -10.9264  +0.0000
    AIRM2 Scalar vech-HAR    -0.2735  -7.1996  +0.0000
    AIRM2         HAR-DRD    +0.0619  +4.1117  +0.0000
    AIRM2            EWMA    -0.1044  -4.7421  +0.0000
    AIRM2     Random walk    -0.6992 -21.6728  +0.0000
    AIRM2    Frechet mean    -6.1569  -9.7312  +0.0000
Frobenius     Geodesic AR    -1.7848  -5.4631  +0.0000
Frobenius Scalar vech-HAR    -0.3652  -1.8843  +0.0595
Frobenius         HAR-DRD    +0.1725  +1.7121  +0.0869
Frobenius            EWMA    -0.4935  -2.2450  +0.0248
Frobenius     Random walk    -1.4387  -3.7550  +0.0002
Frobenius    Frechet mean    -6.1544  -6.7246  +0.0000
      NLL     Geodesic AR    -0.2229  -6.2182  +0.0000
      NLL Scalar vech-HAR    -0.0537  -3.1815  +0.0015
      NLL         HAR-DRD    +0.0088  +1.0346  +0.3008
      NLL            EWMA    -0.0252  -2.7714  +0.0056
      NLL     Random walk    -0.1946  -7.7840  +0.0000
      NLL    Frechet mean    -5.5093  -5.9298  +0.0000
```

作者脚本的模型置信集 p 值（`mcs_summary.csv`）和组合表（`portfolio_summary.csv`）：

```
         method  AIRM2  Frobenius   NLL
            GES  0.000      0.040 0.299
    Geodesic AR  0.000      0.007 0.000
Scalar vech-HAR  0.000      0.016 0.000
        HAR-DRD  1.000      1.000 1.000
           EWMA  0.000      0.016 0.003
    Random walk  0.000      0.015 0.000
   Frechet mean  0.000      0.006 0.001

            method     AR     AV     MDD  MDD magnitude  Sharpe (0% rf, extra)  Mean gross leverage
              EWMA 0.0550 0.1561 -0.2447         0.2447                 0.3525               1.0916
               GES 0.0547 0.1566 -0.2453         0.2453                 0.3493               1.0794
   Scalar vech-HAR 0.0655 0.1572 -0.2317         0.2317                 0.4165               1.0870
           HAR-DRD 0.0736 0.1588 -0.2235         0.2235                 0.4633               1.0666
       Geodesic AR 0.0584 0.1626 -0.2674         0.2674                 0.3588               1.0619
       Random walk 0.0566 0.1637 -0.2610         0.2610                 0.3457               1.1522
      Frechet mean 0.0644 0.2124 -0.3466         0.3466                 0.3033               1.0000
Equal weight (1/N) 0.0560 0.2350 -0.3706         0.3706                 0.2384               1.0000
```

## 设定 B：AA, AXP, DD, GE, KO

目标日 1242 个，2005-01-27 至 2009-12-31。数据检查：{'all_pd': True, 'r2_over_rv': [0.898, 0.983, 0.834, 0.837, 0.8], 'min_eigenvalue': 0.03486887642567925, 'scaled_to_percent': False, 'ordering': 'lower_by_column', 'non_pd_under_stated_ordering': 0, 'days': 2242, 'dates_increasing': True, 'ok': True}。

平均损失（内蕴距离已除以 N）、QLIKE 下的最优常数缩放、作者七种方法之间的名次：

```
                    qlike  airm2    le2    frob    frob2  best_scale  qlike_at_best_scale  rank_qlike  rank_airm2  rank_frob  rank_frob2
HAR-DRD, lognormal 1.3332 0.3692 0.3515  6.4610 327.7579      1.0394               1.3324         NaN         NaN        NaN         NaN
EWMA               1.3399 0.3817 0.3622  6.8392 328.0689      1.0630               1.3380      1.0000      3.0000     4.0000      1.0000
ewmaE (ours)       1.3414 0.3831 0.3635  6.8503 331.4754      1.0678               1.3392         NaN         NaN        NaN         NaN
Scalar vech-HAR    1.3420 0.4013 0.3819  6.8213 337.3340      1.0185               1.3418      2.0000      4.0000     3.0000      3.0000
HAR-DRD            1.3442 0.3482 0.3307  6.3787 343.5186      1.1615               1.3324      3.0000      1.0000     1.0000      4.0000
GES                1.3575 0.3575 0.3393  6.4678 337.0778      1.2138               1.3375      4.0000      2.0000     2.0000      2.0000
Random walk        1.4403 0.5113 0.4774  7.8512 481.9004      1.2945               1.4039      5.0000      6.0000     5.0000      5.0000
Geodesic AR        1.4952 0.5079 0.4861  8.0276 505.0140      1.4509               1.4165      6.0000      5.0000     6.0000      6.0000
Frechet mean       3.1246 1.4761 1.4548 11.3622 805.8538      3.2527               2.0513      7.0000      7.0000     7.0000      7.0000
```

GES − EWMA 的 t 值：

```
   损失  全样本 t（10 阶）  作者的 5 阶    前一半    后一半  去掉迹最大的 1%
airm2        -5.32    -5.19  -4.90  -3.22      -5.70
qlike        +4.37    +4.57  +3.54  +3.12      +4.06
 frob        -2.78    -2.67  -2.04  -2.71      -2.77
frob2        +0.63    +0.55  +0.97  +0.63      -1.59
   ld       -31.21   -38.31 -27.13 -19.69     -31.84
```

水平修正 κ 之后的 QLIKE 差（GES − EWMA，同一批日子）：修正前 +0.0186，修正后 -0.0007（t = -0.47）。

其他比较（差，t）：

- GES − ewmaE（本项目的算术 EWMA），QLIKE：+0.0161（+3.90）
- EWMA（作者）− ewmaE（本项目），QLIKE：-0.0015（-1.95）
- HAR-DRD 加对数正态修正 − 不加，QLIKE：-0.0110（-4.79）
- HAR-DRD 加对数正态修正 − 不加，AIRM²/N：+0.0209（+7.01）
- GES − HAR-DRD，QLIKE：+0.0134（+4.84）
- GES − HAR-DRD，AIRM²/N：+0.0093（+3.13）

选出的平滑系数（中位数）：GES 0.22，EWMA 0.25，测地自回归 φ 0.70。

作者脚本自己的检验表（`dm_tests.csv`，GES 减基准，带宽 5）：

```
   metric          GES vs  mean diff        z  p-value
    AIRM2     Geodesic AR    -0.7521 -10.7682  +0.0000
    AIRM2 Scalar vech-HAR    -0.2191  -6.9044  +0.0000
    AIRM2         HAR-DRD    +0.0463  +3.2384  +0.0012
    AIRM2            EWMA    -0.1212  -5.1923  +0.0000
    AIRM2     Random walk    -0.7691 -21.1286  +0.0000
    AIRM2    Frechet mean    -5.5931  -9.5728  +0.0000
Frobenius     Geodesic AR    -1.5599  -5.3589  +0.0000
Frobenius Scalar vech-HAR    -0.3535  -2.4704  +0.0135
Frobenius         HAR-DRD    +0.0891  +1.1803  +0.2379
Frobenius            EWMA    -0.3714  -2.6715  +0.0076
Frobenius     Random walk    -1.3834  -3.9058  +0.0001
Frobenius    Frechet mean    -4.8944  -6.7942  +0.0000
      NLL     Geodesic AR    -0.2161  -5.5642  +0.0000
      NLL Scalar vech-HAR    -0.0309  -2.0005  +0.0454
      NLL         HAR-DRD    +0.0175  +1.9562  +0.0504
      NLL            EWMA    -0.0248  -2.4436  +0.0145
      NLL     Random walk    -0.2071  -7.9553  +0.0000
      NLL    Frechet mean    -3.4975  -5.5206  +0.0000
```

作者脚本的模型置信集 p 值（`mcs_summary.csv`）和组合表（`portfolio_summary.csv`）：

```
         method  AIRM2  Frobenius   NLL
            GES  0.002      0.102 0.052
    Geodesic AR  0.000      0.015 0.000
Scalar vech-HAR  0.000      0.036 0.000
        HAR-DRD  1.000      1.000 1.000
           EWMA  0.000      0.027 0.000
    Random walk  0.000      0.015 0.000
   Frechet mean  0.000      0.004 0.002

            method      AR     AV     MDD  MDD magnitude  Sharpe (0% rf, extra)  Mean gross leverage
              EWMA -0.0366 0.1509 -0.4311         0.4311                -0.2427               1.0754
               GES -0.0348 0.1511 -0.4191         0.4191                -0.2302               1.0669
           HAR-DRD -0.0437 0.1511 -0.4483         0.4483                -0.2889               1.0517
   Scalar vech-HAR -0.0391 0.1514 -0.4406         0.4406                -0.2582               1.0675
       Geodesic AR -0.0231 0.1606 -0.4309         0.4309                -0.1440               1.0573
       Random walk -0.0146 0.1622 -0.4029         0.4029                -0.0903               1.1424
      Frechet mean -0.0167 0.1839 -0.4430         0.4430                -0.0910               1.0000
Equal weight (1/N)  0.0013 0.2252 -0.5044         0.5044                 0.0060               1.0000
```

## 设定 C：AXP, C, GE, HD, IBM

目标日 1156 个，2003-12-26 至 2008-07-30。数据检查：{'all_pd': True, 'r2_over_rv': [1.005, 0.895, 0.978, 0.984, 1.029], 'min_eigenvalue': 0.05799438455831715, 'scaled_to_percent': False, 'ordering': 'upper_by_column', 'non_pd_under_stated_ordering': 0, 'days': 2156, 'dates_increasing': True, 'ok': True}。

平均损失（内蕴距离已除以 N）、QLIKE 下的最优常数缩放、作者七种方法之间的名次：

```
                    qlike  airm2    le2   frob   frob2  best_scale  qlike_at_best_scale  rank_qlike  rank_airm2  rank_frob  rank_frob2
HAR-DRD, lognormal 0.9466 0.2950 0.2844 2.5301 29.4419      1.0295               0.9461         NaN         NaN        NaN         NaN
EWMA               0.9524 0.3030 0.2913 2.6175 28.6512      1.0629               0.9505      1.0000      3.0000     3.0000      2.0000
ewmaE (ours)       0.9526 0.3053 0.2939 2.6092 28.2963      1.0536               0.9512         NaN         NaN        NaN         NaN
HAR-DRD            0.9547 0.2806 0.2701 2.5311 32.1344      1.1369               0.9461      2.0000      1.0000     1.0000      4.0000
GES                0.9616 0.2859 0.2751 2.5341 29.8904      1.1735               0.9481      3.0000      2.0000     2.0000      3.0000
Scalar vech-HAR    0.9719 0.3898 0.3780 2.7501 28.5081      0.9306               0.9693      4.0000      4.0000     4.0000      1.0000
Random walk        1.0221 0.4009 0.3818 3.0084 34.0336      1.2290               0.9993      5.0000      5.0000     5.0000      5.0000
Geodesic AR        1.0348 0.4040 0.3905 3.3104 53.3860      1.2246               1.0128      6.0000      6.0000     6.0000      6.0000
Frechet mean       1.7079 1.2796 1.2632 5.3734 99.9037      1.6477               1.5596      7.0000      7.0000     7.0000      7.0000
```

GES − EWMA 的 t 值：

```
   损失  全样本 t（10 阶）  作者的 5 阶    前一半    后一半  去掉迹最大的 1%
airm2        -5.47    -5.42  -5.27  -3.26      -5.88
qlike        +4.26    +4.35  +3.27  +3.43      +3.86
 frob        -2.42    -2.28  -4.23  -1.87      -3.27
frob2        +1.00    +0.88  -0.58  +1.02      -1.44
   ld       -31.48   -37.55 -26.77 -23.96     -31.41
```

水平修正 κ 之后的 QLIKE 差（GES − EWMA，同一批日子）：修正前 +0.0096，修正后 -0.0021（t = -2.60）。

其他比较（差，t）：

- GES − ewmaE（本项目的算术 EWMA），QLIKE：+0.0091（+4.24）
- EWMA（作者）− ewmaE（本项目），QLIKE：-0.0002（-0.25）
- HAR-DRD 加对数正态修正 − 不加，QLIKE：-0.0081（-4.75）
- HAR-DRD 加对数正态修正 − 不加，AIRM²/N：+0.0143（+5.72）
- GES − HAR-DRD，QLIKE：+0.0069（+2.88）
- GES − HAR-DRD，AIRM²/N：+0.0053（+1.97）

选出的平滑系数（中位数）：GES 0.27，EWMA 0.31，测地自回归 φ 0.76。

作者脚本自己的检验表（`dm_tests.csv`，GES 减基准，带宽 5）：

```
   metric          GES vs  mean diff        z  p-value
    AIRM2     Geodesic AR    -0.5905 -11.0828  +0.0000
    AIRM2 Scalar vech-HAR    -0.5196  -8.8613  +0.0000
    AIRM2         HAR-DRD    +0.0263  +1.9765  +0.0481
    AIRM2            EWMA    -0.0854  -5.4224  +0.0000
    AIRM2     Random walk    -0.5750 -19.5414  +0.0000
    AIRM2    Frechet mean    -4.9686 -14.1133  +0.0000
Frobenius     Geodesic AR    -0.7763  -6.2310  +0.0000
Frobenius Scalar vech-HAR    -0.2159  -5.0901  +0.0000
Frobenius         HAR-DRD    +0.0030  +0.0960  +0.9235
Frobenius            EWMA    -0.0834  -2.2837  +0.0224
Frobenius     Random walk    -0.4743  -6.8550  +0.0000
Frobenius    Frechet mean    -2.8393  -9.7029  +0.0000
      NLL     Geodesic AR    -0.1394  -4.8963  +0.0000
      NLL Scalar vech-HAR    -0.1004  -5.1396  +0.0000
      NLL         HAR-DRD    +0.0007  +0.0908  +0.9277
      NLL            EWMA    -0.0189  -2.8215  +0.0048
      NLL     Random walk    -0.1475  -6.5250  +0.0000
      NLL    Frechet mean    -1.6779  -6.7327  +0.0000
```

作者脚本的模型置信集 p 值（`mcs_summary.csv`）和组合表（`portfolio_summary.csv`）：

```
         method  AIRM2  Frobenius   NLL
            GES  0.032      0.909 0.921
    Geodesic AR  0.000      0.000 0.000
Scalar vech-HAR  0.000      0.000 0.000
        HAR-DRD  1.000      1.000 1.000
           EWMA  0.000      0.010 0.005
    Random walk  0.000      0.000 0.000
   Frechet mean  0.000      0.000 0.000

            method      AR     AV     MDD  MDD magnitude  Sharpe (0% rf, extra)  Mean gross leverage
              EWMA  0.0672 0.1248 -0.2146         0.2146                 0.5387               1.0347
               GES  0.0674 0.1252 -0.2127         0.2127                 0.5381               1.0288
   Scalar vech-HAR  0.0716 0.1257 -0.2113         0.2113                 0.5697               1.0308
           HAR-DRD  0.0632 0.1261 -0.2082         0.2082                 0.5014               1.0217
       Random walk  0.0684 0.1288 -0.2102         0.2102                 0.5308               1.0755
       Geodesic AR  0.0538 0.1314 -0.2252         0.2252                 0.4098               1.0208
      Frechet mean  0.0222 0.1537 -0.3191         0.3191                 0.1446               1.0000
Equal weight (1/N) -0.0011 0.1630 -0.3661         0.3661                -0.0065               1.0000
```
