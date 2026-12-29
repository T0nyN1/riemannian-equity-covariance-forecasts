> Redacted public copy; sha256 of the original: 0914d52f71e73932103e38e68ba2964da4306c6fae82377c00afcaa0337a9a87. Only quotations of private messages, internal file references and personal remarks were removed or shortened, each place marked with [删节], sometimes with a shortened wording after the mark; hypotheses, methods, statistics and thresholds are unchanged. In these notes 用户 means the author.

# 复评 Bucci 等（JFEc 2026）之前的小检查：判据

- **写下时间：** 2026-12-22，在下载和打开任何数据文件之前。
- [删节]
- **这一步不算 QLIKE。** 任何模型的 QLIKE、LE²、AIRM² 都要等复评判据登记之后才算。

## 数据

GitHub 仓库 C4ntor/GeoHAR-SPDNet，固定在下载时的提交号，三个文件：

| 文件 | 内容 |
|---|---|
| `ytest.RData` | 按脚本推断是样本外目标矩阵 |
| `Forecasts/12.SPDNetLE50_5lag.csv` | 几何网络 ReSPDNet-LE5 的预测 |
| `Forecasts/2.Cholesky50_50PC.csv` | Cholesky 基准的预测 |

## 判据（两条都通过才继续）

**C1 正定。** 两个预测文件的每一天都要满足：最小特征值大于 0，并且最小特征值除以平均特征值大于 1e-8。有一天不满足就算不通过，同时报告不满足的天数。

**C2 对齐。** 三项都要满足：
1. 三个文件的行数相同，每行还原成 50 × 50 的矩阵；
2. 资产顺序一致：各资产的平均方差（取对数）在预测和目标之间的横截面相关系数大于 0.8；
3. 日期一致：预测的对数迹和目标的对数迹做错位相关，错位 −10 到 +10 天。最大值要落在"同一天"或"目标早一天"（预测主要跟着最近一次观测走，早一天是正常的），并且同一天的相关系数大于 0.5。

**只作参考，不影响通过与否：**
- 平方 Frobenius 的平均值能否重现预印本表 2（2813.32 和 3570.12）。文件比预印本晚，可能对应修改稿。
- 目标矩阵是否正定。QLIKE 排名不要求目标正定，但内蕴距离要求。

## 不通过怎么办

停下来报告，不改判据，不换文件，不做修补后重试。
