> Redacted public copy; sha256 of the original: ca4ef26787e60cd8466de9046838a939c47c11fdfd14ad0202528deed497b9fc. Only quotations of private messages, internal file references and personal remarks were removed or shortened, each place marked with [删节], sometimes with a shortened wording after the mark; hypotheses, methods, statistics and thresholds are unchanged. In these notes 用户 means the author.

# 美股日内代理检验 US-1：预先登记

- **日期：** 2026-12-23。写于在这份数据上跑任何预测方法之前。
- [删节] 数据是 12-22 下载的三个文件之一，没有新的下载。

## 要回答什么

以前五次检验的日内部分只有一份数据（A 股 1 分钟线，ID-1），而且来源没核实。这次换一个市场和一份独立整理的数据，问三件事：

1. 度量反转和它的机制在美股日内代理、N = 50 下是否仍然成立。
2. calDet 胜过算术 EWMA，以前两次确认都在 A 股，换市场是否成立。
3. 水平修正之后，几何形状有没有用。ID-1 的事后分析说组合上有、个股上没有。这里是个股。

## 登记之前已经知道什么

- 小检查算过的：目标矩阵全部正定，最小特征值除以平均特征值最低 0.015；对数迹的日间相关；随机游走就是前一天的目标；Bucci 等两份预测的平方 Frobenius。
- 预印本表 2 里随机游走的平方 Frobenius。
- **没有在这份数据上跑过任何平滑、HAR 或校准方法，也没有算过任何 QLIKE、LE²、AIRM²。**

## 数据

- `data/raw/bucci_geohar/ytest.RData` 里的 `ytest`：1023 天，50 只美股的日度已实现协方差，按预印本是 2017 年中到 2021-07-01，由日内价格算出。文件里没有日期。
- **采样频率不明，所以每天的观测数 m 不明，闭式系数 c(N, m) 算不出来。** 凡是需要 c 的检验都不做，水平修正改用过去数据估计的常数。
- 50 只是 2021 年 11 月市值最大的股票，有事后选择。只影响"选谁"。

## 方法

和 ID-1 完全相同，不调任何参数：`src/rce/models.py`、`calibrated.py`、`baselines.py` 现有的实现；拟合窗口 100 天，HAR 滞后 1、5、22 天，平滑参数网格不变。第一个预测用满 122 天历史，共 901 个目标日左右。

- 几何方法：ewmaLE、gesAI、gesBW、harLog、harAI。
- 欧氏方法：harE_ew_pd、harE_ew_sh、harE、harE_sh、harLog_bc、harChol、harDRD、harDRD_log、ewmaE。
- 校准平滑：calE、calLE、calAI、calBW、calTr、calDet。
- 日收益类基准（DCC-NL、非线性收缩）没有数据，不跑。
- **水平修正（记作 κ）：** κ_t 是最近 100 个已知目标日的 tr(H_s⁻¹P_s)/N 的平均，只用 t 以前的目标。为了让 κ 有数据，涉及它的比较从第 101 个目标日开始，修正前后用同一批日子。

## 统计量

QLIKE/N、LE²/N、AIRM²/N 的逐日差，HAC t（10 阶），和 ID-1 相同。平方 Frobenius 对每个比较都报告，不进判据。

## 假设和判据

| 编号 | 内容 | 成立的条件 |
|---|---|---|
| U1 | 度量反转，两对孪生：ewmaLE − ewmaE（LE²），gesAI − ewmaE（AIRM²） | 两对都要：内蕴差 t ≤ −3，QLIKE 差 t ≥ +3 |
| U2 | 机制：harLog_bc − harLog | QLIKE 差 t ≤ −3，LE² 差 t ≥ +3 |
| U3 | 水平解释一半以上的 QLIKE 差距 | 两对都要：(Q[κg] − Q[κE]) − 0.5·(Q[g] − Q[E]) 的 t ≤ −3；只在 U1 的 QLIKE 部分成立时检验 |
| U4 | calDet 胜过 ewmaE（QLIKE） | t ≤ −3 |
| U5 | 形状：calAI 对 calE（QLIKE） | t ≤ −3 写"几何形状更好"；t ≥ +3 写"更差"；中间写"没有发现差别"，不能写成"等价" |
| HD-U | 没有未修正的几何方法胜过最好的欧氏方法（QLIKE） | 五个几何方法没有一个 t ≤ −3；最好的欧氏方法按平均 QLIKE 事后选，这对几何方法更严 |

- 方向对、|t| 在 2 和 3 之间，写"方向一致，未达门槛"。其余写"未确认"。
- 事先的预期：U1、U2、U3、HD-U 成立；U5 没有发现差别；U4 不确定。

## 结论怎么写（先写好）

| 结果 | 论文里的写法 |
|---|---|
| U1、U2 成立 | 反转和机制在第三份独立数据、美股日内、N = 50 上成立；日内证据不再只靠来源不明的 A 股 1 分钟线 |
| U1 不成立 | 反转在美股日内个股上没有出现。摘要里"每次都看到同样的模式"要改，日内一节要写明 |
| U3 不成立 | "差距大部分是水平"限定在已确认的设定 |
| U4 成立 | calDet 的优势第一次在 A 股以外确认 |
| U4 不成立 | calDet 的优势只在 A 股确认过 |
| U5 为"更好" | 几何形状的价值第一次有登记证据，结论一节要改 |
| U5 为"没有发现差别" | 和 ID-1 的个股一致；组合上的事后发现仍待检验 |
| HD-U 被推翻 | 摘要和结论的对应说法加上例外 |

## 只报告

- 全部方法在四种损失下的平均值和排名。
- 24 对常规比较（同 ID-1）；前后两半；去掉目标迹最大的 1% 的日子。
- s*、s_Q、ρ。**ρ ≤ 1 恒成立，不是证据。**

## 规矩

- 先用合成数据跑通，再在真实数据上跑一次。因程序错误中断、还没产生结果的，改好可以重跑，并写进报告。
- 判据不改。这份目标矩阵跑完就算用掉；BPZ-1 用同一份目标矩阵，但检验的是别人的预测，它的登记写在本次运行之前。
