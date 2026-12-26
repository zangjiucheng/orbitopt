# R02-08-交叉分配校正验收口.

Task #623 resolved the gate's two TBDs before any acceptance run.
The frozen definition lives in
`src/orbitopt/flightlab/recovery/cross_distribution.py`
(`frozen_protocol()` carries a digest over every constant the verdict
depends on); E27 risk methods consume the gate's verdict rather than
re-deriving thresholds.

## 什么是交叉分配

分布是相对于已宣布的参考物的交叉分布,当其生成过程与参考物不同时——一个不同的家族,或同一个有不同参数的家族——并且该差异被按照一个被冻结的转向轴宣告:

| 轴 | 含义 |
|---|---|
| `mean` | 地点变化 |
| `variance` | 缩放变化 |
| `tail` | 重尾/混合物变化 |
| `correlation` | 潜在绘图之间的依赖性 |
| `family` | 不同的创造家庭 |

A resample of the reference distribution, or a shift left undeclared,
does not count; the gate rejects declarations that contradict the
actual family/parameters. An acceptance suite must cover all four
required axes (`mean`, `variance`, `tail`, `correlation`, the shift
kinds E16C-07 grades) with at least one cross-distribution each.

## 冻结的大门

单公尺,每个分布:**预期校正出错 (ECE)**由`calibration_report`在默认校正箱上计算出. 当它至少有**50**(预测,结果)对而它的ECE最多为**0.05**. 数据不足失败——它从未默认通过. 参考分布情况按其衡量标准记录,但没有评级(`gate_applies: false`)。 报告记录了每次分发的通过/失败情况,而不仅仅是汇总情况,因此风险接受决定显示哪些变动实际被分级。

## 证据

`benchmarks/bench_r02_08_cross_distribution_calibration.py` runs a
synthetic forecaster with analytically known true probabilities
through the gate on five distributions (n = 800 each, seed 20261221).
The calibrated forecaster passes every cross-distribution; the
overconfident negative control fails every one. Regenerate with:

```sh
PYTHONPATH=src python benchmarks/bench_r02_08_cross_distribution_calibration.py
```

产出:`benchmarks/results/r02-08-cross-distribution/report.json`.
