# 星座访问和覆盖(E26-01).

`orbitopt.constellation`宣布一个Walker-delta星座,并计算一个已宣布的窗口,即一个地面点的精密出入间隔或地面网格的每个细胞覆盖。 这是E26星座工作的第一阶段;E26-02对照独立的分析案例和措施进行验证,然后才添加任何分布的依赖。

## 合同

| 类型 | 声明 |
|---|---|
| `ConstellationGeometry` | 图案(仅`walker_delta`),平面,每平面的卫星,轨道倾角,高空,偏心,近地点的论点,Walker相去`F`,第一RAAN. 卫星元素是衍生出来的,从未被存储. |
| `Scale` | 窗口(`start_s`,`end_s`)和将访问边界加括号的采样步骤. |
| `ResourceEnvelope` | 硬预算:卫星、飞机、持续时间、网格和估计高程评价(`satellites × targets × samples`.)。 超过一个阶段的,在施工时被拒绝. |
| `AccessStage` / `CoverageStage` | 一个地面点,或者一个`CoverageGrid` 在一个需要同时多的。 |
| `AccessArtifact` / `CoverageArtifact` | Intervals or per-cell results plus metrics, validated against `schemas/constellation-stage-1.0.json`. |

## 模型

Keplerian two-body propagation from epoch `t = 0`, spherical Earth
(mean radius 6371.0088 km) rotating sidereally. Access intervals are
bracketed on the sample grid and both edges are bisected on elevation,
including the exact window end in the sampling budget. A pass or gap
entirely between samples can be missed. Choose a step smaller than the
shortest event of interest. Peak elevation is the sampled maximum. Coverage is built from the
same refined intervals per cell: covered time is the interval union,
multiplicity is a sweep over interval endpoints, and a cell meets its
requirement only when the multiplicity is met at every instant.

未模拟(每件文物都要披露):`j2_and_perturbations`,`aerodynamic_drag`,`eclipse`,`terrain_masking`,`link_budget_and_attenuation`,`satellite_availability_and_outages`.

## 规划员和工地

`ConstellationPlanner.capability_report()`出自合同词汇;`check_stage_supported`拒绝外出阶段. `ConstellationWorkbench` (`orbitopt.viz.workbench.constellation`)是Qt-无控件模型:`stage_from_controls`从平面控制值中构建出打字台,`run`返回了文物文档. `ConstellationCoveragePanel`(图书馆 > 工作台中的星座覆盖)使这些控件成为部件;计算是同步的并用信封表示。

## 验证与缩放(E26-02).

`benchmarks/bench_e26_02_constellation_verification.py`在不重复使用`orbitopt.constellation.propagation`(只有合同的Walker元素衍生和申报的物理常数被共享)的情况下核查相位:与闭式最大中央角`acos((Re/r) cos e) - e`相接的接通边被除去相对的卫星/地角率;与一截-克普勒相接的位置,旋转-矩阵转录(包括偏心);与无间隔计数的精细样本(2 s)相接通. 承诺的纪录`benchmarks/results/e26-02/verification.json`通过155/155行. 验证发现一个真正的缺陷,固定在`propagation._union_stats`:每一次间隔事件都会重设最短的下需要跑道,所以一个从未被遮住的细胞报告了2558.75 s,而不是完整的3600 s 窗口;它现在跨越了事件.

Scaling was measured as min-of-5 wall time for `plan_coverage` with
one factor varied at a time (log-log exponent against that factor).
Exponents: satellites 0.80, cells 0.96, duration 1.06, sample count
0.78 — all inside the [0.7, 1.4] gate (values below 1 reflect fixed
overhead and bisection at small sizes, not sublinear work). The
largest case measured (48 satellites, 25 cells, 3600 s) took a median
11.2 s, and at ~17 µs per estimated evaluation the default envelope
(4,000,000 evaluations) extrapolates to ~70 s single-process. No
distributed dependency is warranted; the default envelope is
batch-scale, and interactive Workbench runs should use smaller
envelopes. Re-run with
`PYTHONPATH=src python3 benchmarks/bench_e26_02_constellation_verification.py`
(`--quick` for the smaller test-scale sweeps).
