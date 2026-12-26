# 多功能轨道促进

`orbitopt.science.promotion` answers a different question from the
co-kriging study: not "which rung should the next evaluation buy", but
"can a cheap screening shortlist survive a higher-fidelity re-ranking".
The case is `e28.orbit-j2`, one expensive orbital propagation:

| 运行 | 模型 | 费用 | 条形输入出错 |
|---|---|---|---|
| `kepler-2body` | Keplerian, 无 J2 | 40 软盘 | ~ 32 km (单位:千米) |
| `rk4-j2-coarse` | RK4 + J2, 32 steps/orbit | 1,216 软盘 | ~ 2.2 km (单位:千米) |
| `rk4-j2-mid` | RK4 + J2, 128 steps/orbit | 4,776 软盘 | ~ 5 ~ m |
| `rk4-j2-fine` | RK4 + J2, 512 steps/orbit | 19,016 软盘 | ~ 2 cm (分) |

参考是同一方程的独立DOP853集成;参考可容忍度被大小为克普莱里安rung(40 km),因此仅其J2省略即可通过它的检查,协议行记录了真实的每重误差.

## 固定预算

`PromotionPlan`的每个阶段都会在任何评价运行前先将`max_evaluations`和`compute_budget`放在评价员自己的单位内,由`cost_ceiling_per_eval`守卫. 如果`spent + ceiling`超过预算,下一次评价被拒绝,如果报告不同的计算类型或打破上限,则`PromotionError`就会上升。 轨道外壳的上限是准确的:`orbital_j2.compute_ceiling(fidelity, a_min, t_max)`将台阶计数从一个窗口上接入,因为每个轨道周期的台阶比例.

## 晋升

第一阶段在最便宜的跑道上评价出一种被播种的拉丁-hypercube设计. 每个后期只重新评价前期最优秀的`promote_to_next`入选者,按排名顺序排列,评分严格较高. 获胜者是决赛阶段的最佳观察者. 低忠诚分数会引导搜索;它永远不会成为结果.

The benchmark (`benchmarks/bench_e28_01_orbital_promotion.py`) runs the
48 Kepler -> 12 coarse -> 6 fine plan against a fine-only control drawing
the same six fine evaluations, per seed, on miss distance to a fixed
target position. See the [benchmark report](../benchmarks/e28_01_orbital_promotion.md)
for the measured numbers; do not read a winner from this page.
