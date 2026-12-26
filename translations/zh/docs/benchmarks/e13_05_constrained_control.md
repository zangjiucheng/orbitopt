# E13-05 — constrained control research: LQR / MPC vs the baseline, paired on the holdout (task #422)

Epic #416. This task asks what a *different mid-course feedback law* buys on
the closed-loop seam E13-04 built (`orbitopt.rendezvous.gnc_campaign`): an
unconstrained CW-LQR arm and a constraint-in-the-QP MPC arm
(`orbitopt.gnc.lqr`, `orbitopt.gnc.mpc`, flown by
`orbitopt.rendezvous.constrained_campaign`), compared against the E13-04
baseline on **identical** perturbation and execution draws. The machine
reading is [`e13_05_constrained_control.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_05_constrained_control.json);
reproduce with `PYTHONPATH=src python
benchmarks/bench_e13_05_constrained_control.py --jobs 16 -o …` (20 min wall at 24 jobs 在64-核心主机上,仅CPU). 基线臂通过穿行定时包装器和跑道**中止**再接再励地流出,除非它复制了被冻结的E13-04文物样本逐一取出(它确实:精确于所有264).

## 实验

The same LEO-RDV-001 holdout as E13-04: 22 clusters × 12 samples, seed base
20 000 000, identical perturbations, ground plan (tof 3416.67 s, planned
10.345 m/s), tolerances (50 m / 0.2 m/s) and the untouched 25 m/s budget
(`guards.budget_unchanged: true`). Each sample flies three arms that share
the departure burn, the EKF/sensing stack, the plant and the grading:

* **baseline** — the E13-04 schedule (mid-course retarget at t₁ + 0.5·tof,
  终点站修剪,抵达;
* **坐标**-被冻结的CW-LQR在补偿估算上的收益,规范.
  样品在1/s脉冲盖上饱和;
* **ưμ㼯A**-12-步(120 s)再离地平线将QP与同地CW相接.
  冲动模型 与任务的限制家属*内* 问题
  (保持出行500米,跨轨100米,圆锥,射程指数速度上限).
  推力上限,其余的XΔv预算为平滑的`sum|u|`.
  代孕;终端费用=LQR 从共享的Riccati 费用逐一支付
  顺序。 解答失败回落到LQR增益,计算.

Both new arms fire the mission's own terminal pair (`ManeuverPlan`s at t_f −
40 s and t_f − 20 s, caps 3 / 8 m/s) as *scheduled* burns and reserve those
caps inside their budget gate — so the arms differ only in the mid-course
phase (ADR gnc-0003, decision 1).

## 数字怎么说的

| 手臂 | 成功 | 威尔逊 95 % | 终端 pos (med/max) m | Δv (中/最大) m/s | 实际存在的侵犯家庭行为 | decision ms (mean/p95) |
|---|---|---|---|---|---|---|
| 基线 | 258/264 | [0.951, 0.990] | 42.1 / 82.0 | 11.38 / 12.82 | 0 | 0.011 / 0.006 |
| 坐标 | 260/264 | [0.962, 0.994] | 45.8 / 50.2 | 11.50 / 12.16 | 0 | 0.36 / 0.43 |
| ưμ㼯A | 255/264 | [0.936, 0.982] | 45.4 / 176.2 | 15.97 / 24.92 | 0 | 23.4 / 48.7 |

* **Paired tests**: none of the four McNemar comparisons is significant
  (lqr success 3↔1 discordant, p = 0.625; mpc 3↔6, p = 0.508; violation
  endpoints 0↔0, p = 1.0; Holm-adjusted p = 1.0 throughout). On this mission
  *法律形状*不移动成功率;终端对和
  预算政策占主导地位。
* **失败的班级移动,虽然。** 基线的6损失是:
  `safety_violation` (营地:轨迹检查);LQR's 4和MPC's 9为.
  3 `safety_violation` + 1/6 `arrival_accuracy`. MPC's worst arrivals
  (176 m,1.0 m/s)共享一种机制:其中途食欲.
  (feedback 6.05 m/s指LQR's 1.07) 花入终端-铺.
  预备队,而封顶的8/s到来燃烧已经无法完成这项工作.
  Constraint-aware, Δv-hungry, terminal-risky — with 14 036 fallback ticks
  at a 15.7 % rate across the campaign's ~89 000 MPC decisions.
* **The four realized constraint families (keep-out, cone, cross-track,
  speed) held in every sample of every arm.** The families' worst flown
  边距按预期排列: MPC最紧近其能看见的墙壁(速度)
  +0.07 m/s, Cone +9.8 m),LQR 松取相(+2.5 m/s,+20.7 m),这里是相接相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相通相
  一个方面是武器在实物上,而不是在程度上真正不同。
* **计算** 跨出三个数量级:闭式时间表
  0.011 ms/decision, frozen-gain LQR 0.36 ms, SLSQP-MPC 23 ms mean / 49 ms
  p95 — fine offline or at a 10 s cadence, but MPC buys nothing *on this
  任务编号**,除经认证的同域限制处理外.
* **Tracking**: RMSE ≈ 79 m in all arms — dominated by the long approach-leg
  由计划本身而不是由法律规定的抵销;
  inside budget everywhere (max 24.92 < 25, no `fuel_over_budget`).

## 结论的限制

单任务,单场场场景家族,线性-CW预测 在QP,SLSQP(不是实时解析器)内部,以及一个坚守者,其计划将2保持到速度上限的相差. 必须在边界附近(或侵蚀边界的应力装置)进行*拿着*边距的飞行任务,是MPC设计案的所在地; 这里测量的细 MPC 边距 显示它的制约活动集确实有活动 。 适用性/限制结论为:ADR gnc -0003.
