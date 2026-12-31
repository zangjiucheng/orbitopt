# ADR gnc -0003:受限回馈-LQR与MPC关于会合方式(E13-05).

- **Status:** Accepted
- **Date:** 2026-11-27
- **Deciders:** E13 Closed-Loop GNC & Relative Navigation (Epic #416), E13-05 (#422)
- **Code:** `src/orbitopt/gnc/lqr.py`, `src/orbitopt/gnc/mpc.py`, `src/orbitopt/gnc/constraints.py`,
  `src/orbitopt/rendezvous/constrained_campaign.py`, `benchmarks/bench_e13_05_constrained_control.py`
- **Evidence:** `tests/test_e13_05_constrained_control.py`,
  `docs/benchmarks/e13_05_constrained_control.{json,md}`
- **Builds on:** ADR gnc-0001 (contracts/clock), gnc-0002 (EKF seam), and the E13-04 closed-loop
  `docs/benchmarks/e13_04_closed_loop_guidance.md`记录的基线

## A. 背景情况

E13-04 put a CW mid-course retarget law in the closed loop and it works (258/264 on the LEO-RDV-001
holdout). E13-05 asks the next question: *is the schedule-shaped feedback the right shape?* Two
standard replacements were implemented and compared on the identical seam — same truth physics, same
EKF and sensing stack, same planned departure burn, same perturbation and execution draws, same
grading — differing only in the feedback law:

- **LQR** (`CwLqrLaw`):被冻结的CW LQR从共享的里卡蒂序列中得来,饱和于地上.
  脉冲盖,完全没有限制模型.
- **MPC** (`CwMpcLaw`): 12-step (120 s) receding-horizon condensed QP over the same CW impulse
  模型,由于任务的安全限制 *内部* 优化器-每个脉冲的推力 盖,
  剩余 XQv 预算(流出 `sum|u|` 代用), 保持外接球场, 跨道走廊, 终端
  取向圆锥,和射程指数取向速度上限;终端费用按同一价格定价
  里卡蒂序列如此短的地平线仍然重视尾巴.

在进行任何方法比较之前,实验迫使三个结构决定;这些决定与数字一样是ADR的物质。

## 决定

1. **The terminal pair is scheduled, not law-dependent.** A single 3-DOF impulse cannot null both
   位置和速度:直接在接缝上测量,最受封顶的从终端燃烧的27 s
   由于速度权重(耐受性合同,0.2 m/s对50 m),留下了~148 m的残基.
   这是正确的支配。 因此,双臂(并且只能通过相同的`ManeuverPlan`对基准时间表)
   carries: trim at t_f−40 s / 3 m/s cap / velocity weight 0.25, arrival at t_f−20 s / 8 m/s cap /
   100)在固定时间点点点起`scheduled_burns`;反馈取代了基线的.
   MID-COURSE只重新瞄准目标. 法律在自己的预算门内 保留了未起火的火帽
   (`budget_available_m_s`),所以反馈勾选永远无法拉起终端对. 这使得
   比较一个干净的*中级法律*比较,把每个手臂都放在特派团内部
   机动合同。
2. **Feedback tracks the sample's own planned arc, not the hold point.** Both laws regulate
   `ρ − ρ_ref(t)`与样本实现的计划转移(同弧E13-04苍蝇)相对抗,故作:
   中途法是根据它如何遵守所下达的任务计划以及制约来判断的
   在计划将车辆放入的地方评估边距。
3. **MPC falls back to the LQR gain, never to coast.** A failed or non-finite SLSQP solve issues the
   冻结的再增加步骤,并增加基准报告的一个计数器。 指导性法则
   滴答使特派团付出了不只一次的代价,而这种代价可能使一个滴答的比值上升。
4. **预测是线性 - CW 在QP**——研究的既定设计假设:a
   120 s地平线 J2/drag相对效应为mm-cm,500下方有两道命令出道.
   约束在意。 如果未来的特派团缩小了这一差距,预测模型(而不是QP).
   是用来替换的

## 测量(完整的264-样本坚挺,平面图;见JSON).

| 手臂 | 成功 | 威尔逊 95 % | 终端有药量(米) | Δv 医疗 (m/s) | 实际存在的侵犯家庭行为 | 决 定 指 |
|---|---|---|---|---|---|---|
| 基线 | 258/264 | [0.951, 0.990] | 42.1 | 11.38 | 0 | 0.011 |
| LQR | 260/264 | [0.962, 0.994] | 45.8 | 11.50 | 0 | 0.36 |
| MPC | 255/264 | [0.936, 0.982] | 45.4 | 15.97 | 0 | 23.4 |

Paired exact-McNemar (Holm): neither arm's success endpoint separates from
the baseline (LQR 3↔1, p = 0.625; MPC 3↔6, p = 0.508; both violation
endpoints 0↔0). Failure *classes* move: baseline loses 6 samples to the
campaign safety checks, MPC to capped-arrival misses (6 `arrival_accuracy`,
worst 176 m) caused by its 6.05 m/s mean mid-course spend eroding the
terminal reserve; the four realized families held in every arm, with MPC
flying tightest to the walls it can see (speed +0.07 m/s, cone +9.8 m).

## 后果

- **Applicability.** LQR is the right default when the plan's constraint margins are wide and the
  机上电脑不是:每个决定是~0.36 ms,闭式并到达.
  260 / 264 与所更换的时间表相同. MPC在某地挣取成本
  the mission's own families bind — it is the only arm whose optimizer *knows* the keep-out,
  corridor, cone and speed ceiling, and it flew zero realized violations (14 036 fallback ticks, 15.7 % of decisions,
  表示 23 ms/ system – 仅以实时能力QP 解析器和10 s来支付.
  cadence).
- **The speed family is where a schedule-shaped law and a constraint-aware law can disagree about
  feasibility**: the plan itself flies inside +2.5 m/s of its ceiling at the closest approach, and
  早期使用比值的反馈法 已经没有什么了 MPC的地平线看到那道墙
  来了 LQR在勾子发现它发生。
- **Δv不是自由的,也不是歧视者**:25预算范围内的两个军火地.
  MPC的中途成本溢价来自逆脉冲而不受自身制约
  造型,可见于文物中的每相相相相相相相相相相相相相.
- **两个臂都没有实质性地改变终端统计**-错误为终端-pair-有限制
  (decision 1), so method choice is about constraint handling and compute, not arrival accuracy, on
  这个任务
- 基准中的身份保护人员在与基准臂发生任何分歧时重新显示基线臂并中止
  冷冻的E13-04文物;三臂号码只是因为护卫运行而相仿.

## 拒绝的替代品

- **法律范围内的终极燃烧**(每个臂在窗口端发射的共享再瞄准:被否决-
  它使武器在任务无法比拟的维度上有所不同,而且一个3-DOF显然燃烧.
  无法关闭两个宽容渠道。
- **MPC在解析失败后倒回海岸:**被否决了——在圆锥内500米处被滴出一滴滴.
  最坏的情况是存在各种制约来防止。
- **调节到控点而不是计划中的弧:**拒绝了——它会给法律分级.
  against a trajectory the mission never flies and hide plan-constraint interactions.
- **Hard `sum|u|` budget constraint in the QP:**拒绝支持平滑代孕
  (eps = 1 mm/s ≪ 执行错误)——非smooth版本需要NLP Z解码器,否则无法操作.
  进取.
