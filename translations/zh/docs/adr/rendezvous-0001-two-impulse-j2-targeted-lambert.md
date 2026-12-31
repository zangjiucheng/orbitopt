# ADR会合-0001:双通J2-将兰伯特和被强制执行的地木(E12-03.

- **Status:** Accepted
- **Date:** 2026-11-24
- **Deciders:** E12 Orbital Rendezvous & Mission Operations (Epic #389), E12-03 (#393)
- **Code:** `src/orbitopt/rendezvous/`, `src/orbitopt/schemas/rendezvous-mission-1.0.json`,
  `src/orbitopt/data/leo_rdv_001.yaml`
- **Evidence:** `tests/test_e12_03_rendezvous_planner.py`, `tests/test_e12_03_lambert_earth_mu.py`
- **Builds on:** ADR relative-0001 (LVLH frames, `propagate_pair`), `orbitopt.lambert.cpu`,
  `physics_io`乐队检查

## A. 背景和问题

`lambert/cpu.py:solve_lambert_single` defaults to `mu=pk.MU_SUN`. That is right
for every interplanetary scene in the library and catastrophically wrong for a
500 km rendezvous — and *silent* wrong in the sense that pykep will happily
return a "trajectory": it is `physics_io`'s plausibility band that catches the
mixup, and only if the pair actually gets band-checked. E12-03 reuses this
solver for an Earth mission, so the default has to be structurally unreachable,
not merely avoided. Separately, the acceptance is *nonlinear*: the plan must
arrive within 50 m / 0.2 m/s of a 1 km Hold Point under J2 propagation, so any
model used to plan must be targeted against the model used to verify.

## 决定

1. **The mission is a config file, fixed before optimization.**
   `schemas/rendezvous-mission-1.0.json` + `data/leo_rdv_001.yaml` (LEO-RDV-001:
   500公里目标,490公里追逐者,20公里初步分离,1公里被V-起活地.
   Point, 25 m/s budget, 5400 s drift window, 1400–3600 s transfer window,
   出站口为y = − 8000,容能为50/0.2/s. 计划很严格
   (没有未知的密钥); 加载器添加了交叉检查, 计划无法
   express — in particular `dynamics.mu` must **equal the exact packaged Earth
   值为 ** ** `3.9860044150e14`,所以这个配置家族不能默默地给另一个命名
   中央机构。
2. **Plan model == verify model: full `propagate_pair` with configured μ and
   J2.** A two-body Lambert solution is the *initial guess only*. Measurement
   drove this: iterating the aim point (`aim += miss`) under J2 has gain ≈ 1 —
   转移和持有轨道之间的相差J2为
   ~ 6.5 km at 1200 s tof并不会收缩-所以它从不聚合;牛顿上.
   the *departure velocity* against the full propagation converges in ≤ 4
   iterations (numerical Jacobian from one batched 4-pair `propagate_pair`).
   The arrival aim is the predicted chief state at t2 re-expressed as a hover
   所以牛顿残留的*实值*的接受错误
3. **The optimizer searches the user's window, never outside it.** Golden-section
   over tof ∈ [tof_min, tof_max] minimizing total Δv; a plan that cannot cross
   `drift_max_s`内部的漂移门 而不是拉起窗户
4. **μ防御是三个独立的网.** (a) 上文描述的平等检查;
   (b) 每个规划员呼叫网站明确通过`mu=cfg.mu`作为关键词;
   (c) 回归测试——对一对LEO的默认-微调必须提高
   `PhysicsIOError`, 和一个猴子的间谍 在`planner.solve_lambert_single`
   声称每个记录的μ完全等于被包装的地球值。

## 后果

- 一对LEO 交给解答器的*默认*μ 在太阳波段响亮的失败
  检查( `|r| outside [1e7, 1e13]` ) ; 两端关闭无声路径 。
- Reference plan (deterministic, ~10 s): gate at t1 = 560.6 s, tof = 3389.0 s,
  total Δv = 10.34 m/s (margin 14.66 m/s), arrival position error 5·10⁻⁷ m and
  relative speed 5·10⁻¹⁰ m/s under the verifying propagation — the acceptance
  由于计划员是
  目标在同一传播器上 接受继续。
- 验收判决只存在于`verify_plan`(失败的检查不能)
  提高——例如预算过于紧凑,使支票翻转,不会中止);
  `plan_rendezvous`只在配置下*没有计划*起.
- 范围是近圆形单曲V- bar家族的参考任务
  住在这里。 多脉冲转移、椭圆目标轨道和有动力终端
  • `plane_normal`平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起平起
  Lambert)和`max_revs=0`选择被固定在规划者,而不是配置.
