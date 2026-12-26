# ADR飞行实验室 -0004:从独立物理验证分离出后端自查.

- **Status:** Accepted
- **Date:** 2026-11-14
- **Task:** E4-01 Independent 6-DOF Verification (#261), parent epic E4 Verification Assurance (#249)
- **Contract:** Flight Lab v1 `verification.json` (`schema_version` stays `1.0`; `backend_self_check` is a new **optional** property)

## A. 背景和问题

The Flight Lab run contract carries three independent Gate-B verdicts
(`optimizer_converged`, `physics_verified`, `mission_constraints_passed`). Two
backends fill `physics_verified` with **different meanings**:

- **3-DOF (OpenTsiolkovsky):** `physics_verified`是这个计划的结果
  独立 tudatpy 插入 **重飞**-一个 *变化* 宣传器
  重新整合海岸/插入状态和门-G5元素驱动检查
  评断(`orbitopt.flightlab.simulate.orbit_refly`. 这是真的
  cross-model verification.
- **6-DOF (JSBSim, formal backend, task #226):** `physics_verified` was simply
  JSBSim的*拥有*在运行中的检查(无限制状态、质量)
  簿记、交接的连续性、跟踪范围。 这就是整形师
  **为自己担保**,不是一个独立的检查——同字段名的意思
  两样东西 绿色的6-DOF无声地声称有保证
  从来没有

两项要求都未能幸存的验收审查:验证旗必须反映除生产者之外的其他东西的证实,或者不得设置.

## 决定

将这两个想法分成两个字段,给6-DOF-后端的同名*独立*-Z物理检查3-DOF-Z已有:

1. **New field `backend_self_check` (optional bool/null).** The conjunction of
   生产后端自己的支票。 每个适配器编写
   (`opentsiolkovsky._verification`;`sixdof.run_ascent`;由" spike"和" spike"作"被"被"被"被"所"所"所"被"被"被"被"所"所"所"所"所"被"被"被"被"所"所"所"所"所"被"被"被"被"所"所"所"所"所"被"被"所"所"所"所"被"被"被"被"所"所"所"所"所"所"所"被"被"被"被"被"所"所"所"所"所"所"所"被"被"被"被"所"所"所"所"所"所"所"所"被"被"被"被"被"所"所"所"所"所"所"所"所"被"被"被"被"被"被"所"被"被"所"所"所"所"所""所"被"所"被"所"所"所"所"所"所"被"所"所"所"
   司机们 因为它是可选的,用 `.get(...)` 读取,运行目录
   written before this field existed read back as `None` and still validate.

2. **`physics_verified`现在两个后端都意味着一件事:**的结果
   独立再飞 / 交叉-模型检查——从不使用出厂自言自语.
   `None` = 无独立再飞跑 (未评估),从未通过.

3. **6-DOF independent re-fly.** `simulate(backend="6DOF")` calls
   `simulate.orbit_refly_6dof`:
   - 读取跑道的海岸/插入状态(ECEF,如6-DOF跟踪),
   - 通过帧桥自转固定地 → GCRS
     (`orbitopt.flightlab.frames.to_gcrs`, carrying the `ω × r` velocity term),
   - 输入 GCRS 状态为 **不变** `_refly_gcrs_state` 核心(并输入
     same tudatpy point-mass propagation and Gate-G5 drift checks) that
     `orbit_refly` uses for the 3-DOF state.
   海岸状态不是封闭轨道的垂直跳出/亚轨道情景读作**未评估**(`physics_verified=None`),绝不是物理故障. 如果帧桥或tudatpy不可用,则支票为未评估 (`REFLY_BACKEND_ERROR` / `REFLY_BACKEND_MISSING`)——绝不是假的`True`.

4. `checks.evaluate`和回收合并了**保护**两个字段;
   `simulate`接线`backend_self_check`通过再飞判决.

## 后果

- A green 6-DOF `physics_verified` now carries the same weight as a green 3-DOF
  一,独立宣传员同意. 无法评估的地方,实地
  读`None`,跑的假设说原因.
- 后端的自相矛盾性仍然被记录下来,并且诚实——它刚刚转移到了
  `backend_self_check`,所以自摸从不会被误认为是确证.
- 字段是添加/可选的,所以现有的运行目录和CLI
  `orbitopt flight simulate` / `optimize` 两者均打印
  分别判决。
- 接受限制:6-DOF再飞为点质量再融合.
  coast state (matching the 3-DOF lineage's own re-fly), not a 6-DOF re-run; it
  verifies the orbital state the ascent produced, not the attitude dynamics.
  态度/actuator忠于是FL-401/402/403的故事(ADR飞行实验室;-0001),
  追踪到它自己的支票。

## 证据指数

- 字段+语义:`src/orbitopt/flightlab/contract.py` (`Verification`),
  `src/orbitopt/schemas/flight-result-1.0.json`.
- 3-DOF再飞地心和6-DOE-GCRS桥入:
  `src/orbitopt/flightlab/simulate.py` (`_refly_gcrs_state`, `orbit_refly`,
  `orbit_refly_6dof`, `_simulate_6dof`).
- 适配器记录自查:`adapters/opentsiolkovsky.py`,
  `adapters/sixdof.py`.
- 测试:`tests/test_flightlab_contract.py`(回合/遗产-默认/)
  独立),`tests/test_flightlab_simulate.py` (桥令+失败)
  路径), `tests/test_flightlab_sixdof_backend.py` (适应自检查,而不是
  物理学。
