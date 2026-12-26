# ADR飞行实验室 -0006:限速起落指引(已声明为TVC链+后期意识定律).

- **Status:** Accepted
- **Date:** 2026-11-14
- **Deciders:** Recovery Robustness (Epic #248), E3-01 (#258), follow-up to
  R-05 (ADR 飞行架:-0003出行,`benchmarks/bench_r05_actuator_margins.py`.
- **Code:** `src/orbitopt/flightlab/recovery/landing.py`
  (`TerminalGuidance.tvc_lag_compensation`,
  `TerminalGuidance.tvc_lag_compensation_cap_deg`,
  `_lag_compensated_command`, `terminal_guidance_command`,
  `_ClosedLoopLanding`, `TERMINAL_GUIDANCE_E301`,
  `DECLARED_LANDING_ACTUATOR`), `src/orbitopt/flightlab/recovery/montecarlo.py`
  (`MC_PLAN_OPTIONS["landing"]`)
- **Evidence:** `docs/benchmarks/r05_actuator_margins.json`
  (`benchmarks/bench_r05_actuator_margins.py`),
  `docs/benchmarks/r07_nominal_dispersed.json`,
  `docs/benchmarks/r01_boostback_objective.json`,
  `tests/test_flightlab_recovery_terminal_guidance.py`

## A. 背景和问题

R-05问道"20分/s TVC分杀限制回收堆的成本是多少",并诚实回答但用钝器:限制器被剪入了法律的命令上,而伺服器则落后于Repo自己的JSBSim分会级模型(`gimbal_lag_tau_s = 0.2`,与`gimbal_rate_limit_rad_s = 0.35`并被宣布于`src/orbitopt/data/flightlab/jsbsim/aircraft/spike_stage/spike_stage.xml`,`<lag>`,再被`<rate_limit>`,再被旅行夹子)完全置入了会计范围. E3-01关闭了两个漏洞:声明的链条成为默认的恢复基准飞起,而指针停止将起动器视为纯损失.

连锁店比其个别要素更重要。 在恢复的蒙特卡洛(n = 32,种子 1,默认分散,相同的温暖起步和裁判 -- `docs/benchmarks/r05_actuator_margins.json`)上流出:

| 栏 | 着陆向导 | 成功 | 着陆 | 横向速度失败 | 已实现最大杀 |
| --- | --- | --- | --- | --- | --- |
| baseline_fl305 | FL-305定律,无限助动器 | 0.531 | 17 | 0 | 215.6分/秒 |
| r 05 _起动器 | + 20 deg/ skired 弹夹 | 0.500 | 16 | 3 | 20.0分/秒 |
| e 301 _ 后期 _ 天真. | + 0.2(系列,无赔偿) | 0.375 | 12 | 8 | 20.0分/秒 |
| e 301 _已申报 | + 滞后补偿(ADR) | 0.438 | 14 | 5 | 20.0分/秒 |

基线的"边际"是无限滑行假设的外形——R-05测量了54.9 deg/s(最大167.6)的平均触地相需求——而天真系列链以可移动的具体方式是残酷的. 每个附加的失败是`LANDING_LATERAL_SPEED_EXCEEDED`,基准JSON's `failure_records`中的每个样本轨道定位:这些失败都发生在后几百米,ZEM分支(`6 (−r − v t) / t²`)的需求在后一倒转; 一个需要0.2 s才能到达的 gi和20 deg/s才能到达那里,与倾斜圆锥相对抗的极限循环,并用1.1 - -5.3 m/s的平向速度左转. 转道没有"有点迟"到——在垫子的响应时间里,法律要求的是被宣布的开动者无法实际做的事情.

## 所审议的备选方案

1. **轻而易举地飞走 盲从** (`e301_lag_naive`)
   :诚实,但0.375,它将ADR交给了失败模式
   向导可以看到即将来临。 设为基准栏,而非默认.
2. **反应保留点火边界**:缩短分流时间到去.
   由起动器的反应时间,所以法律更早点出/保留.
   首先测量,拒绝 -- -- 它的前载 相同的无轨ZEM
   而不是躲开它 直接降落 点火
   boundary stays the FL-305 law's (ADR flightlab-0002).
3. **已键入调用计时器状态** (缩放为ZEM / PD)
   跟踪错误产生的收益:按标称的大小写网格衡量,
   在不固定终点站阶段的情况下降解跟踪;终点站阶段
   是时间问题,不是增益问题。 拒绝。
4. **让法律在两个出错点上看到引爆器** (通过):
   命令界面,ZEM分支停止时
   可追踪。 `TERMINAL_GUIDANCE_E301` (比例为20 deg/s,落后为0.2 s,
   `tvc_lag_compensation=True`)是默认值.
   `MC_PLAN_OPTIONS["landing"]`.

## 决定

`TerminalGuidance.tvc_lag_compensation`(需要一个已申报的`tvc_lag_tau_s`;关闭-位精确的FL-305 / R-05 -- -- 否则)做出两件事,两件事都来源于所申报的"τ",没有新的自由接头超过一个上限:

- **演员界面** (`_lag_compensated_command`):命令线索
  the lag state by its own tracking error, `u = d + (d − s)`, capped at
  `tvc_lag_compensation_cap_deg` (默认为10 deg) , 并且仍然有限杀.
  错误已经取自包装的 *模拟滞后状态*
  携带,而不是需求衍生工具 -- -- 一个可变整合步骤不能
  把它炸开 真正意识到的"金发"跟踪需求而不是跟踪需求
  一个响应时间,第一顺序的后退 停留在杀前
  限制器正好是`spike_stage.xml`所写的地方.
- **终端移交**:`t_h = t_go − settle_s − τ`在补偿下.
  转道的最后一个响应时间 由被关闭的终端法飞行
  (`lateral_damping_per_s`,`lateral_stiffness_per_s2`-已经是.
  overdamped PD, ω_n τ ≈ 0.09, so the lag barely touches it), because a
  ZEM在响应时间内的突起 正是所宣布的需求
  链无法跟踪。 没有补偿,FL-305交接点
  站稳了

## 后果

- 现在所有回收基准 默认使用已宣布的起动器
  (`MC_PLAN_OPTIONS["landing"] = DECLARED_LANDING_ACTUATOR`;R-01;
  R-07证据随即再生 (R-07名义上恢复)
  在两列中声明链; 堆栈列与所声明的相匹配
  (见上文栏)。 FL-305-时代证据文件保持比特-精确-这些
  基准在基线栏上标注`landing={}`.
- 宣布的连锁 仍然需要着陆 与无限制的溢出
  基线(0.438与0.531):四栏表的诚实解读
  FL-305堆起17起落需要~216 deg/s. 这个
  compensation recovers 2 of the 5 landings the naive lag loses and halves
  不低于平方速率故障计数(8- > 5-); 剩余值
  5是深角散射图(以JSON为基准记录),
  无20 deg/s起动器从走廊失落中轻而易举地着陆 -- -- 这是一种
  后退-客观问题(R-01 sistage),不是起落法问题.
- 被宣布的链条下有边际的名义地:封闭地;
  textbook-handoff case puts down with realised slew peaking at 18.9 deg/s
  (在针外)和补偿 收紧名义触地得分
  横向速度(0.030 - > 0.014 在交接箱上).
- `ActuatorMargin`记录`tvc_lag_compensation`,所以跑跑的假设
  `bench_r05_actuator_margins.py` 保持
  the four-column before/naive-clip/naive-lag/declared comparison and the
  每一次失败的样本位置作为长期证据。
