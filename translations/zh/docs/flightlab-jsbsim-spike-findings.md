# Flight Lab E4 — JSBSim 6-DOF spike findings (FL-401, #206)

E4去/去-去 ADR (Epic # 196.). 代码:`src/orbitopt/flightlab/sixdof/`,模型:`src/orbitopt/data/flightlab/jsbsim/`,检查:`tests/test_flightlab_sixdof_jsbsim.py` (在上方申报的阈值).

## 已经建成的东西

- `spike_stage`:从零开始写出一个液体相(J246为结构读取.
  only). 10 t dry + 60 t LOX/fuel (MR 2.5), Isp 320 s, 600 kg/s → 1.883 MN
  vacuum thrust, 100 s burn. Rocket engine + nozzle thruster with `<orient>`,
  two FCS actuator channels (lag τ = 0.2 s, 0.35 rad/s slew limit, ±5° travel)
  驾驶`propulsion/engine[0]/{pitch,yaw}-angle-rad`. 零空气动力学,
  没有地面反应,象征性喷嘴出口区(任何高度的真空推力).
- `SixDofSim` driver (jsbsim 1.3.3 Python API): geodetic/attitude ICs, ignite,
  节流阀、分级指令、SI的分步采样,导出到合同
  `BodyTrack` (框架`ECEF`) 有外列:之四 (出自`Tec2b`),
  body rates, gimbal cmd/actual (pitch, yaw), thrust, throttle, inertia,
  CG,高度,TVC瞬间.

## 起作用(计量,dt = 0.01 s)

| 检查 | 结果 | 宣布的容忍 |
|---|---|---|
| Vertical hop Δv vs. Tsiolkovsky − ∫(g − ω²r) dt, 30 s, throttle 1.0 / 0.5 | 2e-4 rel | 1e-3 |
| 推力 vs. Isp·g 0·ṁ. | 准确 (1e-9) | 1e-4 |
| 质量对m 0-ṁt | 在一个流动框架内 | 1框架+1千克 |
| 质量, Ixx/Iyy/Izz 严格减少; CG 移动后方( LOX向前) | 对 | — |
| 发动机耗尽后会饿死 质量 干燥 | 对 | 1公斤 |
| TVC分会与T·sin分会(_ stra-_ cg). | 准确 | 1 % |
| q(t) vs. QQ M/Iyy dt (1 s step) (中文(简体) ). | 0.6 % | 2 % |
| 精算师与一阶后期(图斯丁,半步后期) | 0.03% cmd | 1 % |
| 费率限制/ 旅行短片已执行 | 对 | 1e-6 |
| dt 二分之一分(0.01 → 0.005 s;20 s 被活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活活 *%pos/flown, *%v/speed,态度 | 1.1e-3,6e-4,0.027 °;体率1.4e-5 rel. | 2e-3, 2e-3, 0.05°; 1e-4 |

运行时间:~5克步/s单行本(全测试文件~5 s).

## 什么没有,有 恰克和工作

1. **`set_dt()` must come before `load_model()`.** FCS components (actuator
   延迟/ 速率过滤器) 在构建时缓存执行官 dt; 调用
   `set_dt`后悄悄地离开FCS 在默认的1 /120 s.
   动能使用新步骤(旗下反应出独立 **)
   frame*). Workaround: driver calls `set_dt` first.
2. **Locations need `<x>/<y>/<z>` child elements.** `<location unit="M"> 1 2 3
   </location>` 将无错误的描述为 (0, 0, 0) — CG, 所有坦克和推进器
   TVC产生零分秒。 没有警告
3. **气轴名称**为`DRAG/SIDE/LIFT`(+`ROLL/PITCH/YAW`;`MOMENT`等.
   are rejected. All three force axes are needed even when zero, and a
   `<ground_reactions>`元素必须存在(空是细).
4. **必须声明驱动程序写入属性** (`<property>` 英寸
   `<flight_control>`)或`run_ic()`失败.
5. **金巴标志 :**正数 `pitch-angle-rad` / `yaw-angle-rad` 在后方
   推进器给出了鼻下/鼻左瞬间; FCS应用增益-1如此.
   正面指令 ==-上 (q > 0)/鼻-右 (r > 0).
6. **一级延误:** 起火后引擎灯光一帧
   命令(推力 0 在框架1)和质量报告一个框架 stale. 两者都是
   O(dt)并让集成在 dt 中只聚合 **第一顺序**
   (误差减半,用dt来表示)——可被接受,值得注意的任何
   精确预算。
7. **Body rates are relative to the rotating ECEF frame** (`velocities/p,q,r`);
   惯性率为`pi/qi/ri`. 期望~ 1e-8 rad/s 跨轴率来自
   地球自转.
8. **无四角财产**;使用`fdm.get_propagate().get_Tec2b()` (返回 a)
   `numpy.matrix`;驱动程序压制了"待发"警告.
   欧勒角为一垂直车体所锁入的 gi.
9. **Packaging:** `jsbsim==1.3.3` is pip-only for our targets; kept out of the
   康达锁(锁测试禁止解锁`pip:`区段),并作为运出
   hash-stocked `envs/sixdof-requirements.txt`+`orbitopt[sixdof]`外加.
   内置的`<engine>` / `<thruster>`定义没有被使用——引擎和
   nozzle live in `engine/*.xml` referenced by `file=`.

---

# Flight Lab E4 — staging handoff spike (FL-402, #207)

## 已经建成的东西

`orbitopt/flightlab/sixdof/staging.py` + two child aircraft models
(`spike_booster`, `spike_upper` — the aft 25 m / forward 20 m segments of
`spike_stage`). `run_staging_scenario()` flies the stack 20 s (10 s in tests),
freezes the state (`capture_frozen_state`: ECEF position/velocity, Tec2b
quaternion, body rates, empty+tank mass), splits dry mass and remaining
propellant (`StageSplit`), spawns each child as a **fresh top-level
`FGFDMExec`** initialized purely through `ic/...` properties (+ an optional
momentum-conserving separation impulse along body +x), then steps both
instances interleaved in one process for >= 60 s. `to_flight_run()` emits a
valid three-body FlightResult v1 run (`stack` + two children parented to it,
children re-based onto the stack clock).

## 判断:工作——两个独立实例并存是可行的

2e5 N. s. s. s. dt = 0.01 s. 61 s. s. s. s. s.

* **质量关闭:**儿童总质量=冷冻堆积质量为8.8e-4克.
  (1.4e-11相对;剩余为JSBSim的内部 lb舍入).
* **Momentum residual:** 0.16 kg·m/s against |p| = 1.17e7 (1.4e-8 relative;
  declared tolerance 1e-6 relative + 1 N.s floor). The impulse itself is
  完全按簿记方式应用(+J上方 / -J 助推器 ).
* **Handoff continuity:** position to 2.1e-7 m, attitude bit-identical
  (0 rad),速度为 < 1e-6 m/s.
* **决定主义 :**全样本日志比特-等同再运行.
* **步骤顺序 :** `booster→upper`对`upper→booster`样本日志位同.
  ——这些例子除了过程之外,没有什么共同之处.
* **无渗出 :** 一宗书写的地产在另一起;
  节流阀/甘巴勒指令 使另一个样本不受影响

## 抓获和工作(jsbsim 1.3.3 Python捆绑)

1. **No state-injection API.** `FGPropagate` exposes only `dump_state` and
   DCM得到;一切必须经过`ic/`属性+`run_ic()`.
2. **`ic/h-sl-ft`为地理参照**而被冻结的状态为ECEF;
   `ic/h-agl-ell-ft`不承认. 工作周期:固定点迭代
   (纬度,h-sl)对已实现的ECEF位置(Bowring给出
   start point; converges to ~1e-7 m in <= 3 `run_ic()` calls).
3. **ECEF快注射**走过`ic/vn|ve|vd-fps` (NED:
   冻结点);旋转框的ECEF匹配是准确的( < 1e-6 m/s),因为
   `velocities/ecef-*-fps`本身是旋转框架.
4. **eular IC 来自正弦** (Euler为被locked锁起的垂直):旋转
   `Tec2b` into NED (`Tbn = Tec2b · R_n2e`) and read the 3-2-1 angles;
   round-trips to ~1e-10 rad. Tank contents written *before* `run_ic()`
   幸存下来并被使用——这就是分量注射点.
5. **`inertia/mass-slugs` runs one frame (mdot·dt) high while the engine
   burns** (already seen in FL-401): the frozen stack mass must be taken as
   `inertia/empty-weight-lbs + Σ tank contents`, 否则质量/运动
   簿记显示一个虚假的 mdot-dt( 6 kg here) 不匹配 。
6. **`--` inside XML comments is fatal**:JSBSim的解析器提升
   "not well-formed (invalid token)" on `load_model` (verified) — the child
   模型评论避免了双连字符(用em-dashes的ASCII出品是好的).

---

# Flight Lab E4 — attitude tracking spike + go/no-go (FL-403, #208)

## 已经建成的东西

`orbitopt/flightlab/sixdof/tracking.py`:一个SO (3) 在角-加速空间中用投出率回馈PID,通过*仪器直播*工厂增收`T·arm/I`(推力,Iy/Izz,CG从模型每步回读-增收时间表取消燃烧质量/CG/Iertia扫射; 加上3-DOF参考管道(OT `trajectory.csv`回放,ECEF-攀升高度比较,取消地相平面). 参考:`fl403_spike`固定式,由OT型机车从相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相 可再生与`scripts/fl403_record_reference.py`. 绘图 + 所有度量衡通过 `scripts/fl403_run_spike.py`(自 F-01起,任务 # 226, 一个报告生成器在正版 6上方 - DOF后端配置 `orbitopt/data/flightlab/sixdof/fl403_program_tracking.yaml`)再生,而不是实验切入点.

## 数字(dt = 0.01;ADR的完整表)

Whole-burn attitude error **0.51° max** (the t = 8 s pitch-over kick),
settled (t ≥ 60 s) **0.052° max / 0.032° RMS**; gimbal saturation **0.0 %**
of burn, peak deflection 0.47° of ±5° travel (commands also within travel);
MECO deviation vs 3-DOF: **−52 m alt / −2.0 m/s / +0.015° FPA**; dt-halving
agreement 58 m / 1.7 m/s / 0.034°; no non-finite states to MECO+5 s at
Mach 18.0.

Figures re-measured after the E6-01 (#273) engine alignment (see ADR-0009):
the pad thrust fell from JSBSim's near-vacuum 1.883 MN to the 1.677 MN the
2 m² exit and sea-level back pressure actually give, so TVC authority
(`thrust * arm`) is ~11 % lower and the loop flies closer to its actuator
lag. That shows up as a larger dt-sensitivity: −110 m / −52 m / −22 m at
dt = 0.02 / 0.01 / 0.005 s, a Richardson extrapolation of **≈ +8 m**. The
MECO deviation is therefore dominated by step-size-limited actuator/loop lag
(an implementation difference) rather than a formulation disagreement --
which is what the 500 m acceptance line is sized for.

## 在验收中发现:之四nion DCM方向

The first FL-403 revision reported a 24° early error and blamed the
program (near-vertical elevation slew "unachievable by TVC"). The real
cause was ours: `tracking.dcm_from_quat` returned the transpose of the
`Tec2b` that `jsbsim_driver.quat_from_dcm` encodes, and the launch IC roll
(φ = 90°) had been tuned until that wrong matrix read zero error — in
JSBSim's real attitude it was 180° off in roll, so pitch-over was steered
about the wrong body axes. Fixed: exact `dcm_from_quat`/`quat_from_dcm`
round trip, IC `(θ, ψ, φ) = (90°, 90°, −90°)` verified against `Tec2b`
itself (body x up / y south / z east; a nose-down gimbal tips the nose
east). Lesson: check attitude conventions against JSBSim's own matrices,
never only against our own helpers.

## 判决

**GO**-关于申报的标准,证据表和E5草案范围,参见`docs/adr/flightlab-0001-jsbsim-6dof.md`.
