# ADR 飞行盘 -0010:由JSBSim 上升段 起跑(E6-02).

- **Status:** Accepted
- **Date:** 2026-11-15
- **Deciders:** E6 6-DOF Production Maturity (Epic #265), E6-02 (#274)
- **Code:** `src/orbitopt/flightlab/sixdof/guided_ascent.py`,
  `benchmarks/bench_e6_02_guided_ascent.py`
- **Evidence:** `docs/benchmarks/e6_02_guided_ascent.json`,
  `tests/test_flightlab_sixdof_guided_ascent_jsbsim.py`
- **Builds on:** ADR flightlab-0007 (production aero path), flightlab-0008
  (抽样数据控制),飞行仪表-0009(引擎对等);FL-402中转
  adapter, FL-403 PID-on-production-path, F-06 two-stage scenario

## A. 背景和问题

之前的每张唱片都停止了完全的制作循环:

- ADR 0007 flew the production airframe under the *native* law, open loop,
  并公布残片;它明确离开闭路生产
  path to E6-02.
- FL-402 证明 JSBSim 起放适配器(运动保护地产)
  注射),但仅在~150 m/s hop上,其绝对交接位置
  容忍度(1e-6 m/1e-6 m/s)是有意义的.
- F-06's two-stage mission (ADR 0002/0004) closes the loop with staging —
  但只在原生植物上
- FL-403关闭了生产路径的回路(PID,TVC遥测),但是.
  never reached MECO, let alone separation.

E6-02的接受是相交:一个**闭路引力转动TVC并启动JSBSim生产模型**,每相对已宣布的受限量进行分级,由信道(动力学/指向/集成/模型.

## 决定

`e602_scenario` / `run_e602_study()` 在`guided_ascent.py`:

- **车辆:**出品70 t堆 (E6-01对齐引擎,已打包)
  `spike_stage_aero` tables), split at t = 95 s into 4 t / 6 t dry and
  0.4 / 0.6 propellant — FL-402's split fractions, on the E1-04 vehicle
  (不是F-06's 80 t变体).
- **Guidance:** the F-04/F-06 gravity-turn waypoint program, steepened from
  110 s到**140 s**再按住. FCS在生产中落后了110 s.
  斜坡将 AoA 驱动至 15.21 °, 在 ± 15 ° 表信封外(列表)
  在140 任务高峰 在11.7 °。 这是一个
  披露生产路径的指导设计选择.
- **Law:** FL-403's production PID (`PidGains` defaults, no packaged
  由两家工厂自行制造的模型;
  在0.05 s.
- **Pad:** 28.5° N / 80.6° W (the F-05/F-06 lineage pad). The equatorial
  试验了FL-403的便利框架,*本地语言* 二相
  tracker azimuth loop drifts ~42° there versus 4.3° at the Cape pad —
  假设选择术 法律的方位角测量, 不是JSBSim -vs -
  土生土长的残留,所以研究的运行方向是系系被调取的地方.
- **显示 :**指挥MECO在分离(E6-01语义),10 kN·s.
  身体+x、FL-402被财产注入的儿童的冲动,延迟
  103 s 在`spike_upper`上点火(它不携带空气——它继承)
  the stage-1 spike engine and burns out ~3 s later; disclosed).
- **阶段限制表** (`E602_PHASE_CONSTRAINTS`)被宣布为:
  测量前的理由:动力相有6 °峰值/3.5 ° RMS;
  ^ 15 ° AoA 在制表机身上 (25 ° 在无空气儿童上),其中:
  绑定结构门是`q·alpha ≤ 5e5`, 海岸相是
  未激活(F-06的零海岸指令),因此只能通过闸口.
  最大- Q- 衍生出的数量; 报告海岸的姿态漂移,没有门
  (E1-02学科.
- **设置账簿检查**保持FL-402的绝对位置容忍度
  但以 ** ** 来回行幅缩放的方式重新表达速度 / 动力 / 姿态
  与交接状态** ** (5e-6相对;1e-5 rad Euler重排相邻)
  投出90:FL-402的绝对值预设其跳出状态;在~4 km/s
  separation state the property round-trip (m/s ↔ ft/s, NED ↔ ECEF,
  eular-deg)与该州相接的平面. 土生土长
  关闭这些在 1e-12 , 区别是注射路径本身
  会计核算,归结于**模型**频道.
- **Ignition schedule tolerance** is 1.5× each plant's onset *observation*
  周期(JSBSim钩子的整合步骤,土著的样本网格)
  研究):0.03 s vs 0.3 s.

## 测量(dt = 0.02 s,样本0.2 s;所有38检查合格证).

| 公吨(装有电) | 联合统计局 | 本地语言 |
|---|---|---|
| 最大姿态错误 / RMS | 0.44° / 0.22° | 4.26° / 2.57° |
| AoA 最大 / `q·alpha` 最大 | 11.7° / 3.9e5 | 11.6° / 4.0e5 |
| 最大数量-Q | 71 353 pa | 71 180 Pa (0.24%相接) |
| TVC比分分/饱和 | 0.96 / 0 s | 0.99 / 0 s |
| 装入质量/动力 | 准确 / 92 N. 往返旅行 | 准确/准确 |

Upper powered phase: 6.13° / 6.15° peak on the two plants — the two laws
agree to 0.02° once the *same* actuator-free child dynamics face them.

## 剩余归属(接受的四个渠道).

- **动态** — 0.076 ° 最大 cmd — 实际偏移滞后(生产FCS 滞后)
  parameter 5.0, i.e. tau ≈ 0.2 s, rate 0.35 rad/s, vs the native
  法学- 内部 0.1 s 驱动器; 55% 命令- 峰值差异相同
  程序: 不同的起动器和每帧惯性
  簿记.
- **guidance** — the att-error *pair* (0.44° vs 4.26°) is the guidance
  channel itself: PID-on-live-instrumentation vs 0.05 s tracker ticks. Both
  坐在他们自己的6 °带内, 土生土长的一面与FL-605相匹配
  分系测量 (4.77 °). 跨法协议乐队(5 ° 峰值 /)
  3 ° RMS)从这些分系号码中宣布,而不是从共同的真理中宣布.
- **integration** — pad thrust 3e-6 rel, max-Q 0.24 % rel, separation state
  ~ 0.17% rel; dt-halving 分流高度由 5.8e-4 (JSBSim)和
  7e-7 (原生):这两种植物在所发运的阶梯上被电网接通.
- **模型**-以上地产注入回转带;海岸.
  姿态漂移(92 ° 两种植物相去甚远,0.29 °)是两个未活体.
  在同一中心重心下,不是法律差异。

## 后果

- 生产道路现在飞来飞去, 阶段并重新燃起,
  CI; `tests/test_flightlab_sixdof_guided_ascent_jsbsim.py` 警卫
  承诺学习 加上一个活的短跑。
- FL-402的绝对交接能耐范围为低速交接;
  高速中转必须使用缩放波段(`guided_ascent.py`出口)
  常数。
- 海岸态度没有经过设计;任何未来的恢复模式
  研究需要自己的海岸法和自己的制约表。
- F-04追踪器的赤道平方位角漂移记录; a
  未来想要赤道地盘的任务应该固定测量,而不是移动
  任务

## 所审议的替代品

- **JSBSim植物的原生法**-拒绝:接受要求
  TVC *and* the production path; FL-403 already shows the production law
  本机身上悬挂MECO高度至0.4°.
- **F-06's own 80 t vehicle**-被否决:E6分出出产-成熟.
  vehicle (E1-04 70 t), and F-06's own record stays native-only.
- **110 s 程序+更宽的AoA波段**-被否决: ±15 °是限制
  表格信封(physics),不是调音节点;而是程序移动了。
- **Keeping the equatorial pad and widening native bands to 45°** —
  拒绝:将追踪器的仪表动能分级为
  植物差异 毒害接受要求的比较
