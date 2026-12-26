# ADR飞行板 -0011:上相制导信封 (E6-03).

- **Status:** Accepted
- **Date:** 2026-11-16
- **Deciders:** E6 6-DOF Production Maturity (Epic #265), E6-03 (#275)
- **Code:** `src/orbitopt/flightlab/sixdof/guidance_matrix.py`,
  `benchmarks/bench_e6_03_guidance_matrix.py`
- **Evidence:** `docs/benchmarks/e6_03_guidance_matrix.json`,
  `tests/test_flightlab_e6_03_guidance_matrix.py`
- **Builds on:** ADR flightlab-0002 (closed-loop two-stage mission), ADR
  -0006(限速着陆引导 -- -- 服务器模型)
  E1-03 / F-07 (共享的上相法及其单相被披露)
  假设点)

## A. 背景和问题

E1-03 cut the 6-DOF/3-DOF upper-stage altitude difference from 235 km to
1.65 km, and disclosed that the result was obtained on a **non-parity variant**
(1 t upper dry mass, 7 t propellant, 3 deg gimbal, one 220 km target, the F-06
pad on heading 090). One scenario point says the law is *shared*; it does not
say where the law works, and three questions were left open:

* **Is the result target-dependent?** 220 km was the only declared orbit.
* **Is it inclination-dependent?** No inclination was ever declared -- the
  28.3 deg F-06所继承的只是上升段所意识到的.
* **Is it the law, the vehicle or the servo?** When a cell misses, "the guidance
  不准确”不是发现; 6.5 t坦克干燥; 0.02 rad/s
  无法追踪的伺服器 无法终止的法则看起来都一样
  一次失忆的容忍布尔。

E6-03的接受是所有三轴的矩阵,每个被命名出错的原因,包括完全没有TVC轴的ORIGINAL F-06车.

## 决定

以**已宣布的有规则归属的艺术**为基体,而不是一连串跑道:

* **One law, one runner.** Every guided cell flies the *identical*
  `UpperStageGuidanceSpec`通过所包装的`run_mission`;只有所申报的.
  `ParkingOrbitTarget` (海平面, 轨道倾角, 容受度)和单元格的
  车辆/服务费变动。 没有每个细胞增益调试:每个点的调试会测量
  调音,而不是法律。
* **Guided cells hold the stack wet mass at the parity 78 t and the upper-stage
  wet mass at the parity 8 t**, so the tank *split* is the payload axis. The
  -1型机车 姿态程序和分离簿记是
  每个导盲室都有同样的飞行
* **Inclination is realised by launch latitude on a due-east heading.** The
  原生植物有一根TVC轴而无一岸 -- -- 45地克探测器
  dog-leg heading put the rigid body in a 179 x 7 567 km orbit, so dog-leg is
  并且不会是一个诚实的测试。 等级
  轨道倾角为地对地中心
  垫子的纬度转换(~0.19 deg,在已申报的1 deg内)
  band),每个单元格记录而不是隐藏.
* **启动轴是故意两次应用的**:单元格的旅行限制
  设置 BOTH `RigidBodyEngine.gimbal_limit_rad` (植物)和
  `TvcActuator.limit_rad` (servo). 一个轴,不是两个可以不同意的把手.
* **错失按规则归结于记录的可观察者**,依此顺序:
  TVC旅行-> *车辆能力*; 插入一个精确的后端 - >
  *行为者制约*(无起动点-质量双相为控;
  每个后端与终端轨道**收紧**运行干燥,超过目标
  圆 - > *车辆能力*; 其他任何东西 - > *指导*. 歧视者
  最后两个轨道之间是终点轨道的**能源**
  (`a_terminal - r_target`),不是推进剂布尔: 油门追踪到
  关闭在干燥油罐的尽头 与命令的断层是分不开的
  所以,每张唱片中都有`burn_ended_by`
  `{no-law, still-burning, depletion, law-cutoff}`.

## 测量(17细胞,dt = 0.05 s,每个细胞都有原生后端).

6细胞插入,11出错(7指向,3车能,1起动器约束;参见`docs/benchmarks/e6_03_guidance_matrix.json`.

* **Inclination axis -- no dependence found.** At 220 km the stage inserts at
  28.5;45.0;51.6;近拱点;+5.3;+0.5;+2.6;和+2.4;
  +0.8/+0.9 km (3-DOF/6-DOF) and a cross-backend periapsis difference of
  0.09-4.84 km. The E1-03 result is not a pad-latitude accident.
* **高地轴 -- 以BOTH为终点,按标准,不是坦克.** at
  180 km the cutoff fires with 478/484 kg left and periapsis inside the band
  而远拱点则坐落在外方的+52.8/+50.8:标准分.
  近拱点和远拱点随后. 从260向上行走
  近拱点从不关闭目标,舞台燃烧而耗尽,
  over-shoots (+5 647 to +7 096 km apoapsis). The tank is exonerated by the
  300公里处的200千克MORE推进剂使失事情况更糟.
  (+6 862 -> +17 763 km apoapsis), which only a termination failure does.
* **Payload axis -- the heavy stage is a vehicle limit.** 1.5 t dry / 6.5 t
  propellant runs dry with its terminal orbit 23-88 km *tighter* than the target
  180和220 km (5 581/最理想预算与所披露预算相比)
  变体为6 933 m/s;而0.8 t / 7.2 t变体为220 km插入.
  与披露的相同。
* **Actuator axis -- one constraint failure, cleanly separated.** The derated
  (2 deg / 0.05 rad/s / 0.15 s) and wide (5 deg / 0.15 rad/s / 0.08 s) sets
  插入。 2 deg / **0.02 弧度/秒** / 0.25 s 点-质量双相仍插入.
  (+5.3 / +8.5 km)而硬体以近拱点 6 217 km 下方为地.
  目标轨道和 轨道倾角 41.6地克 -- -- 伺服器,而不是法律,而不是
  有足够的推进剂可以指责。
* **The original F-06 stage** (2 t / 6 t, zero gimbal travel) cannot have the
  即时法则; 4 620/s 预算的开通环路 其近拱点地.
  3 082 km (3-DOF) / 2 718 km (6-DOF) low, and the two backends disagree by
  365 km -- the pre-E1-03 baseline, recorded so the matrix is not all good news.

## 后果

* E1-03索赔用信封重述:共享法插入此内容
  stage at 220 km (and at every declared inclination) inside +/-25 km / 1 deg;
  它不插入到180公里,也不终止于~240公里. 两者
  界限是**截断标准**,不是车辆的 - 下一个方向
  任务应添加能量/ 远拱点 终止期限,而不是更大的罐.
* `docs/flightlab.md`(E6-03)报告矩阵并链接到研究;F-07.
  block 的“共享定律并不意味着一般准确性”现在被测量了
  而不是断言。
* 矩阵是基准,不是单位测试: 17细胞×2后端为~15分.
  of CPU. The test module locks the committed study (schema, coverage,
  E1-03点的乐队)和
  在`slow`下重新显示一个单元格。
* `burn_ended_by`现在是记录词汇的一部分:任何未来的错漏分析
  在指定原因之前,必须先将受命停产与干油罐区分开来。

## 所审议的替代品

* **按情景点显示法律** (重力- 期增益, 命令- alpha 限制)
  直到每个单元格插入:在 300 km - `gravity_term_gain=1.0`和
  `command_alpha_limit_deg=15` both made the over-shoot worse (+18 266 and
  +36 423 km apoapsis). Rejected: the acceptance asks what the shipped law does.
* **通过发射方位角宣布 轨道倾角** 有狗腿:如上被否决.
  (植物不能飞;结果将是方向-程序蒿)。
* **只有近拱点的分级,就像截取一样**:被否决了——正是
  blindness that makes the 180 km cell miss. Periapsis, apoapsis and inclination
  被评为与公开的容忍度相对应。
* **将干燥的罐子放入车辆**:被拒绝,因为法律不能
  也终止空出油箱。 终端轨道的能量将它们分开.

## Follow-through: E6-05 (task #292)

后果要求下一个指导任务"一个能/远拱点终止期". 它现在存在,信封没有移动:

* The cutoff is a two-sided insertion box (periapsis *and* apoapsis inside the
  远拱点 - 边距代理, 并带有调用- 远地点
  planning guard of one declared tolerance (25 km) that exists only to keep the
  当盒子坐落在当前轨道下时,制导目标有限,以及
  apogee-ceiling hold that trims tangential command once the box is armed.
  暂停是默认的(`apogee_ceiling_gain`);矩阵飞行是8e-4.
* The matrix was re-flown on the generalised law: the same six insert, the same
  eleven miss, zero unexpected. The law change is verdict-neutral on every cell.
* The seven guidance-class misses split into two mechanisms, both measured:
  **six**与终端轨道耗尽 *范围*与目标和近拱点
  仍然不足的乐队地板 而坦克空空—— 盒子从不手臂,
  任何断接、盖子、饲料或持具,都不能武装它。
  重新标出“车辆能力”
  与 ADR 的最后一个选项 相矛盾 。
  **One** (a180-i28.5-V1-A1) is the overshoot this ADR diagnosed: the box
  *将*臂,但远拱点已经过天花板;
  远地点 的反向修正 实际是无法实现的
  ± 30 ° 速度-帧命令夹(速度30 °以内的任何命令)
  矢量为 ≥ 87%平分),因此 近地点通道仍为 30 – 70 km
  超过天花板。
* Widening that clamp to 45° converts the a180 cell on both backends
  (-21/+17 km, 517 kg to spare) — and flips a220-i45 and a220-i51.6 from
  插入到 3 – 6 km *下级* 地上 近拱点,并有 220.
  reference cell's own periapsis margin down to ~1 km. One shared law cannot
  与另外两个单元格一起购买; 30 ° 保留,拒绝记录为
  信封的边界。 过度射击类的转换需要一个定律
  命令超出机体可实现的 AoA 窗口的姿态(a)
  投出-倒置/制动-打出相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相
* JSBSim频道(`sixdof/jsbsim_matrix.py`,
  记录`benchmarks/e6_05_jsbsim_matrix.json`:每条腿重新启动JSBSim at
  the native run's frozen separation state, and 16 of 17 verdicts agree. The
  exception is a220-i28.5-V1-A3 — the cell this matrix already attributes to
  服务实现——用480公斤推进剂切断了JSBSim
  原生刚性体耗尽的地方(6.85%推进剂历史)
  divergence, recorded and expected, not gated away). On the six inserted
  单元格 引擎历史 同意 0.05%, 截取时间为 < 1 s,
  0.00 °在所交漂移上增大
  点火; 预想的缺失细胞会燃烧出追逐无法到达的目标
  并且根据他们的判决来判断 这在两条频道上都是错的

## Follow-through: E10-08 (task #305) -- the guidance class converted

E10-08请求在引导级失事上提供更宽广的信封,但没有用放松的乐队购买. 阅读六个"耗尽"在跟踪上缺失,而不仅仅是终端元素,推翻了E6-05的最后发现. 在260上,舞台峰起于227公里处,`v_r`从零穿过,再将其余的坦克横向燃烧. 振荡的近拱点永远不能超过电流半径,所以盒子不能起臂. 法律从未飞到目标*半径*. 其`Lambda`目标速度仅限,因此攀升是随手所剩的:2公里/秒垂直速度和326公里弹道远地点点火. 能源规则是正确的(比目标宽上千公里的地铁轨道),具有约束力的限制是法律,而不是三角洲-v预算。

**Decision.** The shared law gains a terminal-radius radial channel
(`upper_stage` module docstring, E10-08), on for every guided matrix cell
and off by default (the F-07 point is untouched):

* **Radial plan.** The classic PEG radial channel: a vertical thrust
  fraction `s(t) = A + B t` that lands `r(T) = r_target` *and* `v_r(T) = 0`,
  使用封闭式 推力 组件 `L, J, S, Q`. `T` 解析后
  计划水平的推力 整体购买的正是缺失的水平
  开快. 12 s下方去去去去去去去去去去去去去去去去去去去去去去去去去去去去去去去去去
* **Settle cutoff.** Inside the declared band the burn continues while the
  下一个控制样本预计会降落在靠近圆圈的地方, 在同一处
  边 在~20克被划入了0.05的少数样本.
* **q-alpha limiter.** The 30 deg pitch-bias bound becomes
  `clip(30 000 Pa deg / q, 30, 90)`. q Q Q 1 kPa和
  opens only near vacuum (q ~ 10 Pa at the ~90 km ignition). Inside the fixed
  30 deg clamp the plan cannot point below the steep handoff velocity vector,
  而这正是它所需要的权威。
* **Shared command history.** The command is held prograde until ignition
  至於灭亡的灭亡者,已在那里繁殖了。 命令被击毙是6 deg/s,而不是
  E1-03 3 deg/s. At 3 deg/s the end-game swing from the plan's pitch-down
  无法使僵硬的身体穿过
  乐队在300上。 在10 deg/s每个单元格中插入,但JSBSim PID的滞后
  the commanded slew by 5-8 deg, over the E6-05 5 deg arrest allowance. At
  6 deg/s 增长为0.4 deg.

**计量** (`docs/benchmarks/e6_03_guidance_matrix.json`,17细胞,均为原生后端):**12从6上插入,无意外判决.**.

* **Converted.** Five of the six depletion-class guidance misses (a260,
  a 300,一300-一V2,一260-一45,一300-一51.6,多射出一180现在.
  插入两个后端。 在法律的断层上结束
  65 -684克还剩;最糟糕的近拱点误差为-22.1克.
  (a220-i51.6, point mass). The six E6-03 insert cells still insert, and native
  点-质量/刚体推进剂同意每插入一公斤10
  电话
* **Still misses, and why.**
  * **a400: vehicle-capability.** No continuous full-thrust burn from this
    handoff arrives level at 400 km. The radial plan needs `|s| > 1` (more
    than all of the thrust vertical) over the whole burn, and the stage has
    no coast or relight. The unchanged attribution rule now names it a
    capability limit: dry tank, orbit 1.7-1.9 Mm *tighter* than the target.
    That label comes from the data, not from a relabelling.
  * **V3 heavy stage at 180 and 220 km: vehicle-capability.** Unchanged:
    dry tank, orbit 59-211 km tighter than the target.
  * **A3 rate-limited servo: actuator-constraint.** The point mass inserts
    on the same command and the rigid body does not.
  * **F-06 original stage: vehicle-capability.** No TVC axis, so no law.
  * 这些没有经过, 和容忍都没有移动。
* **Alternatives measured and rejected.**
  * 计划到达级别`s(T) = 0`(平方`s`):从此不可行
    handoff above 220 km, because it needs `s(0) > 1`.
  * 适应性水平-到达权重:不连续地计划
    a300 regressed to -133 km.
  * 领先地平线上的海平面终端:
    outruns the 3 deg/s slew.
  * A 5 终端接力:僵硬的车身在300上扫过乐队.
  * 先前的命令语义(在僵硬的
    body and JSBSim, only from ignition on the point mass): a ~70 deg
    command step at ignition for the frozen trackers. The result was a 35 kg
    native/JSBSim propellant split on a180, over the 0.5 % parity gate.

**JSBSim parity** (`docs/benchmarks/e6_05_jsbsim_matrix.json`, re-flown on
the new law from each cell's native frozen separation state). All 130 E6-05
checks pass, with no gate re-declared.

* **Verdicts.** 16 of 17 agree. The single difference is again
  a220-i28.5-V1-A3, the cell attributed to the servo realisation
  (`verdict_difference_expected`):JSBSim在1.15 deg/s servo上插入.
  当地僵硬的身体会耗尽 17 / 17相匹配期望.
* **Co-inserted cells.** Propellant histories agree to <= 0.11 %. Cutoff
  times agree to <= 1.0 s, on the native 1 s sample grid. The powered-window
  attitude growth over the drift handed at ignition is <= 2.3 deg.
* **Terminal elements.** The median |d_periapsis| / |d_apoapsis| between
  JSBSim和原生地为12.0/3.1公里. JSBSim的0.01控制台阶让
  settle cutoff stop within ~0.4 km of the target periapsis, where the native
  0.05起步停站至~22相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相距相相距相距相距相距相距相距相距相距相距相距相距相距相距相距相相相相相相相相距相距 两者都在宣布的乐队内.

**Consequences.**

* E1-03信封声明再次被重述:共享法,与
  E10-08频道,将这个阶段插入到180 -300公里处和所申报的每一站.
  轨道倾角 内+/-25 km/1 deg 三所植物上.
* The next envelope boundary is 400 km. It is a mission-profile limit (no
  海岸或再光线),不是法律限制,所以扩展需要从海岸到远地点.
  燃烧,是一种车辆/序列变化。
* 定点截断的准确性为~20克的控制步骤. 矩阵
  想要比 ~ 20 在原生植物上更精细
  高层控制间隔,不是不同的定律。
