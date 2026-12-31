# 参考容忍度审计(E8-04)

与承诺的参考数据进行比较的每一个回归都必须是可复制的**有点公平**:相同的输入,相同的锁定的包堆和相同的地球取向. 当一个波段改变时,这个页面和参考文献中的机器可读审计的`PROVENANCE.json`记录了*为什么*,从旧值到新值. CI运行了`scripts/fl601_reference.py tag-check`,因此在参考目录下没有`[fl601-reference-update]`承诺的diff失败了;而`tests/test_e804_reference_data.py`如果此页面的容能块从被执行的`tolerances.json`漂移出会失败了.

## 统一的EOP接针机制

Astropy的下线IERS默认在主要版本之间发生了变化(Astropy 6 flies IERS-B下线;Astropy 8更喜欢下载时的IERS-A),而光是将框架桥移动了多米. 因此,任何引用回归都不得依赖安装的天体发生时默认发生的情况. B口和E2-04通过`orbitopt.reference_eop`(`pin_no_download`和`freeze_reference`)来冻结地取向,根据引用记录方式选择了两种模式:

- **`pinned-bundled`** (B组,`tests/data/flightlab/reference/`):
  轨道在*默认录音堆栈的离线表*上飞行
  (Astropy 6.1.7 + `astropy-iers-data 0.2026.8.31.0.57.9`,一作IERS-B.
  table). The snapshot records the recording-stack version, the active
  table, the effective UT1-UTC/polar motion at the epoch and the exact
  括号行; 验证 重划出安装的全部
  如果有什么不同的话,捆绑的桌子拒绝(`ToolchainMismatch`).
  从未出现下载(`IERS_AUTO_DOWNLOAD = False`).
- **`override`** (E2-04, `tests/data/mission/reference/e2-04-frozen-mission/`):
  参考信息是针对特定的IERS-A行飞行的 所以快照
  四行 *变成* 在回归时,在任意堆放。

E5-05目前使用`scripts/e505_reference.py`中的范围快照上下文:它自己的收录-包IERS-A行会覆盖主机表. 这不是B口门捆绑政策,储存的快照并不意味着每一行都是最后的衡量标准。

`scripts/fl601_reference.py update` re-flies the Gate B reference and
records fresh digests. For a comparison-policy-only change, use
`update --tolerances-only --reason "..."`: it preserves flight output,
requires the reason, and appends the old→new tolerance/hash audit to
`PROVENANCE.json`. `verify` checks all 13 files against the recorded digests.

## RAAN/面向地球的基准

`tests/test_e804_raan_benchmark.py` grades the frame bridge against
references independent of the recorded tracks: the analytic sidereal
rotation angle for a UT1 shift (omega_E = 360.9856235279 deg/day), the
polar-motion vector norm as the tilt the matrix must show, the
pure-z-rotation signature of UT1 (dRAAN = sidereal angle, dInclination
still), and an astropy-free IAU-76 precession + ERA pipeline whose
external RAAN must band within 0.60 deg of the recorded track (the band
absorbs only the IAU-76-vs-IAU-2000 CIP/CIO model gap; structural frame
errors move RAAN by degrees). Bands were measured 2026-11-15 on the
recording stack with >100x margin against the analytic values.

## 跨平台一致性

`tests/test_e804_cross_platform.py` re-derives the committed GCRS tracks
from the raw recorded OpenTsiolkovsky outputs on the running platform and
requires the difference inside `cross_platform` below. CI runs this on the
identical locked stack on linux-x86_64 (`test` job), macOS ARM
(`test-macos`, osx-arm64) and macOS Intel (`test-macos`, osx-64);
observations per platform are ledgered in
`tests/data/e804/cross-platform.json` (`cross-platform-record` prints the
line for a platform). The committed ledger currently contains a Linux
observation; both macOS entries are `null` (not recorded). A configured CI
matrix is not a stored cross-platform result.

## 历史

| 日期 | 变动 | 原因 |
|---|---|---|
| 2026-10-28 `286ebe2` | B口位置/海平面/下行距 1e-6 - > 1e-4米,速度 1e-8 - > 1e-6米/秒 | 跨机层: 参考 OT 二进制本身在建置主机的这个级别上不同; 乐队只需要证明在录制平台本身的可复制性之外没有回归性 |
| 2026-10-28 `e97e147` | Gate B `t_s_abs` 1e-9 -> 1e-6 s | 与记录的时间栏相同的跨机层 |
| 2026-11-15 `3051848` | E2-04 add `ascent_build_{position,velocity}_m_abs` 1e-6 and `landing_plan_diagnostic_abs` {fuel_planned_kg 1e-3, tof_flying_s 1e-2} | 跨平台保存的物理判断;每个运行时重建的诊断需要自己的波段 |
| 2026-11-15 (this task) | Gate B add `cross_platform` {position_m_abs 1e-4, velocity_m_s_abs 1e-6} | E8-04跨平面再演练与飞行波段相同的被钉框桥,因此波段等于;`PROVENANCE.json`完全审计条目. |
| 2026-11-17 (this task) | E8-01 全链带相加 (`FULL_CHAIN_TOLERANCES`,下表). | E8-01分数 所记录的E5-05链与生OpenTsiolkovsky分数记录和闭式力学;波段取自记录器网格,元素-节能和环境-模型预算,不是后相调. |

## 当前强制容忍

下方每个块必须等同被引用的`tolerances.json`字节以解析的形式(由`tests/test_e804_reference_data.py`所强制).

```json
<!-- tolerances: gateb-leo-two-stage (tests/data/flightlab/reference/tolerances.json) -->
{
  "t_s_abs": 1e-06,
  "mass_kg_abs": 1e-06,
  "position_m_abs": 0.0001,
  "velocity_m_s_abs": 1e-06,
  "extra_abs": {
    "altitude_m": 0.0001,
    "latitude_deg": 1e-09,
    "longitude_deg": 1e-09,
    "downrange_m": 0.0001,
    "dynamic_pressure_pa": 0.01,
    "mach": 1e-07
  },
  "extra_abs_default": 1e-06,
  "check_value_abs": 1e-09,
  "check_value_rel": 1e-09,
  "event_data_abs": 1e-09,
  "event_data_rel": 1e-09,
  "cross_platform": {
    "position_m_abs": 0.0001,
    "velocity_m_s_abs": 1e-06
  }
}
```

```json
<!-- tolerances: e2-04-frozen-mission (tests/data/mission/reference/e2-04-frozen-mission/tolerances.json) -->
{
  "ascent_build_position_m_abs": 1e-06,
  "ascent_build_velocity_m_s_abs": 1e-06,
  "t_s_abs": 1e-06,
  "mass_kg_abs": 1e-06,
  "position_m_abs": 0.01,
  "velocity_m_s_abs": 0.0001,
  "extra_abs": {
    "altitude_m": 0.01,
    "latitude_deg": 1e-08,
    "longitude_deg": 1e-08,
    "downrange_m": 0.01,
    "dynamic_pressure_pa": 0.1,
    "mach": 1e-06,
    "accel_g": 1e-06,
    "q_bar_pa": 0.1,
    "density_kg_m3": 1e-09
  },
  "extra_abs_default": 0.001,
  "check_value_abs": 0.0001,
  "check_value_rel": 1e-09,
  "event_data_abs": 1e-06,
  "event_data_rel": 1e-09,
  "landing_plan_diagnostic_abs": {
    "fuel_planned_kg": 0.001,
    "tof_flying_s": 0.01
  },
  "report_value_abs": 0.0001,
  "report_value_rel": 1e-09
}
```

## Full-chain reference bands (E8-01, task #281)

`src/orbitopt/verify/full_chain.py`分级 所记录的E5-05链与承诺的参考;下面的波段是真理的单一来源(`FULL_CHAIN_TOLERANCES`,嵌入于每份报告中),是`tolerances.json`文件中的NOT——它们被分级于承诺的文件,而不是重放,所以E8-04的再玩容忍机制不适用. 在看到剩余部分后,没有哪个波段被调音;每个波段都来自录音机自己的磁盘化、模型-类差异预算,或比较的物理,记录时观察到的数值被列出。

| 检查 | 单位 | 带 | 观察 | 依据(摘要) |
|---|---|---|---|---|
| `ascent.meco.state_position` | m | 400 | 233 | MECO的双胞胎对原始状态历史; 引擎 - Isp 线解释它的216 m |
| `ascent.meco.state_velocity` | 小时/秒 | 25 | 18.9 | 相同的历元; Isp-线为主,剩余门单独隔下. |
| `ascent.meco.mass` | 千克 | 20000 | −14514 | 页面存档备份,存于互联网档案馆 Isp 329.26 s (已录制) vs 327 s (已录制): 0.68% of a 2.35 -1被烧了 |
| `ascent.meco.residual_position` | m | 250 | −5.5 | 预算剩余(计量引擎+aero+数字行;框架/控制器宣布为零) |
| `ascent.meco.residual_velocity` | 小时/秒 | 18 | 13.2 | 未建模的引擎-形状差异(环境推力校正,质流剖面)通过重力-转弯路径 |
| `ascent.separation.state_position` / `.state_velocity` | m/ m/s 时间 | 600 / 15 | 251 / 5.5 | MECO offset coasted 3 s |
| `ascent.separation.debris_mass` | 千克 | 12000 | −6443 | 分离质量减 1.3 Mt 飞船对已记录的载体质量; 相同的 Isp 线 |
| `ascent.separation.residual_position` | m | 350 | −10.7 | 离职后剩余预算 |
| `ascent.seco.state_position` | m | 5000 | 2463 | 378 s of stage-2 burn; engine line explains 2402 m |
| `ascent.seco.state_velocity` | 小时/秒 | 20 | 6.5 | -2级 由记录的真空值产生的 Isp: 小行,小残值 |
| `ascent.seco.mass` | 千克 | 2000 | −49 | 仅限 -2 质流路径名词 |
| `ascent.seco.residual_position` | m | 2500 | −140 | 预算余额,SECO |
| `ascent.seco.orbit_semi_major_axis` | m | 15000 | 8538 | da~2~a~dv/v~1.75~. 每米/秒公里:通过紫外线看到的速度带 |
| `ascent.seco.orbit_eccentricity` / `.orbit_inclination` | − /德克语 | 3e-3 / 0.05 | <1e-4 / 0.0 | 具有相同封闭形式的两个州的元素 |
| `ascent.maxq.value` / `.time` | 父亲/ s | 1200 / 2.0 | −27 / −0.89 | 共享 CA极地:振幅同意 0.07%,相继推力-起行 |
| `ascent.debris_impact.time` | 编号 | 8.0 | 2.0 | 偶联:分离状态抵消 + 动力关闭 CA表(车辆文件:说明极地) |
| `ascent.debris_impact.position` | 公里 | 12 | 3.4 | 撞击地点之间的大圆相距 |
| `ascent.debris_impact.speed` | % | 12 | +8.5 | 地球相接撞击速度与记录的事件 |
| `landing.cutoff_position` / `.cutoff_velocity` | m/ m/s 时间 | 15 / 2.5 | 6.3 / 0.29 | 两次复飞在指挥的断路口上 意见不一 |
| `landing.touchdown_position` | m | 10 | 0.33 | 两次飞行都汇合在飞地上 |
| `landing.touchdown_vertical_speed` | 小时/秒 | 15 | 9.0 | 被定时截取弹道放大 |
| `landing.touchdown_lateral_speed` | 小时/秒 | 3 | 0.11 | 截线频道几乎不相同 |
| `landing.propellant` | 千克 | 750 | 6.2 | 相同的 Isp 定律, 不同的回放/ 整合: 微小的燃烧- 偏差 |
| `landing.fl301_gates` | − | 1.0 | 0.74 | 共享再飞行的设计分级(设计_输入证据) |
| `ascent.event.meco` / `.fairing_jettison` | 编号 | 2.0 | 0.0 / 0.0 | 输出-网格间距为 OpenTsiolkovsky; 事件从原始 推力/质量列重取 |
| `ascent.event.separation` / `.seco` | 编号 | 2.0 | 1.0 / 1.83 | 相同; SECO 坐在附加的事件样本上, 因此最近的网格样本离它只有一步远 |
| `ascent.separation_window_position` | m | 5000 | 4.7 | gfold vs 生- OT 在共享无动力窗口上的碎片:环境- 模型预算 |
| `ascent.separation_window_velocity` | 小时/秒 | 5.0 | 0.002 | 相同的窗口, 速度 |
| `insertion.semi_major_axis` | m | 250 | −67 | 300 km /~ 12 min 的相位(外部)对 J2- 表示(链)元素 |
| `insertion.eccentricity` | − | 5e-6 | 1.2e-6 | 同一元素-公约差异 |
| `insertion.inclination` / `.raan` | 标准 | 0.05 / 0.05 | −0.0002 / −7.7e-5 | 平均浮动津贴, ~ 100 ×比值 |
| `ascent.seco_state_position` / `_velocity` | m/ m/s 时间 | 1 / 0.01 | 5.8e-11 / 9.4e-13 | 被封装的录音穿行于被封装的框架桥; 浮动 64文本序列化 |
| `analytic.seco_orbit_energy` (Δa) | m | 1.0 | 0.005 | 单态相对活性特性;双圆相位 |
| `analytic.seco_orbit_eccentricity` | − | 1e-8 | −6.6e-10 | 不变 |
| `analytic.seco_orbit_period` | 编号 | 0.5 | 8e-6 | 不变 |
| `analytic.seco_orbit_inclination` | 标准 | 0.05 | 0.018 | 覆盖在录音时看到的外部元素常规传播 |
| `ascent.stage2_dv_ledger` | − | 0.15 | 0.122 | Tsiolkovsky ideal-Δv bound; gravity+drag loss budget for a lofted vacuum ascent |
| `recovery.coast_arc_position` | m | 1000 | 575 | 精确的双体对J2 +重力梯度轨道传播 在~207海岸上空 |
| `recovery.coast_arc_velocity` | 小时/秒 | 10.0 | 3.77 | 相同的弧,速度 |
| `recovery.event.landing_burn_ignition` | 编号 | 2.0 | 0.5 | 记录器网格:事发后首次给助推器样本供电 |
| `recovery.event.touchdown` | 编号 | 1.0 | 0.0 | 密封记录必须准确商定; 1 s 浮起回程前厅 |
| `recovery.touchdown_gates` | − | 1.0 | 0.70 | design-input gates (target.yaml limits), composite utilisation ≤ 1 |

## Independent dynamics bands (E8-05, task #294)

`src/orbitopt/verify/independent_dynamics.py` recomputes the E5-07 ascent
and the declared landing corridor with models independent of
OpenTsiolkovsky. Ascents between models of the same class (both point-mass)
leave class-internal differences, so every band below was *measured on the
sealed reference first* and margined, and each event discrepancy is split
into the E8-02-style budget lines recorded in the report's
`inputs.error_budget` (engine Isp law, atmosphere band, integrator step --
all measured by probe re-runs -- the declared-zero frame/time and controller
lines, and the gated residual). "observed" is the nominal (unprobed) value
at gate time.

| 检查 | 单位 | 带 | 观察 | 依据(摘要) |
|---|---|---|---|---|
| `ascent.meco.state_position` | m | 400 | 233 | MECO的双胞胎对原始状态历史; 引擎 - Isp 线解释它的216 m |
| `ascent.meco.state_velocity` | 小时/秒 | 25 | 18.9 | 相同的历元; Isp-线为主,剩余门单独隔下. |
| `ascent.meco.mass` | 千克 | 20000 | −14514 | 页面存档备份,存于互联网档案馆 Isp 329.26 s (已录制) vs 327 s (已录制): 0.68% of a 2.35 -1被烧了 |
| `ascent.meco.residual_position` | m | 250 | −5.5 | 预算剩余(计量引擎+aero+数字行;框架/控制器宣布为零) |
| `ascent.meco.residual_velocity` | 小时/秒 | 18 | 13.2 | 未建模的引擎-形状差异(环境推力校正,质流剖面)通过重力-转弯路径 |
| `ascent.separation.state_position` / `.state_velocity` | m/ m/s 时间 | 600 / 15 | 251 / 5.5 | MECO offset coasted 3 s |
| `ascent.separation.debris_mass` | 千克 | 12000 | −6443 | 分离质量减 1.3 Mt 飞船对已记录的载体质量; 相同的 Isp 线 |
| `ascent.separation.residual_position` | m | 350 | −10.7 | 离职后剩余预算 |
| `ascent.seco.state_position` | m | 5000 | 2463 | 378 s of stage-2 burn; engine line explains 2402 m |
| `ascent.seco.state_velocity` | 小时/秒 | 20 | 6.5 | -2级 由记录的真空值产生的 Isp: 小行,小残值 |
| `ascent.seco.mass` | 千克 | 2000 | −49 | 仅限 -2 质流路径名词 |
| `ascent.seco.residual_position` | m | 2500 | −140 | 预算余额,SECO |
| `ascent.seco.orbit_semi_major_axis` | m | 15000 | 8538 | da~2~a~dv/v~1.75~. 每米/秒公里:通过紫外线看到的速度带 |
| `ascent.seco.orbit_eccentricity` / `.orbit_inclination` | − /德克语 | 3e-3 / 0.05 | <1e-4 / 0.0 | 具有相同封闭形式的两个州的元素 |
| `ascent.maxq.value` / `.time` | 父亲/ s | 1200 / 2.0 | −27 / −0.89 | 共享 CA极地:振幅同意 0.07%,相继推力-起行 |
| `ascent.debris_impact.time` | 编号 | 8.0 | 2.0 | 偶联:分离状态抵消 + 动力关闭 CA表(车辆文件:说明极地) |
| `ascent.debris_impact.position` | 公里 | 12 | 3.4 | 撞击地点之间的大圆相距 |
| `ascent.debris_impact.speed` | % | 12 | +8.5 | 地球相接撞击速度与记录的事件 |
| `landing.cutoff_position` / `.cutoff_velocity` | m/ m/s 时间 | 15 / 2.5 | 6.3 / 0.29 | 两次复飞在指挥的断路口上 意见不一 |
| `landing.touchdown_position` | m | 10 | 0.33 | 两次飞行都汇合在飞地上 |
| `landing.touchdown_vertical_speed` | 小时/秒 | 15 | 9.0 | 被定时截取弹道放大 |
| `landing.touchdown_lateral_speed` | 小时/秒 | 3 | 0.11 | 截线频道几乎不相同 |
| `landing.propellant` | 千克 | 750 | 6.2 | 相同的 Isp 定律, 不同的回放/ 整合: 微小的燃烧- 偏差 |
| `landing.fl301_gates` | − | 1.0 | 0.74 | 共享再飞行的设计分级(设计_输入证据) |
