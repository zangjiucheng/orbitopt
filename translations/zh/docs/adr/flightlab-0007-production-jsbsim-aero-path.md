# ADR飞行实验室-0007:生产JSBSim忠心(含空气的上升段路径).

- **Status:** Accepted
- **Date:** 2026-11-14
- **Deciders:** E1 6-DOF Fidelity Integration (Epic #246), E1-04 (#253)
- **Code:** `src/orbitopt/flightlab/sixdof/jsbsim_aero.py`
  (生成者:`aerodynamics_block`;`_cg_cancel`;`promotion_fidelity`;
  `regenerate`, `aircraft_aero_note`),
  `src/orbitopt/data/flightlab/jsbsim/aircraft/spike_stage_aero/`
  (生成的动脉),
  `src/orbitopt/data/flightlab/aero/spike_stage.yaml` (真相来源),
  `src/orbitopt/flightlab/sixdof/production_compare.py`
  (`compare_production_paths`),
  `src/orbitopt/data/flightlab/sixdof/e104_aero_ascent.yaml`
- **Evidence:** `tests/test_flightlab_sixdof_jsbsim_aero.py`,
  `tests/test_flightlab_backend_identity_parity.py` (生产检查)

## A. 背景和问题

Since ADR flightlab-0001 the JSBSim backend is the only Flight Lab engine
with gimballed TVC actuators and propellant-driven mass/CG/inertia -- but
E1-01 deliberately left it flying **zero aero** (ADR 0001's disclosed
boundary): the packaged `spike_stage` aircraft carries an all-zero
`<aerodynamics>` section, so no JSBSim scenario could ever exercise an
aero-bearing ascent, and the aero-fidelity studies could only be done on the
native rigid-body plant with its illustrative coefficient file.

E1-04 要求生产 JSBSim 路径,使原生植物飞出*不变* 空气 -- -- 包装的Aero文件`data/flightlab/aero/spike_stage.yaml`(对称:`ca` / `cn` / `cy`表;5%静差 在`cm` / `cn_yaw`,腐烂地) -- -- 并要求对原生植物硬体的差别进行量化和解释,或一条路径宣布生产原因。

## 决定

**The production JSBSim path is the generated aircraft `spike_stage_aero`,
and it is the production path for aero-bearing 6-DOF ascent.** The aero
document stays the source of truth; the aircraft is compiled from it and
regenerated, never hand-edited (`regenerate(check=True)` in the test suite).

土生硬体植物仍然是土生土长研究的参考植物(F-02 /F-04 /F-06 /F-07)并保持其发动机-真能优点(环境校正的推力和质流); JSBSim生产路径带来空气动力学,活体记账和TVC起动器模型,这是原生植物没有的. 它们之间的量化三角洲为下表,不是手电波.

### 文档的编译方式

- `ca` / `cn`被旋转为文档上的稳定轴.
  `(alpha, Mach)`网格并被写作JSBSim 2-D表
  (`CD0`;`CL0`;`cy`变为`CYbeta`;静-边表变为.
  `CMa` / `CNb`,腐烂的活字变为`CMq` / `CNr`,和β-活字.
  递增值变为`CDbeta`(与文档本身的`cn`相接;
  从未装配).
- 参考几何来自文档:`Sw = area_m2`,
  `bw = span_m`, `cbarw = length_m`, AERORP at the *dry* CG.
- `_check_expressible`拒绝其表格沿轴变化的文档
  生成的术语无法表达,而不是默默地降低一个系数。
- **CG-coupling cancellation (`_cg_cancel`).** The document applies its
  forces at the *live* CG and folds the static margin into the couple terms;
  JSBSim在一个固定点上运用了自己的力量. 未经改正,
  使用正常/副力的`arm x force`夫妇
  取决于推进剂载荷 -- -- 测量:天真的汇编
  生产机身的恢复硬度 不同于原产模型'
  (a) 在满载坦克上最多为~200×(α 2.9 deg与0.000 deg通过最大-Q).
  因此,生成的表格正好减去这对夫妇,
  `(cg - aerorp) / cbar`是它所属力量表的倍数
  function of `inertia/cg-x-in`. The net moment is the document's own
  CG- 在每个推进剂装载时参考对等;取消后
  `cm`/`cn_yaw`的剩余晋级出错为机精.
  (`promotion_fidelity.cm < 1e-9`).
- *部队*的推广错误是诚实的内插残留:
  worst 0.0035 absolute, at the 15 deg grid edge the E1-04 ascent never
  到达(测试波段为0.005).
- 平面门: `check_parity` 现在读出 `jsbsim.production_aircraft`
  平价来源,并声称生产飞机继承相同的
  质量/推进剂/内燃机/起重机/Isp,*声明*空气动力学,并宣布
  文档的参考几何(`parity-jsbsim-production-*`.

## 量子:相同的上升段,两种植物

`production_compare.compare_production_paths()` flies the packaged E1-04
ascent (sea-level pad, held-vertical hold, full throttle to burnout,
`dt = 0.02 s`) on both plants from the same initial state and publishes
`Check` verdicts. The native side runs `j2=False` so the comparison isolates
thrust and aero from gravity models (JSBSim carries central gravity).
Numbers below are the measured run of 2026-11-14 (Python 3.13,
jsbsim 1.3.3) -- the table stands as published, i.e. **before** the E6-01
engine alignment; ADR flightlab-0009 carries the same table after it
(pad thrust 0.999995, Max-Q 0.14 %).

| 终止原因 | 原生刚体 | JSBSim生产 | rel. diff | 带 | 解释 |
|---|---|---|---|---|---|
| 推力 在垫上 | 1.677 MN (在2 m^ 2出道后按环境借出) | 1.883 MN (token `0.001 ft^2`出站,真空等同) | 1.08%与预测的`Isp_vac/I_sl`比为1.135. | 2 % | 螺旋发动机XML保持了E4符号喷嘴;本土借出后压. 正是被披露的引擎——模型相差,在预测的比例上得到证实. |
| 马克斯-Q | 71.5 kPa | 76.1 kPa | 6.1 % | 20 % | 12%平地-推力借方差额:JSBSim通过更稠密的空气爬得更快. |
| 燃烧(t=104 s)高度 | 150.4公里 | 165.4公里 | 10.0 % | 15 % | 同:真空相近的推力飞行更高. |
| 燃烧速度 | 4493分/秒 | 4878分/秒 | 7.8 % | 10 % | 同样的。 |
| 推进记账 | 由环境校正的 推力 / Isp 生成 mdot | fixed `propflowmax` 600 kg/s | 164克最大,0.27负载% | 0.6 % | 原生`T(p)/Isp(p)`运行0 – 1 在低海平面更热. 结束干质量相同。 |
| 弹出率, 最大 abs diff | — | — | 0.0189 弧度/秒 | 0.02 | 启用TVC vs 土生土长:同名受命简介. |
| 60 s (航空授权) | - 2.9 deg | - 0.000 deg | 2.76 deg | 3.0 deg | 原生阿尔法是自有发动机/重力模型下被控制体轴上不受控制的原生轨迹 sags; JSBSim的气能控制着速度 不是空值差:CG-校正工厂共享文件的还原斜率(`cm`精确). |
| 阿尔法在MECO | - 27 deg | - 0.0 deg | 27 deg | **not checked** | 过去MECO是一个无导弹道体:用0,恢复的瞬间消失在两所工厂上,两个相框/重力的结合不相上下。 被披露为`alpha_coast_deg`,没有检查带. |
| JSBSim Alpha,全程飞行 | — | ≤ 0.0 deg | — | 1.0 deg | The production airframe flies the commanded ascent on its own aerodynamics. |

所有检查证(`e104-*` in `production_compare.py`;波段活在该模块中由`tests/test_flightlab_sixdof_jsbsim_aero.py::test_backend_comparison_stays_inside_its_disclosed_bands`所断言).

## 后果

- `jsbsim` backend: packaged *base* aircraft stay zero-aero (they remain the
  TVC/质量纸试验E4/FL-401;出产道飞出所编.
  图表。 `docs/flightlab.md`的忠诚表和后端的音符
  `backends.py`说.
- New scenario `e104_aero_ascent` is the reference aero-bearing 6-DOF ascent;
  F-03质量 - 模型检查通过正版适配器运行.
  (`backend_self_check`,所有质量/CG/不ERTIA出牌;`physics_verified`为.
  ADR飞行实验室-0004.
- 重新生成是决定性的:人工活性、其ADR和等同源
  一起移动或测试门失败( `stale artefact` 和 三)
  生产均等检查)。
- 未在此解开, 与 E1-01 相同 : 引擎 XML 的活字喷嘴
  出口区域(JSBSim 推力在任何高度都类似真空)和固定
  `propflowmax`. 两者都可见为平地-推力/被烧出状态三角洲.
  ; 关闭它们将改变 FL-401 / FL-403 的结果,并且是
  无法执行航空任务
  *Closed by ADR flightlab-0009 (E6-01, #273)*,它重新打下FL-401的底线.
  /FL-403结果和上表:平板-推力行现为0.999995和.
  最大-Q行 0.14%, 在燃烧状态三角洲生存下来的是
  轨迹/配制残基,已不再为引擎缺口.
- 27去克相相相α相差表示生产路径为*没有*.
  a guidance-validation plant for the post-MECO coast of an *unguided*
  级; F-04- 风格跟踪器关闭了循环( E2 ) 后正中
  其命令和相差是一个控制器问题,而不是空气问题。

## 所审议的替代品

- *手写 `spike_stage_aero.xml`*:被否决了,
  两个引擎读取了同一文档; 手写文件已腐烂。
- *AERORP 在固定的妥协站 而不是干CG*:被否决-
  仅将一个推进剂负载依赖错误换成另一个;
  `_cg_cancel`的校正使净对子在每次负载时都精确.
- *调整 JSBSim 引擎以匹配本地燃烧状态* (双管喷嘴)
   `thrustsl`)退出区域:因此任务被否决——它打破了E1-01.
   平等门的推力(`isp·g0·ṁ`)和FL-401/403的结果
   三角洲被揭开
   *Superseded by ADR flightlab-0009*,它关闭了间隙而不用调音
   knob: 物理 2 m^ 2出道后加上被窒息的 `propflowmax`出道.
   `T_vac/(Isp_vac*g0)` 离开 `isp·g0·ṁ` 的衍生精确度(与
   `isp_sea_level_s` 衍生出而非假设出)和 FL-401 / 403 基线
   重新录制。
- *原生硬体作为""生产路径*:被拒绝了——它没有生命力.
  推进剂簿记,无TVC起动器和说明系数;
  任务涉及JSBSim路径的忠诚度,上表是
  选择它的价格清单。
