# ADR飞行板 -0009:发动机与质量流量等同(一出推进法,两出厂)

- **Status:** Accepted — supersedes the "not solved here" engine bullet of
  ADR 飞行板 -0007
- **Date:** 2026-11-15
- **Numbering note:** 0008 is taken by E6-04 (#276)'s sampled-data control
  记录;这是下一个免费号码。
- **Deciders:** E6 6-DOF Production Maturity (Epic #265), E6-01 (#273)
- **Code:** `src/orbitopt/data/flightlab/jsbsim/engine/spike_engine.xml`,
  `spike_nozzle.xml`, `src/orbitopt/data/flightlab/parity/spike_stage_parity.yaml`,
  `src/orbitopt/flightlab/parity.py` (`_check_nozzle_area`, `_check_pad_thrust`),
  `src/orbitopt/flightlab/sixdof/production_compare.py`,
  `src/orbitopt/verify/cross_model.py`,
  `src/orbitopt/flightlab/sixdof/tracking.py` (`run_tracking_spike(..., cutoff_t_s=)`)
- **Evidence:** `tests/test_flightlab_backend_identity_parity.py`,
  `tests/test_flightlab_sixdof_jsbsim_aero.py`,
  `tests/test_flightlab_sixdof_tracking_jsbsim.py`,
  `tests/test_verify_cross_model.py`,
  `tests/fixtures/flightlab/opentsiolkovsky/fl403_spike/` (再录)

## A. 背景和问题

ADR flightlab-0007 flew the same E1-04 ascent on both plants and published the
engine-model gap it had to leave open:

- JSBSim read **1.883 MN** on the pad where the native plant read **1.677 MN**.
  XML搭载E4令牌`0.001 ft^2`出道,于是`FNozzle`出道.
  借出基本上没有后压,推力是真空式的,在每一个
  高度; 原生植物借记`A_exit * p_ambient` 在2 m^ 2出道时
  其对等源声明。
- JSBSim burns a rounded, fixed `propflowmax` of 600 kg/s, while native derives
  从`T(p)/Isp(p)`.

ADR-0007拒绝关闭:*"它打破了E1-01平等门的推力衍生(`isp·g0·ṁ`)和FL-401/403基于它的结果".*. E6-01就是关闭. 接受目标不是"通过调子使数字相等"——这是两所工厂都执行**一个**推进定律,因此比较中留下的任何剩余都是对*植物制剂*的主张,而不是对一个取子.

## 决定

一种推进法,写出三种方法(平准YAML,JSBSim XML,原生植物):

| 终止原因 | 数值 | 何处 |
|---|---|---|
| 真空 推力 `T_vac` | 1.8800 MN (unchanged) | `spike_engine.xml`, 原生阶段 |
| 真空 Isp | 320 s (不变) | 不变 |
| 质量流动(选择) | `T_vac/(Isp_vac*g0)` = **599.083275克/秒** = 1320.7525 lb/s | `propflowmax` |
| 喷嘴出口区 | **2.0 m^2** = 21.527821 ft^2 | `spike_nozzle.xml`,正数Doc |
| 海平面上升 | **285.506383 s** = `T_pad/(mdot*g0)` | 等值文件c |
| Pad thrust | `T_vac - A*p_sl` = **1.67735 MN** | 来源, 检查两侧 |

三个后果值得明确指出:

1. **The E1-01 derivation survives.** The parity gate's thrust is still
   `isp * g0 * mdot`; 流量停止为四舍五入的600克/秒并成为了
   `isp_sea_level_s`不再是假设而是值
   它使两分原生的 Isp 法复制 窒息流在
   选项。 因为原生定律是线性 降压和衍生
   `T_sl/Isp_sl`等于`T_vac/Isp_vac`,本地`T(p)/Isp(p)`为*同样的*.
   599.083275 公斤/秒,每高一等-两个mdot历史相同.
   函数,而不是两个相近的函数。
2. **A physical exit area replaces a numerical token.** `0.001 ft^2` was never
   喷嘴是写"不借记"的方法 现在这个区域是真实的
   2 m^ 2,这是平等文件一直声称的和本地人所说的.
   总是使用借项。
3. **MECO成为了指挥,而不是坦克能力事故.** 有599.083公斤/秒
   the 60 t load lasts 100.153 s, so the old coincidence "`burn_end_s: 100` ==
   油箱干燥"不见了。 `run_tracking_spike`得到`cutoff_t_s`,V-02
   6-DOF适配器现在将情景的`burn_end_s`传递到:每个后端
   shuts down on the *same commanded cutoff*, and a 60 t tank capacity is a
   又是一个时间参数。

## 量子:同为E1-04 上升段,均为植物.

`compare_production_paths()`, measured 2026-11-15 (Python 3.13, jsbsim 1.3.3,
OT CLI 1.0.0). "Before" is the ADR-0007 table; "after" is this change.

| 终止原因 | 在此之前 | 之后 |
|---|---|---|
| 推力 在垫上 | 1.677与1.883 MN (12.6%相隔,已披露) | 1.6774对1.6774 MN,比例为**0.999995**. |
| 马克斯-Q | 71.5 vs 76.1 kPa, 6.1% | 71.230对71.329 kPa,**0.14 %**. |
| 端点 (T +103.6 s) 高度 | 150.4 vs 165.4 km, 10.0 % | 149.7 vs 157.4 km, **5.9 %** |
| 结束点速度 | 4493对4878 m/s,7.8% | 4501对4786 m/s,**5.9 %** |
| 推进记账 | 164千克,负载的0.27% | **12.0 kg**, 0.02 % |
| 弹出率, 最大 abs diff | 0.0189 弧度/秒 | 0.01885 弧度/秒 |
| Alpha, pad..60 s | 2.76 deg | 2.739 deg |
| 阿尔法位于MECO(已录入,没有入门) | 27 deg | 26.8 deg |

`production_compare.py`:平地-推力比`0.02 -> 0.005`;最大-`0.20 -> 0.05`;推进剂`0.006 -> 0.002`. 端点高度/速度波段停留于0.15/0.10,原因如下. 全部八张`e104-*`支票

### 剩余寿命

- **Closed (implementation, was the engine law).** Pad thrust, Max-Q and the
  推进剂书. 4.7e-6平地-推力为JSBSim的lb/ft^2圆形.
  加上大气层对`pressure_pa(0)`的海平面压力;12.0公斤
  JSBSim的油箱排出量(F-03)的一至二帧后退
  假设允许 2帧 *599.083克/秒* 0.02 s = 24 kg),不是一流
  差别。
- **开放(执行,轨迹配方,已存在).** 5.9%
  三角洲的终点是*没有* 推力:`thrust_n`同意3e-5通过.
  燃烧和质量书到12公斤, 但沿途的差别去
  -0.9 m/s at T+10 s, -2.7 m/s at T+60 s, +27.0 m/s at T+80 s, +285 m/s at
  烧出. 它生长在α-窗口行所居住的地方(原生体)
  sags ~ 2.7 调出自己的速度向量,而激活了 TVC 并编译
  Aero将JSBSim的鼻子抱在alpha~0)上,一个近垂直的海岸放大.
  ~ 2.5/s 燃烧出速度入高程公里. 这是
  原生植物vs - FEM 差异ADR-0007 与气道并购,现在可见.
  上面没有引擎缺口——这就是终点波段的原因
  *没有*被收紧。
- **开放(如前所披露的公式)。**后-MECOα 26.8 德克:过去.
  燃烧的舞台是无导弹体 有q - > 0,所以恢复
  瞬间在两种植物上消失了 记录为`alpha_coast_deg`,从未入门.
- **New and expected.** FL-403's dt-halving spread grew from 30 m to 58 m.
  推力为11%比旧真空相仿的JSBSim图低,故TVC.
  权限(`thrust * arm`)为11%更低,环线运行更接近其.
  起动器滞后(峰值偏移为0.42 - > 0.47 deg). MECO高度偏差
  是-110 / -52 / -22 在dt = 0.02 / 0.01 / 0.005 s, a Richardson.
  推算出 **+8 m**: FL-403偏差为步码限制回路后差,
  整个号码是~10× 在它的500米线下

## 重定基准的工艺品(审计记录)

- **FL-403 3-DOF reference** `tests/fixtures/.../fl403_spike/` re-recorded with
  OT CLI 1.0.0 from the aligned vehicle file (1.8800 MN, choked flow noted,
  `nozzle_exit_area_m2: 2.0`,指挥`burn_end_s: 100`. 记录 MECO
  (T+100 s): 73.94 km, 5233.9 m/s Earth-relative, Mach 18.00, max-Q 95760 Pa;
  干重:MECO 10091.7克(91.7克受命-MECO残留物).
- **FL-403 GO bounds are unchanged** (2 deg / 500 m / 20 m/s). 现在测量:
  0.51 deg whole-burn, 0.052 deg settled, -52 m MECO altitude, -2.03 m/s,
  +0.015 deg FPA, 0.47 deg peak gimbal, 0.0 % saturation. `acceptance_matrix.yaml`
  `control.measured.meco_position_m`将51->52与本注一起移动;结果.
  医生负责扫地
- **V-02 cross-model** (`verify.cross_model`): the 3-DOF ascent RHS now debits
  `A_exit * p_ambient`通过`atmosphere.pressure_pa`,`CrossModelScenario`.
  从对齐的引擎中生成默认值, 并命令 6- DOF 侧
  to cut at `burn_end_s`. The 3-DOF-vs-OT MECO pair tightened from ~1.3 km to
  半主轴的**410 m** (0.009%),地相速度的0.7;以及
  同样的干重,所以`test_default_pair_passes_and_matches_the_fl403_reference`
  重置为:=4367061;e=0.544891;v=_;e=5219;m/s.
- **ADR flightlab-0001 keeps its numbers.** That ADR records the E4 spike
  以便他们用喷头喷出,而用喷头喷出。
  这张ADR是更改记录。

## 后果

- The JSBSim spike stage, its aero-bearing production airframe, the booster and
  上面的舞台都继承了被窒息的流出,2 m^2退出了两个.
  共享引擎 XMLs——一变四消费者. 生成的机体是
  由 `python -m orbitopt.flightlab.sixdof.jsbsim_aero` 和
  `--check`出道门同前.
- 平等门增加了两个检查(`nozzle exit area`,`pad thrust`)
  因此,法律不能悄悄地再次漂移:区域、流动、
  衍生出海平面 Isp和地垫 推力现在必须一起移动或
  `tests/test_flightlab_backend_identity_parity.py`失败.
- `run_tracking_spike(..., cutoff_t_s=)`是API唯一的变化. FL-403做
  不使用它(它让工厂运行到油箱耗尽,这就是FL-401)
  V-02系绳就是如此。
- 回收和任务侧引擎模型没有受到影响:它们携带自己的发动机
  `T(p)/Isp(p)`表,不是这些XML的消费者.

## 所审议的替代品

- *离开符号 `0.001 ft^2` 退出并不断披露空隙*:被否决-
  ADR-0007结束,12%平地-推力三角洲被迫进入
  表格是 E6-01 要删除的。
- *`thrustsl` / a JSBSim 推力 比例因子相匹配本土*:被否决-a
  自由把手,只复制一个高度的协议。 实际退出
  区域从一个数字得到每个高度的协议。
- *给原生植物一个压力巨大的质量流动*:被否决-没有必要.
  用衍生出`isp_sea_level_s`的二分线原生法
  相同的常流,所以使`mdot(p)`压力依赖
  *添加*是区别而不是去除一个.
- *Set the OT fixture's `burn_end_s` to the 100.153 s depletion instant so the
  3-DOF参考 将负载也烧出 **:尝试并拒绝. 参考文献
  CSV被采样在一个1 s网格上,所以一个非网格截取不能被读回
  (横跨的线性插值花费了21 m/s的纯人工活性),它做了
  JSBSim、OT和V-02对 " MECO " 的含义有分歧。 一个命令
  100在每个后端的截断是说明自己的会场的版本.
