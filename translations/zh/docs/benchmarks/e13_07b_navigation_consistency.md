# E13C Q-12: navigation-consistency re-qualification, per LVLH axis (task #536)

Epic #533 (QC carry-over). The E13-07 independent GNC verification
([report](e13_07_gnc_independent_reflight.md) /
[artifact](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07_gnc_independent_reflight.json)) matched the campaign verdicts
24/24 but failed **navigation consistency 24/24**: observation NIS passed at
about 1.00/dof, while estimate NEES averaged **14.29/dof** with about 74% gate
violations. This benchmark finds the cause, fixes it in the filter, and
re-qualifies the same 24 reference samples per LVLH axis, so axes that err in
opposite directions cannot cancel.

**Verdict: PASSED.** All 17 declared gates pass. Task #617 closed the last
gate of the `1e99234` run, `ensemble.per_axis_anees`, inside the bound that
run used (central 95% chi²(N)/N band per axis, per-epoch ANEES inside on
≥ 0.70 of common epochs): cross-track **position** on the 22-run train
ensemble is inside the band on 77% of epochs (59% at `1e99234`), and its
time-averaged ANEES is 1.32 against the band [0.499, 1.672]. The holdout
passes the per-axis test on all six axes, cross-track rate inside on 92% of
epochs, up from 52% at `b795951`.

The machine reading is
[`e13_07b_navigation_consistency.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07b_navigation_consistency.json),
written whole by the bench in the task #617 run (snapshot commit
`c111ee9e…`, the synced tree on the compute host, which has no `.git` of
its own). The process-model choice was made on train draws only, in
[`e13_07b_process_model_study.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07b_process_model_study.json),
written by `benchmarks/bench_e13_07b_process_model_study.py` at `1e99234`.
To reproduce:

```console
PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 32
```

The qualification took 649 s at 32 jobs, CPU only, with Python 3.12.3,
numpy 2.5.4 and scipy 1.18.1 (`q12venv` on the compute host). It flew 66
velocity-tuning flights, 330 pooled roll-scale grid flights, 116 matrix
flights, and ran a 66-draw calibration. The artifact binds the frozen
E13-07 evidence by SHA-256 `f0081577…2c9c`, and that file is unmodified.
The bound was frozen before the run: no gate, band, or floor changed.

## 根原因: 过滤器的 LVLH 帧不滚动

The CW model in the EKF assumes `rho_dot = d(rho)/dt`.
`orbitopt.relative.frames.eci_to_lvlh` produces the `rho_dot` it is fed, but
removes only the frame rate about the orbit normal, `(r x v)/|r|^2`. Under J2
the chief accelerates out of its orbit plane, so the LVLH axes also roll about
the radial axis at `w_x = |r| (a . h_hat) / |h|`:

```
d(rho)/dt = rho_dot + w_x * (0, rho_z, -rho_y)
```

At 10 to 20 km along-track, that missing term is about 13 mm/s cross-track
(rms 12.7, max 19.5 mm/s), four times the 3 mm/s velocity sensor. When the
term is added, the finite-difference mismatch drops to 0.0004 mm/s
(`test_rolling_rate_is_the_time_derivative_of_rho_and_eci_to_lvlh_rate_is_not`).

这是一个速度级错误进入位置 。 白加速过程的噪音`Q`不能代表它,因为`Q`把`q T^3/3`放在速度每`q T`的位置上. 校正显示66列车所绘制的外形:一相间CW预测残基,位置-块第二分出其白-加速值(1为白-加速值;0.75为加速度在间隔期间的常数:

| `rho_dot`公约 | 射线 | 随行 | 交叉 |
|---|---|---|---|
| 纯正态( `eci_to_lvlh`, 过滤器使用什么) | 0.76 | 0.74 | **731** |
| 滚动(`d(rho)/dt`) | 0.76 | 0.75 | 2.86 |

The previous fix raised one scalar `q` to 1.03e-5 m²s⁻³. That was enough to
cover the cross-track position error, but it left velocity over-covered by
about 10x. The 6-dof NEES passed 24/24 only because the two errors cancelled.
The ablation arm below re-flies that fix and shows the cancellation.

## 第二个原因:J2跨道加速CW被排除在外.

With the roll carried and one constant density per axis (`b795951`), the
holdout cross-track rate ANEES ran about 2 from 800 to 1600 s and about 0.5
after 2400 s. Three questions decided the fix, all answered on train draws
before the holdout was flown again.

**Is the 0.70 epoch floor reachable?** Yes. A filter that is consistent by
construction (truth drawn from its own CW + white-acceleration model, exact
Kalman filter, this bench's cadence and sensor, 202 scored epochs) has a mean
epoch-in-band rate of 0.95 on every axis. Over 1000 simulated ensembles, all
six axes clear 0.70 together in 100% of them at N = 24 and in 99.3% at
N = 22. With a near-zero density, which makes the errors strongly
autocorrelated, the rates are still 97.2% and 96.1%. The floor is not too
strict for a consistent filter, so the shortfall is a model gap.

**What is the cross-track error?** It is the acceleration CW leaves out.
`gnc.ekf.lvlh_relative_dynamics` linearises the relative motion about the
chief on two-body + nominal J2, in the rolling LVLH frame. On the 66
calibration draws its omitted term `(A - A_CW) x` removes 99.7% of the
one-interval cross-track velocity residual (rms 0.209 mm/s, down to
0.012 mm/s), and it has the shape of the failure:

```
t from (s)               0    400   800   1200  1600  2000  2400  2800  3200  3600
CW cross-rate rms mm/s   0.17  0.32  0.37  0.33  0.21  0.09  0.02  0.01  0.03  0.08
```

**Model it, or shape the noise?** Each process model was flown through
`RelativeNavEKF` on open-loop train flights with synthetic readings, tuned
on index 0 by this bench's rule, and scored on indices 0, 3 and 1 (N = 22
each). The cross-track-rate epoch-in-band rate:

| 进程 模型 | index 0 | index 3 | index 1 | 每轴大门 |
|---|---|---|---|---|
| CW,常密度(`b795951`). | **0.64** | **0.67** | 0.75 | 失败 2 3 |
| 双人+名义J2,自己的首席 | **0.67** | **0.47** | **0.44** | 失败 3 3 |
| 双体 + 额定 J2, 真相主框 | **0.64** | **0.53** | **0.56** | 失败 3 3 |
| 双体 + 平面图真实的 J2 系数 | 1.00 | 0.81 | 1.00 | 通过 2 3 |
| CW, 跨轨密度跟随省略的名词 | 0.97 | 0.78 | 0.94 | **passes 3 of 3** |

模拟名义J2不修复. J2系数在竞选中每组的3%不同,而3%的误差与整个术语的同时形状. 在J2名词的模型化下,调取的密度会下降大约为100 x,因此3%部分会自行设定不一致. 甲骨文行确认了这一点:鉴于平分的正数系数,交叉道速率是一致的. 导航过滤器无法知道这个系数 。 省略名词之后的密度在每个得分的列车索引上都通过整扇门,因此资质使用.

## 修补

- **Shaped cross-track density.** `RelativeNavEKF(q_shape_tau_s=...)` adds
  `tau_i * a_i^2`到轴`i` 在每一个预测,`a = (A - A_CW) x`在哪里
  加速CW 省去当前估计值。 `A`是从
  上一个酋长状态的过滤器被交出,而规划的模型's
  双体+额定J2. 模型 错误在一段时间内保持关联
  `tau`有白色-噪声等同密度的`tau * a^2`. 仅
  跨道为外形 (`SHAPED_AXES`):在列车回放,塑造
  射线和沿航线移动 没有飞机上的统计数据。
  `ClosedLoopSampleConfig.q_shape_tau_s`开机. 默认是
  关闭和过滤器的位数不变:基线臂复制
  the frozen E13-07 counts exactly.
- **Calibration.** `calibrate_q_accel` also splits the rolling residual into
  省略的术语和剩余(`omitted_cw_term`). 跨道开始
  at the remainder density, 7.18e-12 m²s⁻³, plus the omitted term's
  one-interval density `tau = T = 20 s`. The omitted term explains 82% of
  射线,56%走道,99.7%走道速度
  剩余部分。
- **Position-only roll noise (task #617).** The shaped density fixed
  跨轨道速度,但左侧跨轨道 *职位* 分布不足
  列车群:一个速度级错误直接进入位置,
  提高速度密度以覆盖其超覆盖速度. 这么说
  `RelativeNavEKF(roll_position_noise_scale=...)`后加
  `(scale * dt * w_x)^2 * m m'`到仅`P`的位置块,与.
  `m = (0, rho_z, -rho_y)` 根据当前估计的卷曲组合.
  缩放不是在综艺指数上调取的: 它是被网格选中的
  查取(0.03,0.1,0.3,1.0,3.0;0.03是该运动的J2 `sigma_rel`.
  所有校准指数的集成式闭路飞行0-2(66跑道),
  用于在日志中最接近1的集合跨轨道ANEES
  集合十字历元 比例0.70. ANEES跑出集合十字架
  1.166;1.155;1.081;0.865;0.694;1.0;3.0下同.
  历元楼(0.64,0.47),所以搜索选择**0.3**. 离开
  默认 (`scale = 0`) : 基线臂为位元不变.

### 卷轴(`b795951`,保存)

- **`gnc.ekf`**:`RelativeNavEKF(..., chief_accel=...)`运行过滤器上.
  滚动帧率。 笛卡尔的读取 来时取出卷名
  中,用 `R`通过同一线性映射, `make_estimate`取
  因此,公布的估计数保持`eci_to_lvlh`
  公约。 `q_accel_m2_s3`取一密度或每LVLH轴一密度.
  默认不变,位同:基线臂复制
  冰冻的E13-07数准确.
- **`rendezvous.gnc_campaign`**:`ClosedLoopSampleConfig.lvlh_roll`转弯.
  打开这个 主加速是计划模型(双体加.
  名义J2),不是事实.
- **校正,仅限火车臂**:`calibrate_q_accel`每趟列车会飞来.
  真相工厂按照自己的计划打开循环(前门漂移,执行)
  门被烧了,转移。 它收集一个感应期的 CW 残片每LVLH
  和返回集合滚动公约
  密度。
- **特宁,只有火车臂**:一相间残基下划为模型错误.
  因此测量密度
  仅仅是起点。 三轮宣布
  `q_i <- q_i * ANEES(velocity_i)^1.2`设定了天平. 在交叉轨道上
  `q_c`和`tau_c` 在一起,所以形状保持一个
  物理给。 每回飞行在列车校正上闭环
  (组别:0-21;指数:0.). 位置轴没有调谐,所以它们作为
  独立检查。

| 圆形 | q (radial, along, cross) m²s⁻³ | tau_c s | ANEES (r, a, c, ṙ, ȧ, ċ) |
|---|---|---|---|
| 测量 | 4.59e-8, 3.86e-8, 7.18e-12 | 20 | 1.34, 1.90, 3.85, 3.88, 4.48, 7.94 |
| 1 | 2.34e-7, 2.33e-7, 7.18e-11 | 200 | 1.29, 1.21, 1.14, 1.22, 1.19, 0.97 |
| 2 | 2.96e-7, 2.87e-7, 6.93e-11 | 193 | 1.26, 1.17, 1.15, 1.09, 1.08, 0.99 |
| 最终报告(报告武器上流出) | **3.27e-7, 3.17e-7, 6.85e-11** | **191** | |

没有搁置样本有助于校正或调试。 综艺臂使用列车指数3,位于校准指数0 – 2外.

## 结果:每轴ANEES横行

The ANEES is computed per LVLH axis over the N runs of an arm, on the 202
epochs every run scored. The test is the 95% band chi²(N)/N (Bar-Shalom, Li
& Kirubarajan sec. 5.4). The gate needs the time-averaged ANEES inside the
band and the per-epoch ANEES inside it on at least 70% of epochs. Values
outside the band are in bold.

**ANEES** (holdout N = 24, band [0.517, 1.640]; ensemble N = 22, band
[0.499, 1.672]):

| 手臂 | 射线 | 随行 | 交叉 | 射线率 | 顺率 | 交叉率 |
|---|---|---|---|---|---|---|
| 基线,q = 3e-8,无卷 | 1.45 | **2.39** | **61.9** | **6.00** | **5.88** | 1.60 |
| 上个固定, q = 1.03e-5, 无卷 | 0.60 | 0.61 | **3.18** | **0.11** | **0.11** | **0.07** |
| `b795951`,卷起,恒克(坚守) | 1.16 | 1.16 | 1.15 | 1.07 | 1.01 | 1.05 |
| `b795951`,卷起,恒克(列车综艺节目) | 1.08 | 1.10 | 1.57 | 1.09 | 1.06 | 1.09 |
| 合格并有形状的横道(防守,`1e99234`) | 1.16 | 1.16 | 1.09 | 1.07 | 1.01 | 1.13 |
| 合格并有形状的跨道(列车综艺,`1e99234`) | 1.08 | 1.10 | 1.46 | 1.09 | 1.06 | 1.16 |
| 合格,+滚动位置噪声0.3(停放) | 1.16 | 1.16 | 1.00 | 1.07 | 1.01 | 1.12 |
| 合格,+滚动位置噪音 0.3(列车综艺) | 1.08 | 1.10 | 1.32 | 1.09 | 1.06 | 1.14 |

**乐队内部的时代分数** (地上0.70):

| 手臂 | 射线 | 随行 | 交叉 | 射线率 | 顺率 | 交叉率 |
|---|---|---|---|---|---|---|
| 基线 | 0.74 | 0.49 | 0.07 | 0.49 | 0.38 | 0.49 |
| 前一个固定 | 0.64 | 0.67 | 0.40 | 0.00 | 0.00 | 0.00 |
| `b795951` (搁置) | 0.97 | 0.87 | 0.98 | 0.79 | 0.80 | **0.52** |
| `b795951` (列车综艺) | 0.73 | 0.95 | **0.58** | 0.75 | 0.87 | **0.59** |
| 合格(搁置,`1e99234`) | 0.97 | 0.87 | 0.99 | 0.79 | 0.80 | 0.92 |
| 合格(训练团,`1e99234`) | 0.73 | 0.95 | **0.59** | 0.75 | 0.87 | 0.89 |
| 合格+滚出噪音(按住) | 0.97 | 0.87 | 1.00 | 0.79 | 0.80 | 0.92 |
| 合格+滚动噪音(列车组合) | 0.73 | 0.95 | 0.77 | 0.75 | 0.87 | 0.85 |

惯性轴的数量与个案的误差/变化平均值相同:

| 手臂 | x | 区域 | z | vx (韩语) | 亚文 | vz |
|---|---|---|---|---|---|---|
| 基线 | 23.1 | 19.3 | 22.5 | 5.47 | 4.30 | 4.61 |
| 前一个固定 | 1.47 | 1.34 | 1.58 | 0.092 | 0.089 | 0.087 |
| `b795951` (搁置) | 1.13 | 1.16 | 1.18 | 1.10 | 0.90 | 1.04 |

### 跨轨率,历元乘以历元

The holdout cross-track-rate ANEES, averaged over each tenth of the
4030 s scored span:

```
t from (s)             10    410   810   1210  1610  2010  2410  2810  3210  3610
b795951, constant q    0.80  1.69  2.07  2.04  1.22  0.69  0.46  0.49  0.54  0.56
shaped cross-track     1.02  1.06  0.92  0.99  1.11  1.43  1.32  0.93  0.92  1.56
```

### The final gate: ensemble cross-track position (closed, task #617)

At `1e99234` the train ensemble's cross-track position ANEES ran 1.6 to 2.4
from about 800 to 2800 s, above the band on 41% of epochs, concentrated in
a few draws (cluster 9, J2 coefficient 5.8% off nominal, per-case mean 6.4
against a median of 1.15; per-case correlation with the J2 error 0.3).
On the holdout the same axis was in band on 99% of epochs. The
position-level process noise suggested here was tried as the
roll-position noise above: it is shaped by the same `w_x * rho` coupling
that carries the roll error, it inflates position variance only, and its
scale is selected on calibration indices 0–2, never on the ensemble
index 3 or the holdout. With scale 0.3 the ensemble cross-track epoch
rate is 0.77 and the time-averaged ANEES 1.32, inside the frozen band;
the holdout cross-track epoch rate is 1.00. All 17 gates pass. What
remains unproven is the mechanism: the position-level noise closes the
gate whether or not the J2-coefficient roll error is its whole cause,
and a J2-coefficient state was not attempted.

## 六道口(同为24参考样本,同为判决API.

| 手臂 | 最佳NEES 传球 | 平均/平均(最大) | per-row χ²(6) band rate, min | 3 + 覆盖,分钟 | obs NIS通过 |
|---|---|---|---|---|---|
| 基线(已冻结的再生产) | **0/24** | 14.29 (17.33) | 0.015 | 0.267 | 24/24 |
| 前一个固定 | 24/24 | 0.815 (1.11) | 0.559 | 0.921 | 24/24 |
| 合格 | **24/24** | 1.057 (1.46) | **0.817** | 0.936 | 24/24 |
| 列车总和,基线 | 0/22 | 13.92 | 0.094 | 0.312 | 22/22 |
| 合格列车 | **22/22** | 1.093 (1.87) | 0.678 | 0.837 | 22/22 |

每行频带率的下限在**0.70**回放,值先被宣布,合格被扣臂在0.792清放. 之前的修补在0.559失败了. 频段率和覆盖门仅适用于参考臂. 在综艺节目上,他们被录制下来,但没有被关入门,在那里,综艺节目的0.574和0.802不会清场.

**Independent dynamics.** Each qualified reference run is re-flown with
scipy dop853 from the recorded truth initial state plus the executed control
events. The reconstruction matches the recorded truth to within 1.0 mm. Re-scored
against that track, the mean NEES/dof is at most 1.113x the recorded
value. The bench does not re-fly with TudatPy, so the
artifact records that line as `not_checked` with the reason. The E13-07
TudatPy line stands as recorded there.

## 接受变更

No gate changed in the task #617 run either: the declaration and its
floors are the ones `b795951` ran under, and the new roll-position noise
is a filter change only, recorded in `acceptance_changes` with the
previous entries. All were declared before the run that produced the
artifact. The bench writes these changes into the artifact under
`acceptance_changes`:

- `qualified.chi2_band_rate`又被关在第一层
  0.70. The c39fc54 artifact had dropped it after it failed at 0.559. That
  记录是`amendment`字段用手加到JSON上,它争论
  不足是无害的过度分散。 其实是
  分布不足的位置取消分布过快的速度。 这个文物
  替换该记录,其JSON没有手加字段.
- `qualified.per_axis_anees`和`ensemble.per_axis_anees`为新作. 这个
  每轴测试贯穿独立运行, 而不是在一个运行中: 一个运行中
  运行的每轴时间平均值太自定义相关( lag -1 about 0.9 on)
  位置),为一基平分乐队. 记录每个轴的个案手段,而不是
  有门
- `calibration.q_hat_increases`被放弃. 斯卡拉克是巨大的,因为它
  覆盖了帧错误,所以其大小不是一个标准。
- `ablation.previous_fix_cancels`为新作. 前面的修补通过 6-dof
  判决(24 / 24),并失败了每轴测试.

## 测试

`tests/test_e13_07b_navigation_consistency.py`覆盖两层:

- **Unit layer.** The roll term is the time derivative that `eci_to_lvlh`
  省去,而过滤器没有它漂移在交叉轨道。
  `lvlh_relative_dynamics`是CW 在环形双体轨道上,在一
  two-body + J2 pair it leaves under 1e-6 m/s² of cross-track acceleration
  where CW leaves about 2e-5. The shaped density is the base density plus
  `tau a^2`并准确进入`P`. 没有形状,过滤器就是
  unchanged bit for bit. The calibration's omitted term carries over 99% of
  跨轨速度残留。 间隔估计器恢复为白色
  加速并标记速度级错误。 合成共变
  位置分散和速度过快通过 6-dof
  上尾率和波段率的检查 但没有达到每轴ANEES
- **Evidence layer.** The verdict follows the gates. The acceptance record
  等于法官自己的声明。 每道一轴ANEES出入口被重建
  from the artifact's per-epoch series against a band computed in the test.
  被冻结的E13-07证据完好无损. 记录的结果是:
  所有门都经过了被冻结的束缚, 和滚动位置的尺度是
  仅根据校正指数选定。 研究文物也经过检查:
  理想的过滤器清除地板, 名义上 - J2 模型离开跨轨率
  并且形状的密度会通过 每一个得分的列车指数。
