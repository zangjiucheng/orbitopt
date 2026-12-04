# E13C Q-12: navigation-consistency re-qualification, per LVLH axis (task #536)

Epic #533 (QC carry-over). The E13-07 independent GNC verification
([report](e13_07_gnc_independent_reflight.md) /
[artifact](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07_gnc_independent_reflight.json)) matched the campaign verdicts
24/24 but failed **navigation consistency 24/24**: observation NIS passed at
about 1.00/dof, while estimate NEES averaged **14.29/dof** with about 74% gate
violations. This benchmark finds the cause, fixes it in the filter, and
re-qualifies the same 24 reference samples per LVLH axis, so axes that err in
opposite directions cannot cancel.

**Verdict: NOT PASSED.** 16 of 17 declared gates pass, one more than at
`b795951`. The holdout now passes the per-axis ANEES test on all six axes:
cross-track rate is inside the band on 92% of holdout epochs, up from 52%.
The one failing gate is `ensemble.per_axis_anees`, on the 22-run train
ensemble: cross-track **position** is inside the band on 59% of epochs (58%
before), under the declared 70%. Its time-averaged ANEES, 1.46, is in band.

The machine reading is
[`e13_07b_navigation_consistency.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07b_navigation_consistency.json),
written whole by the bench at commit `1e99234`. The choice of process model
was made on train draws only, in
[`e13_07b_process_model_study.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07b_process_model_study.json),
written by `benchmarks/bench_e13_07b_process_model_study.py` at the same
commit. To reproduce:

```console
PYTHONPATH=src python benchmarks/bench_e13_07b_process_model_study.py --jobs 16
PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 24
```

The qualification took 287 s at 24 jobs and the study 168 s at 16 jobs, CPU
only, with Python 3.10.22, numpy 1.26.4 and scipy 1.13.1, built from
`envs/cpu.conda-lock.yml`. The qualification flew 66 tuning flights and 116
matrix flights, and ran a 66-draw calibration. The artifact binds the frozen
E13-07 evidence by SHA-256 `f0081577…2c9c`, and that file is unmodified.

## 根原因: 过滤器的 LVLH 框架不滚动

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

这是一个速度级错误进入位置 。 一个白色加速过程噪声`Q`不能代表它,因为`Q`将`q T^3/3`放在速度每`q T`的位置上. 校准显示66列车图上的形状: 单间CW预测残基, 位置块第二瞬间除以其白色加速值(1表示白色加速度,0.75表示在间隔期间的加速度恒定):

| `rho_dot`公约 | 射线 | 随行 | 横 |
|---|---|---|---|
| 纯普通( `eci_to_lvlh`, 过滤器使用什么) | 0.76 | 0.74 | **731** |
| 滚动(`d(rho)/dt`) | 0.76 | 0.75 | 2.86 |

The previous fix raised one scalar `q` to 1.03e-5 m²s⁻³. That was enough to
cover the cross-track position error, but it left velocity over-covered by
about 10x. The 6-dof NEES passed 24/24 only because the two errors cancelled.
The ablation arm below re-flies that fix and shows the cancellation.

## 第二条原因:J2跨轨加速CW退出.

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

| 模型 | index 0 | index 3 | index 1 | 每轴大门 |
|---|---|---|---|---|
| CW,常密度(`b795951`). | **0.64** | **0.67** | 0.75 | 失败 2 3 |
| 双体+名义J2, 自己的首席 | **0.67** | **0.47** | **0.44** | 失败 3 3 |
| 双体 + 额定 J2, 真相主框架 | **0.64** | **0.53** | **0.56** | 失败 3 3 |
| 双体 + 画幅真实的 J2 系数 | 1.00 | 0.81 | 1.00 | 通过 2 3 |
| CW,跨轨密度跟随省略的术语 | 0.97 | 0.78 | 0.94 | **passes 3 of 3** |

模拟名义J2不修复. J2系数在竞选中每组有3%的差别,3%的误差与全词相同时间形状. 在J2术语的模型化下,调谐的密度下降约100 x,因此3%部分将不一致设定为自己. 甲骨文行证实了这一点:鉴于平局的真正系数,跨轨率是一致的. 导航过滤器无法知道这个系数 。 省略名词之后的密度在每个得分的列车指数上都通过整扇门,所以资格标准使用.

## 修补

- **形状跨轨密度.** `RelativeNavEKF(q_shape_tau_s=...)` 加上
  `tau_i * a_i^2` 到轴`i` 在每一个预测,`a = (A - A_CW) x`在哪里
  加速 CW 在当前估计值中省略。 `A`从
  上一个酋长状态的过滤器被交出,规划模型's
  双体+名义J2. 模型 错误在一段时间内保持关联
  `tau`拥有白色-噪声等效密度,约合`tau * a^2`. 仅
  跨轨是形状(`SHAPED_AXES`):在列车的重播,塑造
  光圈和沿航线移动 没有飞机上的统计数据。
  `ClosedLoopSampleConfig.q_shape_tau_s`开启. 默认是
  关闭, 过滤器的位数不变: 基线臂复制
  the frozen E13-07 counts exactly.
- **Calibration.** `calibrate_q_accel` also splits the rolling residual into
  省略的术语和剩余(`omitted_cw_term`). 跨轨道开始
  at the remainder density, 7.18e-12 m²s⁻³, plus the omitted term's
  单间密度 `tau = T = 20 s`. 省略的术语解释 82%
  射线,56%沿轨,99.7%跨轨速度
  剩余部分。

### 卷线(`b795951`,保留)

- **`gnc.ekf`**:`RelativeNavEKF(..., chief_accel=...)`运行在屏幕上的过滤器.
  滚动帧率。 笛卡尔的读物 来的时候会拿起卷轴
  中,用 `R`通过同一线性映射, `make_estimate`通过
  因此,公布的估计数 保留`eci_to_lvlh`
  公约。 `q_accel_m2_s3`每LVLH轴取一个密度或一个密度.
  默认不变,位点相同:基线臂复制
  冰冻的E13-07准确计算.
- **`rendezvous.gnc_campaign`**:`ClosedLoopSampleConfig.lvlh_roll`转弯.
  打开这个 首席加速器是计划模型(双体+
  名义J2),而非事实.
- **校准,仅限火车臂**:`calibrate_q_accel`每趟列车都飞行.
  真相工厂按照自己的计划开放循环(前门漂移,执行)
  门烧,转. 它收集一个感应期的CW 残基每LVLH
  两项公约的轴心并返回集合滚动公约
  密度。
- **土宁,只有火车臂**:单间残基低报模型错误.
  保持过滤器内存的关联,所以测量密度
  只是起点。 三轮宣布
  `q_i <- q_i * ANEES(velocity_i)^1.2`设定天平. 在交叉轨道上
  `q_c`和`tau_c`合二为一,所以形状不变
  物理给。 每圈飞在列车校准图上闭环
  (分组:0 – 21,索引:0 ). 位置轴不调谐,所以它们的作用是
  独立检查。

| 圆形 | q (radial, along, cross) m²s⁻³ | tau_c s | ANEES (r, a, c, ṙ, ȧ, ċ, ċ) |
|---|---|---|---|
| 测量 | 4.59e-8, 3.86e-8, 7.18e-12 | 20 | 1.34, 1.90, 3.85, 3.88, 4.48, 7.94 |
| 1 | 2.34e-7, 2.33e-7, 7.18e-11 | 200 | 1.29, 1.21, 1.14, 1.22, 1.19, 0.97 |
| 2 | 2.96e-7, 2.87e-7, 6.93e-11 | 193 | 1.26, 1.17, 1.15, 1.09, 1.08, 0.99 |
| 最终(在报告的武器上流动) | **3.27e-7, 3.17e-7, 6.85e-11** | **191** | |

没有搁置样本有助于校准或调试。 综艺臂使用列车指数3,该指数位于校准指数0 – 2之外.

## 结果:每轴ANEES横贯

The ANEES is computed per LVLH axis over the N runs of an arm, on the 202
epochs every run scored. The test is the 95% band chi²(N)/N (Bar-Shalom, Li
& Kirubarajan sec. 5.4). The gate needs the time-averaged ANEES inside the
band and the per-epoch ANEES inside it on at least 70% of epochs. Values
outside the band are in bold.

**ANEES**(Koldout N = 24,乐队[ 0.517,乐队1.640 ];综艺N = 22,乐队[ 0.499,乐队1.672 ]):

| 手臂 | 射线 | 随行 | 横 | 射线率 | 随带率 | 交叉率 |
|---|---|---|---|---|---|---|
| 基线,q = 3e-8,无卷 | 1.45 | **2.39** | **61.9** | **6.00** | **5.88** | 1.60 |
| 前一个固定, q = 1.03e-5, 无卷 | 0.60 | 0.61 | **3.18** | **0.11** | **0.11** | **0.07** |
| `b795951`,卷,恒q(坚守) | 1.16 | 1.16 | 1.15 | 1.07 | 1.01 | 1.05 |
| `b795951`,卷,恒q(列车综艺) | 1.08 | 1.10 | 1.57 | 1.09 | 1.06 | 1.09 |
| 合格、形制跨轨(持有) | 1.16 | 1.16 | 1.09 | 1.07 | 1.01 | 1.13 |
| 合格、形制跨轨(列车组合) | 1.08 | 1.10 | 1.46 | 1.09 | 1.06 | 1.16 |

**乐队内部的小时代**(底座0.70):

| 手臂 | 射线 | 随行 | 横 | 射线率 | 随带率 | 交叉率 |
|---|---|---|---|---|---|---|
| 基线 | 0.74 | 0.49 | 0.07 | 0.49 | 0.38 | 0.49 |
| 前一个固定 | 0.64 | 0.67 | 0.40 | 0.00 | 0.00 | 0.00 |
| `b795951`(搁置) | 0.97 | 0.87 | 0.98 | 0.79 | 0.80 | **0.52** |
| `b795951`(列车综艺). | 0.73 | 0.95 | **0.58** | 0.75 | 0.87 | **0.59** |
| 合格(暂停) | 0.97 | 0.87 | 0.99 | 0.79 | 0.80 | 0.92 |
| 合格(训练团) | 0.73 | 0.95 | **0.59** | 0.75 | 0.87 | 0.89 |

惯性轴的数值与个案误差/变异平均值相同:

| 手臂 | x | 区域 | z | vx 数据 | vy | vz |
|---|---|---|---|---|---|---|
| 基线 | 23.1 | 19.3 | 22.5 | 5.47 | 4.30 | 4.61 |
| 前一个固定 | 1.47 | 1.34 | 1.58 | 0.092 | 0.089 | 0.087 |
| `b795951`(搁置) | 1.13 | 1.16 | 1.18 | 1.10 | 0.90 | 1.04 |

### 跨轨率,历元乘历元

The holdout cross-track-rate ANEES, averaged over each tenth of the
4030 s scored span:

```
t from (s)             10    410   810   1210  1610  2010  2410  2810  3210  3610
b795951, constant q    0.80  1.69  2.07  2.04  1.22  0.69  0.46  0.49  0.54  0.56
shaped cross-track     1.02  1.06  0.92  0.99  1.11  1.43  1.32  0.93  0.92  1.56
```

### 仍然失败的东西: 组合跨轨道位置

On the train ensemble the cross-track position ANEES runs 1.6 to 2.4 from
about 800 to 2800 s, above the band on 41% of epochs, as it did before
(1.8 to 2.6). It is concentrated in a few draws: cluster 9, whose J2
coefficient is 5.8% off nominal (2σ), has a per-case mean of 6.4 against a
median of 1.15. Across the ensemble the per-case cross-track position error
correlates with the J2 coefficient error at 0.3. On the holdout the same
axis is in band on 99% of epochs.

这符合所计量的研究的其余部分。 在J2术语的模型化下,跨轨位置残基保持了大约700倍于其白加速值:一个速度级错误的位置块. 滤波器以名义-J2卷转换速率,但真实框则以抽取的J2系数转换. 13 mm/s卷期上的3%误差约为0.4 mm/s跨轨位置速率,若不过度覆盖速度,白加速密度无法携带. 研究报告对此作了衡量。 它导致 综艺失败是推断的,没有显示。 接下来的修补是大小相同的位置级过程噪声,或者J2-系数态. 两者都必须在列车图纸上设计,然后才能再次进行阻击飞行,而且这两件事都没有尝试过。 城门如所宣.

## 六斗门(同名24参考样本,同名判决API).

| 手臂 | 最高NEES 传球 | 平均/平均(最大) | per-row χ²(6) band rate, min | 3 + 覆盖,分钟 | obs NIS通过 |
|---|---|---|---|---|---|
| 基线(冻结的复制品) | **0/24** | 14.29 (17.33) | 0.015 | 0.267 | 24/24 |
| 前一个固定 | 24/24 | 0.815 (1.11) | 0.559 | 0.921 | 24/24 |
| 合格 | **24/24** | 1.072 (1.51) | **0.792** | 0.936 | 24/24 |
| 列车总和,基线 | 0/22 | 13.92 | 0.094 | 0.312 | 22/22 |
| 合格列车 | 21/22 | 1.124 (2.14) | 0.609 | 0.807 | 22/22 |

The per-row band-rate floor is back at **0.70**, the value first declared,
and the qualified holdout arm clears it at 0.792. The previous fix failed it
at 0.559. The band-rate and coverage gates apply only to the reference arm.
On the ensemble they are recorded but not gated, and there the ensemble's
0.574 and 0.802 would not clear them.

**Independent dynamics.** Each qualified reference run is re-flown with
scipy dop853 from the recorded truth initial state plus the executed control
events. The reconstruction matches the recorded truth to within 1.0 mm. Re-scored
against that track, the mean NEES/dof is at most 1.113x the recorded
value. The bench does not re-fly with TudatPy, so the
artifact records that line as `not_checked` with the reason. The E13-07
TudatPy line stands as recorded there.

## 接受变更

这一次没有改变大门:申报及其地板是`b795951`的下方。 法官在`acceptance_changes`的作品中,

- `qualified.chi2_band_rate`再次被关在第一层
  0.70. The c39fc54 artifact had dropped it after it failed at 0.559. That
  记录是`amendment`字段 用手加到JSON,它争论
  不足是无害的过度分散。 其实是
  分布不足的位置取消分布过快的速度。 这个文物
  替换该记录,其JSON没有手加字段。
- `qualified.per_axis_anees`和`ensemble.per_axis_anees`为新. 那个
  每轴测试横跨独立运行运行,不在一个运行范围内:单轴运行
  运行的每轴时间平均值太自动( lag -1 大约 0.9 上)
  姿势),为奇方乐队. 每轴记录每个案件的手段,而不是
  门。
- `calibration.q_hat_increases`被放弃. 斯卡拉的Q很大,因为它
  覆盖了帧错误, 因此其大小不是一个标准 。
- `ablation.previous_fix_cancels`为新. 前面的修补通过 6 - dof
  判决(24 / 24 ),每轴测试失败.

## 测试

`tests/test_e13_07b_navigation_consistency.py`覆盖两层:

- **Unit layer.** The roll term is the time derivative that `eci_to_lvlh`
  省略,而过滤器没有它漂移到交叉轨道。
  `lvlh_relative_dynamics`是CW在环形双体轨道上,并且位于
  two-body + J2 pair it leaves under 1e-6 m/s² of cross-track acceleration
  CW离开 大约2e-5。 形状密度是基密度加
  `tau a^2`,并进入`P`正如此. 没有形状,过滤器就是
  unchanged bit for bit. The calibration's omitted term carries over 99% of
  跨轨速度残留。 间隔估计器恢复白色
  加速并标记速度级错误。 合成共变
  位置分散不足和速度过度分散通过 6 - dof
  指上尾和带率的检查,但每轴的ANEES失败.
- **Evidence layer.** The verdict follows the gates. The acceptance record
  等于法官自己的声明。 每座轴式的ANEES门重建
  from the artifact's per-epoch series against a band computed in the test.
  冻结的E13-07证据完好无损. 记录的结果是:
  每轴闸门停靠, 综艺节目只失败于
  超轨位置 历元率. 研究文物也经过检查:
  理想过滤器清除地板,名义上 - J2 模型离开跨轨率
  并且形状密度会通过 每一个得分的火车指数。
