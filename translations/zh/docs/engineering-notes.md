# 工程说明

执行决定、数字陷阱和轨道opt飞行任务管道的证据。 下面的测量描述了所命名的例子和硬件;它们并不是对其他输入的准确性保证.

## pygmo:`bfe`在包装前必须附加.

Attach a batch fitness evaluator to the raw UDA before wrapping it in
`pg.algorithm`. Not every pygmo algorithm supports `set_bfe`;
`optimize.runner` handles the supported cases. A missed attachment can fall
back to serial evaluation.

## SPICE:`J2000`和`ECLIPJ2000`不能互换.

相框因地而异,大约为23.4 °ooooli. 混合他们的状态可能造成数十万公里的错误. 在每次交接时检查框架和来源;轨道电平道使用`ECLIPJ2000`.

## RK4相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相相接相接相相接相接相接相接相接相接相接相相接相

靠近近地飞来,海岸大小的步子可能会错过相遇. 一个有文件记载的病例导致81,733最接近的距离,600 s RK4相比4,379公里相比于15相比或更小. 对正在研究的几何学进行反复的趋同检查;固定步骤并不是普遍准确性的保证.

## Verification layer: adaptive integrator + event location (task #136)

The verification propagator defaults to tudat's adaptive RKDP 8(7)
(`integrator="dop853"`); `rk4` is available for comparison. Events use
root-finding on dense output, with fine re-propagation where supported. In the
Keplerian example in `examples/11_event_location_comparison.py`, a 600 s
sample interval missed a 1,837.400 km perilune by 48.42 km; event location
recovered it to within 1 mm. The result is example-specific. An encounter
whose range rate does not change sign between samples can fall back to a
sample-wise minimum.

## Verification report: every verification emits machine-readable JSON (task #137)

Reports include residuals, integrator settings and convergence, conservation
checks, the force model and omitted effects. Energy and angular momentum are
not generally conserved in a perturbed trajectory; the applicable comparison
uses a central-body-only re-run. Reports use the
`verification-report-1.0.json` schema. `orbitopt run` writes reports next to
the scene; `ORBITOPT_VERIFICATION_REPORT_DIR` also enables library-call
report output.

每张支票都是在三个类别(任务# 243)下存档的,所以一张通行证永远不会模糊实际显示的内容. *数值一致性*-融合与目标设定按等式(步骤趋同,保护相接,目标设定相接相接)进行. *模型一致性*-这个模型的结果与参考文献模型相匹配,瞄准点或走廊(残基默认). *历史数据验证*-模拟匹配一个已公布的,被飞行的现实("星际飞船"宣布了时间线;飞行任务一旦存在遥测). 制片人必须把每张支票归为一类(`status_from_checks`拒绝其他方式);状态带有每张支票地图和每张分类的卷起,验证标签在其分类标题下列出支票. 包子把分类 整个报告。 加法是1.0计划中的添加剂:没有类别的文件仍然像以前一样验证和渲染.

## GPU不是总能更快的 -- -- 测量,不是假设

GPU的性能取决于批量大小和内核发射的起落起落. 预计算出月球/太阳麻黄素会从筛选回路中去除重复的解析;可选的被熔化出Numba CPU后端会加速最接近的进取筛选. 关于主机、时间、准确度和未计量的CUDA估计数,请参见[backend benchmark](benchmarks/fused_kernel_evaluation.md)。 在改变后端默认值之前测量目标工作量 。

## 牛顿在真实(简单)投入上存在分歧,不只是理论上

一个粗糙的月球飞人种子曾送出一发被淹没的牛顿溶解成分化. 目标检查精细的海岸猜想和盖子以及后退道牛顿阶梯. `tests/test_cislunar.py`锻炼出之前失败的种子;趋同仍然依赖于输入.

## Qt/VTK:截取了API实际捕捉到3 D视图.

`QWidget.grab()`可能返回黑色嵌入式OpenGL视图. 在取景口使用PyVista的`plotter.screenshot()`并用取取取取取取取取取取取取取取. `scripts/capture_screenshots.py`处理这个,包括Retina逻辑坐标定位. VTK测试需要在Qt的外屏插件无法创建OpenGL上下文的平台上显示.

## VTK 点标记: 恒定外观大小, 且此边台阶有错误

VTK's `render_points_as_spheres`使标记处于恒定屏幕-像素大小,避免相机缩放时的世界空间缩放出错.

## PyVista 滑动器: `interaction_event` 默认只释放

`add_slider_widget` 默认发布时召回. 拖曳必须持续更新时使用 `interaction_event="always"`;见 `tests/test_pv_viewer.py`.

## Cislunar / Artemis II 自由返回管道,全装

内置任务使用仅以地为主的兰伯特种子,再用联合月球B-平面和自由回放瞄准地球/月球/太阳动力. 独立重置-轨道传播对照[-7 °,-5 ° ]. 这是**真空几何检查**,不是对大气取暖,载荷或活性的评估;见[re-entry constraints](reentry_safety_constraints.md).

The 6,545 km perilune is a target input. The 2026-08-01 departure and 185 km
parking orbit are modeling choices, so the result is not a reconstruction of
the real Artemis II flight. The older `examples/05_artemis2_free_return.py`
targets flyby distance only and does not guarantee a return.

## 窗口搜索: 最小一个猪笼草不是一个盆地

`optimize.multistart` identifies separated local minima, optimizes each and
also searches the full window. It records the single-basin baseline and merges
duplicate optima. MGA window screening likewise keeps diverse first-leg
basins and re-ranks them using full MGA runs. `tests/test_multistart.py`
contains a two-valley regression case.

## Launch constraints in the fitness: measured effect on the optimum (task #153)

`LaunchConstraints`应用了C3车辆和站点脱落限制来进行分批健身. 它拒绝列表的C3曲线外的有效载荷,而不是外推. 无效的考生会受到分级的违纪行为;处罚方式需要足够大的重量来阻止违纪行为.

In the documented 2028 Earth–Mars example (Falcon 9, 4,000 kg), the
unconstrained optimum exceeded the C3 limit: 9.09 versus 9.00 km²/s². The
feasible solution departed about 2.4 days later and cost 26.8 m/s more. See
`examples/12_launch_constrained_transfer.py` and
[launch-data sources](launch-data-sources.md); these inputs are planning-level
estimates.

## Epochs: one leap-second-aware UTC -> TDB conversion (task #159)

`orbitopt.timescales` treats MJD2000 as a UTC label and converts to TDB seconds
past J2000 noon using leap seconds and the TDB−TT correction. It is checked
against SPICE and ERFA in `tests/test_timescales.py`. Earlier paths disagreed
by roughly 69 s for modern epochs, so frame and epoch conversions must use
the shared implementation.

## 统一任务管道(任务# 170)

`pipeline.run_pipeline`运行所配置的生命周期 :

```text
config → constraints → search → optimize → select → refine → verify → export
```

Its `PipelineResult` records per-stage status, candidates, physical models,
numerical checks and timing. Unused stages are `skipped`; stages after a
failure are `not_run`. The CLI also writes a pipeline JSON report. Stage
recording is implemented for `geo-raising` and `mars-transfer`.

## Candidate Selection and the Verification Gate (task #171)

`candidate_selection.py`删除不可行和几乎重复的候选人,在适用候选人限制时将剩余候选人排出等级并赞成多样性. 验证出入口记录每个候选人是否被接受,拒绝,贬低或评价. 一个失败或不受约束的候选人不是公认的成功。

对于火星来说,如果没有被选中的候选人通过,管道可以输出退化或倒置的轨迹为**尽最大的努力**,并带有警告和`success: false`. 大门、场景和CLI带警告 仅完成计算并不意味着验证.

## Benchmark scenarios with public references / analytic solutions (task #245)

`orbitopt.verify.benchmarks`(CLI:`orbitopt benchmarks`)定义了三种情景,每种情景都有*已冻结的预期值*(已公布的编号或封闭式溶液)和*宣布宽容*;测量从未看到参考:

1. `kepler_two_body` -- DOP853 propagation of a defined LEO-like state over
   ~ 1.28反对封闭式双体解决方案的革命(容忍).
   0.5 m / 5 mm/s),外加精确能量驱动检查数字运行.
2. `j2_secular_drift` -- one day of osculating J2 propagation for a
   太阳同步 700公里轨道(节点漂移与公众 +360 德克/热带)
   year reference, 0.01 deg/day) and a critical-inclination MEO orbit
   (frozen perigee: perigee drift ~0, 0.02 deg/day).
3. `starship_booster_catch` -- the Flight 15 booster return solved by
   `orbitopt.viz.starship_ascent` (后退+弹道倒地+着陆)
   与SpaceX公布的捕获量(~T +6:35,±60 s)相悖,
   catch 位置 (± 10 m; 公告绝不是输入 。

`tests/test_verify_benchmarks.py`运行了快CI套件中的所有三个 -- -- 回归门 -- -- 并且还从它们的公式中重新识别被冻结的常数,因此地球常数的漂移或参考数字不能静地移动入门站. `benchmark_report()`以验证-report -1.0文件(无新计划)发售套接字;`orbitopt benchmarks`从命令行运行(出出1于故障).


## Closed-loop GNC data contracts and the simulation clock (task #418)

`orbitopt.gnc` defines the five records a closed-loop run exchanges — truth, observation,
estimate, command, control event — under one versioned schema bundle (`gnc-contracts-1.0.json`),
and a `ClockSpec` that makes every sample/update/tick instant a pure function of its tick index,
so a dropped frame deletes a record and never retimes a later one. Plant truth flows only into the
append-only `GncRunLog`: guidance sees a `GuidanceInput` exposing one `Estimate`, the guidance-side
module contains no truth/plant identifier (AST-enforced), and the run log's causal gates plus the
E12-08-policy run digest make a sealed log replayable, tamper-evident evidence. Rationale:
ADR gnc-0001; usage: `docs/gnc-contract.md`.

## Relative-navigation EKF (task #419)

`orbitopt.gnc.ekf` adds the navigation state the closed loop estimates: a 6-vector LVLH EKF whose
process models delegate to E12-02 (`CwProcess` → `propagate_cw`, `NonlinearRelativeProcess` →
`propagate_pair`, reference chief advanced with the Jacobian batch) and whose measurement models
extract from E13-01 `Observation` records -- Cartesian readings rotated through the caller's chief
state, native range/angle/rate observables read from the record metadata, never re-derived from the
Cartesian field (that would double-count the noise). Every update returns the innovation/NIS report
the consistency gates consume, and `make_estimate` publishes onto the contract with the LVLH
covariance mapped inertially by `frame_covariance`. `orbitopt.gnc.nav_metrics` is the acceptance
toolkit: chi-square bands, NEES/NIS, k-sigma coverage, per-cluster stats, and the R-weighted
stacked-observability sweep. Evidence: `docs/benchmarks/e13_02_relative_nav_ekf.{json,md}` --
gates in `tests/test_e13_02_relative_nav_ekf.py`; rationale: ADR gnc-0002.
