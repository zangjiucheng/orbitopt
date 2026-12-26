# 态度动态(E21).

Typed rigid-body pointing and slew stages driven by orbit histories,
in `orbitopt.attitude`. The E21-02 qualification of the propagation is
`qualify_propagation()` in `orbitopt.attitude.qualification`; this page
covers the contracts.

## 公约

Quaternions are scalar-first `(w, x, y, z)` and `R(q)` is the active
body -> inertial map, `v_inertial = R(q) v_body` — the same formula as
`orbitopt.flightlab.sixdof.rigidbody`. Rates are body
`(p, q, r)` in rad/s. Frames use the package's one vocabulary
(`GCRS`, `ECEF`, `LAUNCH_ECI`); times are elapsed seconds from the
stage start, with the epoch timescale declared on the artifact
(`UTC` / `TT` / `TDB`).

## 阶段和行为者忠诚

`PointingStage`跟踪从`OrbitHistory`(`nadir`,`velocity`,`sun`,或`fixed_inertial`方向)和`SlewStage`跟踪到一个固定的想要的正弦; 一个平原`AttitudeStage`等`hold`保持了初始姿态(只有`hold`可能是一个裸露的基站级). 每个舞台宣布`ActuatorSpec`的忠诚:

| 忠诚 | 应用扭矩 |
|---|---|
| `ideal` | 直接命令拖曳 |
| `saturated` | Commanded torque clamped to `max_torque_n_m` |
| `saturated_lagged` | 饱和,然后是一等相差(`lag_time_constant_s`) |

忠诚可能不会要求物理学不会携带它的光谱:没有扭矩限制的`saturated`,或者没有滞后常数的`saturated_lagged`,在构造时失败. 忠诚度在RK4集成内部被应用,而不是在事后被夹住:饱和指令是每个步骤上所持有的零顺序,后滞完全被跨步骤解决(RK4相见其平均值,所以角冲动是准确的),后滞输出从休息开始. `run_stage`拒绝非阳性或非无限`dt_s`和1以下`sample_every`.

## 资格(E21-02).

`orbitopt.attitude.qualification.qualify_propagation()`对照不重复使用RK4之四集成器的参考文献对生产宣传器进行检查:封闭式无牵引力(主轴和轴向对称)和常轨(主轴和同位素)固定装置、惯性角动和能变体、旋转-母体Lie-组型参考集成器和三明治-DCM帧/标志检查(包括指向阶段确实将机体轴置于目标上)。 它返回一个JSON-安全报告;电池运行在`tests/test_e21_02_attitude_qualification.py`. 限定有效机构的资格 - > 上面的惯性公约:用`R(q)`来计算期望的态度和指错,而不是反向。

## 历史、规划者、工作台

`run_stage`返回一个`AttitudeHistory`(正方位,速率,被应用的扭矩,对于指向阶段,每个样本的指向错误;第一个样本带有在阶段开始时所应用的扭矩). 舞台、历史和文物通过包装的`orbitopt/schemas/attitude-stage-1.0.json`计划环行走。 每个文物都披露其振动器的忠诚性以及它不产生模型的效果(重力梯度、空气动力学、SRP和磁扭矩、惯性变化、灵活性/散射);拒绝提供`not_modelled`的任何这种文物。

`AttitudePlanner.plan` turns a stage into an artifact;
`capability_report()` is the JSON-safe capability metadata a planner
reads before writing a stage. The Qt-free Workbench panel model in
`orbitopt.viz.workbench.attitude` (`AttitudeWorkbench`) builds stages
from control values, plans them through the same planner, and
summarises histories for display. It builds every stage kind the
capability report offers (`pointing`, `slew`, `hold`).

## 示例

```python
from orbitopt.attitude import (AttitudePlanner, AttitudeState, InertiaTensor,
                               PointingStage, PointingTarget)
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample

history = OrbitHistory(frame="GCRS", samples=(
    OrbitSample(0.0, (7.0e6, 0.0, 0.0), (0.0, 7.5e3, 0.0)),
    OrbitSample(60.0, (6.9e6, 7.0e5, 0.0), (-7.5e2, 7.4e3, 0.0)),
))
stage = PointingStage(stage_id="nadir-1", kind="pointing", start_s=0.0, end_s=60.0,
                      inertia=InertiaTensor((10.0, 10.0, 10.0)),
                      target=PointingTarget(mode="nadir"))
artifact = AttitudePlanner().plan(stage, AttitudeState.identity(),
                                  orbit_history=history, dt_s=0.05)
print(artifact.history.max_pointing_error_rad())
```
