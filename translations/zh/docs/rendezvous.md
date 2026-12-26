# 约会

轨道对接计划 并核实两条轨道对接 在**LEO-RDV-001**参照任务中,追逐者从490公里高度起跑,并转移至1公里后500公里轨道上的目标被扣点.

| 页次 | |
|---|---|
| [Quickstart](rendezvous-quickstart.md) | 开启预计算运行,计划并验证任务,再运行独立再飞行. |
| [Theory](rendezvous-theory.md) | 相对运动,CW规划信封,对轨道传播和安全约束. |
| [Mission configuration](rendezvous-mission-config.md) | 集合配置 v 1.0 schema, 战地逐一进行. |
| [Verification report](rendezvous-verification-report.md) | 名义上,独立而有力的证据——单独标注,并有文摘. |

每个层背后的决定是ADRs:[relative-0001](adr/relative-0001-lvlh-relative-frames-cw-and-pair-propagation.md)(LVLH帧,CW信封,一对轨道传播),[rendezvous-0001](adr/rendezvous-0001-two-impulse-j2-targeted-lambert.md)(规划者),[rendezvous-0002](adr/rendezvous-0002-safety-constraints-whole-trajectory.md)(安全),[rendezvous-0003](adr/rendezvous-0003-independent-refly-tudatpy.md)(独立再飞行),[rendezvous-0004](adr/rendezvous-0004-mission-studio-flightlab-replay.md)(studio再播放),[rendezvous-0005](adr/rendezvous-0005-dispersion-campaign-not-a-safety-factor.md)(分散运动). [E12-10 re-flight ADR](adr/rendezvous-0006-independent-robustness-reflight.md)描述对所选分散病例的独立检查.

`examples/runs/leo-rdv-001`下有LEO-RDV-001的预计算任务演播室运行;[quickstart](rendezvous-quickstart.md)显示没有计算堆栈如何打开.

## 闭路式指导(E13)

E13增加相对导航,加长了卡尔曼滤波器,反馈引导,受限控制并设有安全监督. [GNC run contract](gnc-contract.md)定义了共享时钟和真实,观察,估计,命令和执行控制事件的记录.

| 录音研究 | 在其申报条件下的结果 |
|---|---|
| [Feedback guidance](benchmarks/e13_04_closed_loop_guidance.md) | **258/264**搁置案件通过反馈,**13/264**通过同样抽取的公开循环. |
| [Constrained control](benchmarks/e13_05_constrained_control.md) | The baseline, LQR and MPC passed **258**, **260** and **255** of 264 cases. The paired comparisons found no statistically significant difference. |
| [Post-abort safety](benchmarks/e13_06b_post_abort_safety.md) | 在同样的被注入的导航故障图纸上,故障后保存通行证从**155/264**升至**251/264**. 该研究报告报告了操作成本和虚假警报。 |
| [Independent GNC re-flight](benchmarks/e13_07_gnc_independent_reflight.md) | **24/264**闭路采样回流于tudatpy(全部6故障+18规则选取的成功):**0判决翻案**,最大到达后剩余0.16. |
| [Navigation consistency re-qualification](benchmarks/e13_07b_navigation_consistency.md) | **16/17 gates pass; overall NOT PASSED.** All six holdout axes pass. Train-ensemble cross-track position is in band on 59% of epochs against the declared 70% floor. |

这些都是模拟结果 对于宣布的压力病例。 E12被密封的参考文献及其独立证据仍在[verification report](rendezvous-verification-report.md)被描述.
