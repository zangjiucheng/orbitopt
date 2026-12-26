# ADR rendezvous-0004: mission studio replay as a Flight Lab run with a sidecar (E12-06)

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** E12 Orbital Rendezvous & Mission Operations (Epic #389), E12-06 (#396)
- **Code:** `src/orbitopt/rendezvous/studio.py`, `src/orbitopt/flightlab/ui/rendezvous_panel.py`,
  `src/orbitopt/flightlab/{compare,scene_export}.py`, `src/orbitopt/flightlab/ui/{telemetry,flight_panel}.py`,
  `src/orbitopt/cli.py` (`orbitopt rendezvous studio`)
- **Evidence:** `tests/test_e12_06_mission_studio.py`
- **Builds on:** ADR rendezvous-0001 (plan), ADR rendezvous-0003 (independent verification), ADR relative-0001
  (`propagate_pair`, LVLH frames), the frozen FlightResult/scene/mission/replay v1 contracts

## A. 背景和问题

LEO-RDV-001被计划并被核实(E12-03),但从未是*看见*:任务要求任务在Flight Lab以轨迹,相对范围/速度曲线,操作时间和安全判断两种方式重放——重用现有的面板,而不是相平行的UI. 设计时有三个合同事实:

1. `flight-result-1.0`被冻结,其事件类的enum为上升段-只被冻结.
   (`ignition`…`MECO`…), so rendezvous maneuvers cannot enter the run manifest
   而不打破所有消费者的计谋。
2. 合同运行有一个地球场景,没有车辆:`vehicles=()`是合法的,
   但是没有地方可以执行这个计划,没有球场或球场
   验证报告(`RendezvousVerification`)不是
   `Verification` block, so its five gate checks do not appear in the Checks tab
   除非制片人重述
3. `propagate_pair`所制作的密集显示轨迹并不以
   已校验到位的到来状态: 子步到网格终点不同
   由已核实的双分腿由~4e-5分出,并重新确定从
   `arrival_epoch_s - drift_end_s` 而不是计划`tof_s` 需要另一个
   ulp. 上次对报告有异议的重播就是
   流出验证的故事禁止。

## 决定

1. **The studio run is a `FlightResult` v1 run directory plus one new sidecar.**
   `build_studio_run`写合同运行(`orbitopt rendezvous studio -o DIR`),
   `MultiSpacecraftMission`文档 (`mission.json`) 和统一重放
   (`replay.json`)——所有已发运的计程验证——并增加`rendezvous.json`.
   (`rendezvous-studio-1.0`):计划,验证,事件,保持结果,坚持.
   点和静态标记位置。 操纵/持有事件和区数据实况
   **only** in the sidecar; the run's `events` stay `()`. `RunBundle.rendezvous`
   随身携带到UI;
   不变。
2. **The last timeline sample is the verified arrival state, bit-exact.** The
   追逐者最后的样本是从`verify_plan`正中取出
   运行于相同的 t 0 状态( `tof_s` , 而非被再忽略的相差),而非
   from the dense grid; the arrival row also carries the *post*-Δv2 velocity. A
   `build_studio_run`(宽容1e-9)中的守护者比较了再生成的
   与报告相对,并拒绝就分歧进行竞选——
   第一个版本随密集端点被运出, 守护失败 。
   4.13e-5 m,这是发现差异而不是运出的原因.
   后序: `rel_speed` / `rel_*_lvlh` 曲线以准确的数字结束,
   (测试称`==`,而不是`approx`)
3. **Display extensions without renderer surgery.** The keep-out centre and the
   持有点作为现场标记机构进入现场(发射场)
   mechanism, `hideTrail` static trails); the two sidecar events join
   `timeline["events"]`喜欢任何合同活动. 五个相对通道的再利用
   外柱遥测管道 并排放**仅在出现时**,所以
   发射运行的频道集未受影响。 连接的标签
   侧车; 关键事件表显示侧车与合同的操纵
   事件。
4. **Deterministic provenance markers.** `git_sha`/`created_utc` and the omitted
   `backend`野外携带有固定记录的标记(全为零sha,任务为历元).
   因此运行会保持字节复制;`target_sha256`为相克-JSON.
   任务配置摘要

## 后果

- 生成 LEO-RDV-001与 `orbitopt rendezvous studio -o runs/leo-rdv-001-studio`,
  then select `leo-rdv-001-studio` in Mission Control's **Runs** workspace.
- 侧车显示元数据: `scene_export` 跳过错误的标记
  并且没有UI路径将其读入物理.
- 未来的有事件合同版本可以吸收侧车的`events`.
  逐字逐句地说;在管道中没有其他东西需要改变。
