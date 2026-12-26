# ADR gnc-0001: five record contracts and a uniform clock for closed-loop GNC (E13-01)

- **Status:** Accepted
- **Date:** 2026-11-26
- **Deciders:** E13 Closed-Loop GNC & Relative Navigation (Epic #416), E13-01 (#418)
- **Code:** `src/orbitopt/gnc/` (`contracts.py`, `clock.py`, `feed.py`, `recording.py`, `sim.py`),
  `src/orbitopt/schemas/gnc-contracts-1.0.json`
- **Evidence:** `tests/test_e13_01_gnc_contracts.py`, `tests/test_e13_01_clock_contract.py`,
  `tests/test_e13_01_truth_isolation.py`, `tests/test_e13_01_replay.py`
- **Builds on:** ADR relative-0001 (`RelativeState`, pair propagation), ADR rendezvous-0004
  (封存回放),E12-08 Canonical-plan文摘政策 (sha 256,8-相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相當相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相

## A. 背景情况

E12 qualified rendezvous plans open-loop: a plan was verified, then propagated. Closed-loop
guidance and navigation (#416) introduces a plant whose true state must never be an input to the
law that steers it, and a sensor/estimator/control loop whose timing decides what each module was
allowed to know. Two failure modes have to be closed architecturally, not by care in a notebook:

1. **Truth leakage.** If plant truth reaches the guidance law — or the record claimed as an
   观察所携带的是真理,而不是一种衡量方法。
   循环生产是虚构的。
2. **Clock drift.** If a dropped frame shifts the next sample, or latency is retro-applied, the
   运行的时间戳不再说明估计器消耗了什么以及何时消耗;重放停止作为证据.
   E12-10还测量了作为主要故障源的起动器执行错误,因此,
   *其实*型推进器确实需要自己的记录,与所指挥的分离.

## 决定

1. **Five versioned record kinds** — `TruthSample`, `Observation`, `Estimate`, `Command`,
   `ControlEvent`-由`gnc-contracts-1.0.json`分出计划,各有出处字段.
   (源传感器,源观测/命令,源指令). `Observation`和`Estimate`
   将 E12-01 `relative-state-1.0` 文档逐一嵌入;没有平行的相对状态类型是
   介绍。
2. **One `ClockSpec` owns every instant.** Timescale is uniform `TT` or `TDB` (UTC inside a control
   循环被拒绝). 每个样本、更新和勾选时间都是其勾选指数的一个纯函数
   (`phase + n·period`;被丢放的传感器滴答在时钟文档中被宣布,所以
   放下删除记录, 以后从不重复记录 。 宣布并强制执行感应延缓;
   控制将命令射击时间与激活时间分开。
3. **Guidance sees a one-record view, not the plant.** `GuidanceInput` is a frozen capability
   对象为 `__slots__ = ("_latest",)`,带一个 `Estimate`;法律是自由函数:
   `(GuidanceInput, time)`. `feed.py`被禁止提及真相:任何AST测试失败.
   模块中的 `truth` / `plant`标识符. 植物将真理直接写到运行日志上.
4. **A run log closes and seals the run.** `GncRunLog` validates every causal gate on append
   (抽样后的计量、抵达后的估算、请求时间的激活、一个事件)
   每个命令,任务名册历元等于时钟`t0`),然后将`run_digest`封上.
   使用 E12-08 文摘策略的可读文档; `read_run_log` 重新验证并重新检查
   文摘,所以封存的跑是可回放的证据,而不是笔录.
5. **可选 `plan_digest`** (64- hex) 将一跑捆绑在一个E12-08的克能计划上而无需强制.
   封闭式学习要有计划

## 后果

- 闭路结果在同一项消化学科E12下变得可以重播和不言自明
  已建立; # 416后继者继承了时钟,无法重新定义时间.
- 孤立是机器检查(推-侧`TypeError`,`__slots__`,AST扫描),所以是一个未来.
  方便"只是把真理传递给法律"打破了测试,而不是默默地进行实验.
- 成本: 再次将一个图案捆绑到版本; 运行不能混合挂起点 UTC( 有意);
  `sim.py`的参考sim是J2/CW-级对子传播器——独立物理再飞行停留.
  tudatpy工具机的工作(ADR会合-0003/0004),不属于本合同.

## 拒绝的替代品

- **一个消息总线/ pub- sub 模拟框架 :**增加运行时间依赖,仍需要一个
  sealing story for replay; the five record kinds plus a push-only feed give the same isolation
  没有新的机器。
- **传感器时标 :** 为E12故意避免的转换而记账;制服
  时钟带有宣布的相相,相相相相相和相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相
- **将真理传递给旗下快速测试的指引:**是一面有TODO的外泄;
  # 418的接受标准要求结构隔离.
