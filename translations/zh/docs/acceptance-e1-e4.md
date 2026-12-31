---
title: E1–E4 acceptance review
parent: Engineering
nav_order: 5
description: Scoped verification, resolved findings and evidence boundaries.
---

# E1-E4接受审查.

**Date:** 2026-11-15. **Initial reviewed revision:**
`d41ae5fb241fa072c8e2109067175339c1d12932`.
**Result: both reproduced blockers resolved in the accompanying fix.**
This is scoped local acceptance, not proof of deployed documentation or remote CI.

审查内容包括:犬类后端身份、JSBSim Aero、本土上层指导、双分支整合、恢复动因/chance/统计工作以及证据/接受矩阵。 最初的跑道有599出道口,一跳一跳和两个E2-04出道口,外加下面的独立物理反例.

## 1. 上升段物理证据被撤销.

**Resolved P1.** Previously, changing only the frozen ascent's
`physics_verified` flag to false still produced a passing chain, report and
full-mission gate. Neither boolean value appeared as independent evidence.
The chain now emits `ascent.physics_verified` for both boolean values:

| 投入 | 检查/ 独立证据 | 轨道注射/全程 |
|---|---|---|
| `true` | 通过 | 当其他大门经过的时候, |
| `false` | 失败( `physics_verification_failed` ) | 失败 |
| `null` | 明确未评估; 没有独立的检查 | 受其他适用检查的制约 |

回归涵盖所有三种有恢复和无恢复的数值,并验证了序列报告。 努尔不会成为积极的独立验证证据. 仅凭设计限制的传票仍不能证明曾进行过独立的再飞行。

代码:[`two_stage_leo.py`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/mission/two_stage_leo.py),`run_two_stage_leo`;[regression](https://github.com/zangjiucheng/orbitopt/blob/main/tests/test_mission_phases.py).

## 2. 冷冻参考可移植性不被接受.

**Resolved P2.** The initial macOS run exposed frame roundoff of about
`1.3924e-7 m` and `m/s`, exact equality on numeric event lists, and advisory
landing-plan drift of `4.817e-4 kg` fuel / `3.029e-3 s` duration.
An isolated landing-CI dependency environment also exposed different offline
IERS defaults between Astropy 6 and 8, producing metre-scale frame differences.

参考文献现在包括从原始的录制数据包取出一幅四行取地快照. 只有引用构建/重运行它;之后调用者的表格被恢复. 递归性比较将数值预算应用于数组,同时拒绝已改变的形状、密钥、布尔值和非无限值。 重建后的框架组件有`1e-6`绝对预算. 只有咨询起落起落的燃料/时间场使用`0.001 kg` /`0.01 s`预算,与溶解器的趋同和集成器的溶解相对.

**Recorded flight outputs are unchanged.** The physical-state limits remain
`0.01 m` and `1e-4 m/s`. Tests explicitly reject larger flown-state drift and
out-of-budget planning drift. The metadata-only update verifies existing hashes
first and preserves original recording provenance. See the
[reference procedure](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab-regression-ci.md#e2-04-the-frozen-dual-branch-reference-mission-task-257).

代码:[`e204_reference.py`](https://github.com/zangjiucheng/orbitopt/blob/main/scripts/e204_reference.py);[regressions](https://github.com/zangjiucheng/orbitopt/blob/main/tests/test_e204_reference.py).

## 修复 验证

| 环境/范围 | 结果 |
|---|---|
| macOS Python 3.12, NumPy 2.5.4 / SciPy 1.18.1 / Astropy 8.0.2; reference, phases, mission chain and reports | 142通过,1跳出,1被取消选举. |
| Isolated Python 3.12 landing-CI requirements: NumPy 1.26.4 / SciPy 1.13.1 / Astropy 6.1.7; reference and phases | 92通过 |

其他检查:后端/平面、指导、恢复和任务/报告核心(非缓慢):**283通过,1跳出**. 实际JSBSim出品上升段/相比较,合并上升段/恢复和数字/分析接受:**4通过**. 其他场景,合同,CLI /API 和外屏 Qt/时间线检查(非慢):**280通过**. 这些内容与上表重叠,不是添加剂总数。

两个环境都运行了真正的被冻结的恢复模拟,并将其与原记录的输出相比较为gfold 0.3.2. 被隔离的环境是对macOS的依赖兼容性检查,而不是执行的Linux CI任务. 取消选取的测试是昂贵的全参考优化器;跳过的负测试预计pygmo无法使用,但pygmo已安装. 一些一般相位固定装置警告默认的 IERS 数据覆盖;参考重放使用被冻结的快照.

For E3-03, the recorded 168 paired rows per arm reproduce all four success
counts, Wilson intervals and six exact McNemar p-values. These are unadjusted
pairwise tests; the 672 recovery flights were not re-run.

## 证据界限

E2-04 uses a synthetic, two-sample ascent handoff and prescribed orbit plus a
real recovery simulation. Parking propagation is out of scope. Passing this
fixture does not establish one continuously propagated ascent, orbit and return.
(E5-01, task #268: that gap is closed on the mission code path -- the full
mission chain's ascent is now computed by OpenTsiolkovsky with event-determined
staging and full time histories, `tests/test_mission_e5_real_ascent.py`; the
synthetic E2-04 fixture remains annotated as a fast-test exception only.)
The native F-07 comparison uses a disclosed modified upper stage.

本次审查没有建立完全昂贵的优化器/M-07启动,全存储套件,交互式桌面渲染,CUDA,Windows或Linux CI接受. 历史基准文件和屏幕外部件不能取代这些检查。
