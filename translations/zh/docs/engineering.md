---
title: Engineering
nav_order: 7
has_children: true
description: Implementation notes, numerical benchmarks and regression tests.
---

# 工程学

- [Engineering notes](engineering-notes.md):数字方法和管道行为.
- [Compute worker lifecycle](mission-control-worker-lifecycle.md):工艺保障和测试.
- [CUDA kernel benchmark](benchmarks/fused_kernel_evaluation.md):测量和后端决定.
- [GPU regression testing](gpu-regression/README.md):程序与记录运行.
- [Reference tolerance audit](reference-tolerance-audit.md):EOP平接,比较预算和出处.
- [E1–E4 acceptance review](acceptance-e1-e4.md):经过测试的审校,解决了调查结果和证据限度.

## 工作流程触发器

| 变动 | 自动工作流程 |
|---|---|
| `docs/`的英语马克德语 | 页面构建与翻译草案. |
| README | 翻译稿. |
| `translations/`草案 | 不进行计算测试或重复翻译。 |
| 运行时代码、测试或计算配置 | CPU CI; GPU CI still requires its PR label or a manual run. |

CI跳过文档只推和PR. `docs/benchmarks/`下的基准JSON仍在测试中,因为有些套房读作回归输入. 页面还重建当其源/API输入改变时;翻译当其脚本,模型要求或工作流程改变时再运行. 无论路径改变,手动运行仍然可用。

Pages builds and uploads in one job, then deploys in a dependent job after
checking the exact uploaded artifact ID. Metadata checks make up to six
attempts, five seconds apart; missing or expired artifacts fail before deployment.
