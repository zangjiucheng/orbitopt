# E15-06多功能优化:成本意识BO对单功能BO

Case `e15.heat-1d-phase`: one heat-conduction boundary-value problem solved on 16, 64 and 512 cells (`fdm-coarse`, `fdm-mid`, `fdm-fine`), minimising `T_mid` over a window of fraction 0.25 around the canonical inputs. Both arms of a study face one budget and the same seeded LHS: the initial points at each rung are leading points of one master design, so the multi-fidelity arm's fine rows are exactly the single-fidelity arm's. The multi-fidelity arm co-krigs the ladder (linear model of coregionalisation, slopes fitted) and buys the rung whose spending lags its square-root-cost share most, scoring candidates on the top-rung posterior EI minus 1 latent std; the single-fidelity arm is the textbook baseline, top-rung EI only. Regret is the truth at each arm's top-rung observation minus the analytic optimum 331.2050; every recommendation is a simulation output at the highest rung, never a surrogate mean.

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git df58ccf, seeds [0, 1, 2, 3], 1 hyperparameter restarts, 32 candidates per step, total 279 s.

在32832 flopp _估计(8顶级评价)的预算中,平均遗憾是1.1185(多信度)与0.8763(单信度):单信度臂花费了预算更好.

### 梯子:按跑道计算的成本和出错(`e15.heat-1d-phase`,输出`T_mid`)

| 运行 | 浮点/ val | 墙壁 ms/ eval | 查询 | 错误对真理 |
|---|---|---|---|---|
| `fdm-coarse` | 136 | 0.02 | 通过 | _ 中0.0185,通量_ 左3.42 |
| `fdm-mid` | 520 | 0.06 | 通过 | _ 中0.00115,通量_ 左0.253 |
| `fdm-fine` | 4104 | 0.48 | 通过 | _ 中1.79e-05,通量_ 左0.0041 |

### 同等预算的军火(32832 flop _估计数)

| 手臂 | 种子 | 支出 | 每组评价 | 最佳观察 | 事实最多 | 对不起 |
|---|---|---|---|---|---|---|
| 单个性 | 0 | 32832 | fdm-fine=8 (中文(简体) ). | 332.1851 | 332.1851 | 0.9801 |
| 多真实性 | 0 | 32808 | fdm-mid=15;fdm-fine=5;fdm-coarse=33. | 333.6900 | 333.6901 | 2.4850 |
| 单个性 | 1 | 32832 | fdm-fine=8 (中文(简体) ). | 332.1103 | 332.1103 | 0.9053 |
| 多真实性 | 1 | 32808 | fdm-mid=15;fdm-fine=5;fdm-coarse=33. | 331.7449 | 331.7449 | 0.5399 |
| 单个性 | 2 | 32832 | fdm-fine=8 (中文(简体) ). | 332.1583 | 332.1583 | 0.9533 |
| 多真实性 | 2 | 32808 | fdm-mid=15;fdm-fine=5;fdm-coarse=33. | 331.9875 | 331.9875 | 0.7825 |
| 单个性 | 3 | 32832 | fdm-fine=8 (中文(简体) ). | 331.8716 | 331.8716 | 0.6666 |
| 多真实性 | 3 | 32808 | fdm-mid=15;fdm-fine=5;fdm-coarse=33. | 331.8716 | 331.8716 | 0.6666 |

At 32832 flops of simulation the mean regret is 1.1185 (multi-fidelity) against 0.8763 (single-fidelity): the single-fidelity arm spent the same budget better.

在61560 flopp _估计(15顶级评价)的预算中,平均遗憾是0.6463(多信度)与0.5898(单信度):单信度臂花费了预算更好.

### 梯子:按跑道计算的成本和出错(`e15.heat-1d-phase`,输出`T_mid`)

| 运行 | 浮点/ val | 墙壁 ms/ eval | 查询 | 错误对真理 |
|---|---|---|---|---|
| `fdm-coarse` | 136 | 0.04 | 通过 | _ 中0.0185,通量_ 左3.42 |
| `fdm-mid` | 520 | 0.14 | 通过 | _ 中0.00115,通量_ 左0.253 |
| `fdm-fine` | 4104 | 1.30 | 通过 | _ 中1.79e-05,通量_ 左0.0041 |

### 同等预算的军火(61560 flop _估计数)

| 手臂 | 种子 | 支出 | 每组评价 | 最佳观察 | 事实最多 | 对不起 |
|---|---|---|---|---|---|---|
| 单个性 | 0 | 61560 | fdm-fine=15 (中文(简体) ). | 331.8430 | 331.8430 | 0.6380 |
| 多真实性 | 0 | 61496 | fdm-mid=26;fdm-fine=10;fdm-coarse=51. | 331.8015 | 331.8015 | 0.5964 |
| 单个性 | 1 | 61560 | fdm-fine=15 (中文(简体) ). | 331.7734 | 331.7734 | 0.5683 |
| 多真实性 | 1 | 61496 | fdm-mid=26;fdm-fine=10;fdm-coarse=51. | 331.7449 | 331.7449 | 0.5399 |
| 单个性 | 2 | 61560 | fdm-fine=15 (中文(简体) ). | 331.9657 | 331.9657 | 0.7607 |
| 多真实性 | 2 | 61496 | fdm-mid=26;fdm-fine=10;fdm-coarse=51. | 331.9875 | 331.9875 | 0.7825 |
| 单个性 | 3 | 61560 | fdm-fine=15 (中文(简体) ). | 331.5972 | 331.5972 | 0.3922 |
| 多真实性 | 3 | 61496 | fdm-mid=26;fdm-fine=10;fdm-coarse=51. | 331.8716 | 331.8716 | 0.6666 |

At 61560 flops of simulation the mean regret is 0.6463 (multi-fidelity) against 0.5898 (single-fidelity): the single-fidelity arm spent the same budget better.
