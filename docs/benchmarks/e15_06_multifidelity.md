# E15-06 multi-fidelity optimisation: cost-aware BO versus single-fidelity BO

Case `e15.heat-1d-phase`: one heat-conduction boundary-value problem solved on 16, 64 and 512 cells (`fdm-coarse`, `fdm-mid`, `fdm-fine`), minimising `T_mid` over a window of fraction 0.25 around the canonical inputs. Both arms of a study face one budget and the same seeded LHS: the initial points at each rung are leading points of one master design, so the multi-fidelity arm's fine rows are exactly the single-fidelity arm's. The multi-fidelity arm co-krigs the ladder (linear model of coregionalisation, slopes fitted) and buys the rung whose spending lags its square-root-cost share most, scoring candidates on the top-rung posterior EI minus 1 latent std; the single-fidelity arm is the textbook baseline, top-rung EI only. Regret is the truth at each arm's top-rung observation minus the analytic optimum 331.2050; every recommendation is a simulation output at the highest rung, never a surrogate mean.

Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git df58ccf, seeds [0, 1, 2, 3], 1 hyperparameter restarts, 32 candidates per step, total 279 s.

At a budget of 32832 flop_estimate (8 top-rung evaluations) the mean regret is 1.1185 (multi-fidelity) against 0.8763 (single-fidelity): the single-fidelity arm spent the budget better.

### Ladder: measured cost and error per rung (`e15.heat-1d-phase`, output `T_mid`)

| rung | flops / eval | wall ms / eval | reference check | error vs truth |
|---|---|---|---|---|
| `fdm-coarse` | 136 | 0.02 | pass | T_mid 0.0185, flux_left 3.42 |
| `fdm-mid` | 520 | 0.06 | pass | T_mid 0.00115, flux_left 0.253 |
| `fdm-fine` | 4104 | 0.48 | pass | T_mid 1.79e-05, flux_left 0.0041 |

### Arms at equal budget (32832 flop_estimate)

| arm | seed | spent | evaluations per rung | best observed | truth at best | regret |
|---|---|---|---|---|---|---|
| single-fidelity | 0 | 32832 | fdm-fine=8 | 332.1851 | 332.1851 | 0.9801 |
| multi-fidelity | 0 | 32808 | fdm-mid=15, fdm-fine=5, fdm-coarse=33 | 333.6900 | 333.6901 | 2.4850 |
| single-fidelity | 1 | 32832 | fdm-fine=8 | 332.1103 | 332.1103 | 0.9053 |
| multi-fidelity | 1 | 32808 | fdm-mid=15, fdm-fine=5, fdm-coarse=33 | 331.7449 | 331.7449 | 0.5399 |
| single-fidelity | 2 | 32832 | fdm-fine=8 | 332.1583 | 332.1583 | 0.9533 |
| multi-fidelity | 2 | 32808 | fdm-mid=15, fdm-fine=5, fdm-coarse=33 | 331.9875 | 331.9875 | 0.7825 |
| single-fidelity | 3 | 32832 | fdm-fine=8 | 331.8716 | 331.8716 | 0.6666 |
| multi-fidelity | 3 | 32808 | fdm-mid=15, fdm-fine=5, fdm-coarse=33 | 331.8716 | 331.8716 | 0.6666 |

At 32832 flops of simulation the mean regret is 1.1185 (multi-fidelity) against 0.8763 (single-fidelity): the single-fidelity arm spent the same budget better.

At a budget of 61560 flop_estimate (15 top-rung evaluations) the mean regret is 0.6463 (multi-fidelity) against 0.5898 (single-fidelity): the single-fidelity arm spent the budget better.

### Ladder: measured cost and error per rung (`e15.heat-1d-phase`, output `T_mid`)

| rung | flops / eval | wall ms / eval | reference check | error vs truth |
|---|---|---|---|---|
| `fdm-coarse` | 136 | 0.04 | pass | T_mid 0.0185, flux_left 3.42 |
| `fdm-mid` | 520 | 0.14 | pass | T_mid 0.00115, flux_left 0.253 |
| `fdm-fine` | 4104 | 1.30 | pass | T_mid 1.79e-05, flux_left 0.0041 |

### Arms at equal budget (61560 flop_estimate)

| arm | seed | spent | evaluations per rung | best observed | truth at best | regret |
|---|---|---|---|---|---|---|
| single-fidelity | 0 | 61560 | fdm-fine=15 | 331.8430 | 331.8430 | 0.6380 |
| multi-fidelity | 0 | 61496 | fdm-mid=26, fdm-fine=10, fdm-coarse=51 | 331.8015 | 331.8015 | 0.5964 |
| single-fidelity | 1 | 61560 | fdm-fine=15 | 331.7734 | 331.7734 | 0.5683 |
| multi-fidelity | 1 | 61496 | fdm-mid=26, fdm-fine=10, fdm-coarse=51 | 331.7449 | 331.7449 | 0.5399 |
| single-fidelity | 2 | 61560 | fdm-fine=15 | 331.9657 | 331.9657 | 0.7607 |
| multi-fidelity | 2 | 61496 | fdm-mid=26, fdm-fine=10, fdm-coarse=51 | 331.9875 | 331.9875 | 0.7825 |
| single-fidelity | 3 | 61560 | fdm-fine=15 | 331.5972 | 331.5972 | 0.3922 |
| multi-fidelity | 3 | 61496 | fdm-mid=26, fdm-fine=10, fdm-coarse=51 | 331.8716 | 331.8716 | 0.6666 |

At 61560 flops of simulation the mean regret is 0.6463 (multi-fidelity) against 0.5898 (single-fidelity): the single-fidelity arm spent the same budget better.

