# E15-08 autonomous experiment selection: fixed DoE versus pure BO versus the deciding campaign

Case `e15.heat-1d-phase`: one heat-conduction boundary-value problem solved on 16, 64 and 512 cells (`fdm-coarse`, `fdm-mid`, `fdm-fine`), minimising `T_mid` over a window of fraction 0.25 around the canonical inputs. Every study gives all three arms the same seeded master LHS and the same flop budget — the shared count of top-rung evaluations times the measured top-rung cost: the fixed design evaluates its whole top-rung master, pure BO is the E15-06 single-fidelity arm (top-rung EI only), and the autonomous campaign scores every candidate at every affordable rung by (EI + 1 * sqrt(EIG)) / cost^0.5 — EI credited only where it can move the recommendation — buys the argmax with a decision record, and stops on its policy: budget, or 8 top-rung purchases without a 0.001 * data-scale improvement, or a latent posterior std under 0.02 of the data scale, or a cap of 128 steps. Regret is the analytic truth at each arm's top-rung observation minus the optimum 331.2050; the autonomous arm's real-evaluation count is what the policy let it spend, never more than the shared budget.

Python 3.12.3, numpy 2.5.5, scipy 1.18.1, orbitopt from git unknown, seeds [0, 1, 2, 3], 1 hyperparameter restarts, 32 candidates per step, 96 probe points for the information term, total 92 s.

At 8 top-rung evaluations per arm the mean regret is fixed-doe 1.9335, pure-bo 0.8763, autonomous 0.9414: the pure-bo arm recommended best. The autonomous arm actually spent 6 of the 8 real evaluations (stops are decisions), and {"budget exhausted": 4} on average.

### Arms at 8 top-rung evaluations (`e15.heat-1d-phase`, `T_mid`)

| arm | seed | real evals | flops spent | best observed | truth at best | regret | stop |
|---|---|---|---|---|---|---|---|
| fixed-doe | 0 | 8 | 32832 | 333.4768 | 333.4768 | 2.2718 | fixed design (no loop) |
| pure-bo | 0 | 8 | 32832 | 332.1851 | 332.1851 | 0.9801 | budget exhausted |
| autonomous | 0 | 6 | 32792 | 331.7142 | 331.7142 | 0.5092 | budget exhausted |
| fixed-doe | 1 | 8 | 32832 | 334.1436 | 334.1437 | 2.9386 | fixed design (no loop) |
| pure-bo | 1 | 8 | 32832 | 332.1103 | 332.1103 | 0.9053 | budget exhausted |
| autonomous | 1 | 6 | 32792 | 332.4239 | 332.4239 | 1.2189 | budget exhausted |
| fixed-doe | 2 | 8 | 32832 | 333.0621 | 333.0621 | 1.8571 | fixed design (no loop) |
| pure-bo | 2 | 8 | 32832 | 332.1583 | 332.1583 | 0.9533 | budget exhausted |
| autonomous | 2 | 6 | 32792 | 332.5759 | 332.5759 | 1.3709 | budget exhausted |
| fixed-doe | 3 | 8 | 32832 | 331.8716 | 331.8716 | 0.6666 | fixed design (no loop) |
| pure-bo | 3 | 8 | 32832 | 331.8716 | 331.8716 | 0.6666 | budget exhausted |
| autonomous | 3 | 6 | 32768 | 331.8716 | 331.8716 | 0.6666 | budget exhausted |

Mean regret: fixed-doe 1.9335, pure-bo 0.8763, autonomous 0.9414.

At 15 top-rung evaluations per arm the mean regret is fixed-doe 1.7158, pure-bo 0.5176, autonomous 0.5677: the pure-bo arm recommended best. The autonomous arm actually spent 12.75 of the 15 real evaluations (stops are decisions), and {"converged": 2, "budget exhausted": 2} on average.

### Arms at 15 top-rung evaluations (`e15.heat-1d-phase`, `T_mid`)

| arm | seed | real evals | flops spent | best observed | truth at best | regret | stop |
|---|---|---|---|---|---|---|---|
| fixed-doe | 0 | 15 | 61560 | 333.1635 | 333.1635 | 1.9585 | fixed design (no loop) |
| pure-bo | 0 | 15 | 61560 | 331.8430 | 331.8430 | 0.6380 | budget exhausted |
| autonomous | 0 | 13 | 58104 | 331.7142 | 331.7142 | 0.5092 | converged |
| fixed-doe | 1 | 15 | 61560 | 333.5923 | 333.5923 | 2.3872 | fixed design (no loop) |
| pure-bo | 1 | 15 | 61560 | 331.7734 | 331.7734 | 0.5683 | budget exhausted |
| autonomous | 1 | 13 | 61520 | 331.7734 | 331.7734 | 0.5683 | budget exhausted |
| fixed-doe | 2 | 15 | 61560 | 331.6768 | 331.6768 | 0.4717 | fixed design (no loop) |
| pure-bo | 2 | 15 | 61560 | 331.6768 | 331.6768 | 0.4717 | budget exhausted |
| autonomous | 2 | 12 | 55040 | 331.6768 | 331.6768 | 0.4717 | converged |
| fixed-doe | 3 | 15 | 61560 | 333.2506 | 333.2506 | 2.0456 | fixed design (no loop) |
| pure-bo | 3 | 15 | 61560 | 331.5972 | 331.5972 | 0.3922 | budget exhausted |
| autonomous | 3 | 13 | 61520 | 331.9265 | 331.9265 | 0.7214 | budget exhausted |

Mean regret: fixed-doe 1.7158, pure-bo 0.5176, autonomous 0.5677.

At 30 top-rung evaluations per arm the mean regret is fixed-doe 0.8802, pure-bo 0.4597, autonomous 0.4770: the pure-bo arm recommended best. The autonomous arm actually spent 20.25 of the 30 real evaluations (stops are decisions), and {"converged": 4} on average.

### Arms at 30 top-rung evaluations (`e15.heat-1d-phase`, `T_mid`)

| arm | seed | real evals | flops spent | best observed | truth at best | regret | stop |
|---|---|---|---|---|---|---|---|
| fixed-doe | 0 | 30 | 123120 | 332.0286 | 332.0286 | 0.8236 | fixed design (no loop) |
| pure-bo | 0 | 30 | 123120 | 331.7142 | 331.7142 | 0.5092 | budget exhausted |
| autonomous | 0 | 13 | 58104 | 331.7142 | 331.7142 | 0.5092 | converged |
| fixed-doe | 1 | 30 | 123120 | 331.9193 | 331.9193 | 0.7143 | fixed design (no loop) |
| pure-bo | 1 | 30 | 123120 | 331.7042 | 331.7042 | 0.4991 | budget exhausted |
| autonomous | 1 | 19 | 82728 | 331.7734 | 331.7734 | 0.5683 | converged |
| fixed-doe | 2 | 30 | 123120 | 331.6795 | 331.6795 | 0.4744 | fixed design (no loop) |
| pure-bo | 2 | 30 | 123120 | 331.6432 | 331.6432 | 0.4382 | budget exhausted |
| autonomous | 2 | 27 | 115832 | 331.6432 | 331.6432 | 0.4382 | converged |
| fixed-doe | 3 | 30 | 123120 | 332.7136 | 332.7137 | 1.5086 | fixed design (no loop) |
| pure-bo | 3 | 30 | 123120 | 331.5972 | 331.5972 | 0.3922 | budget exhausted |
| autonomous | 3 | 22 | 97392 | 331.5972 | 331.5972 | 0.3922 | converged |

Mean regret: fixed-doe 0.8802, pure-bo 0.4597, autonomous 0.4770.

