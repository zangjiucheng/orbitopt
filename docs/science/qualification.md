# Qualification on holdouts

`orbitopt.science.qualification` grades the E28-01 promotion experiment on
data its seeds never touched. The gates are preregistered in
`preregistered_thresholds()` before any holdout point is drawn: a
per-rung error cap against the DOP853 truth, a median spend cap of 1.5x
the fine-only control, and a median-winner rule. The caps are sized from
the canonical-input errors (31.8 km / 2.2 km / 5 m / 2 cm), roughly an
order of magnitude above each, so a pass means a rung stayed in its known
error class across the window.

## Holdouts

Promotion is qualified on seeds 100-103 (E28-01 used 0, 1) against a
fine-only control drawing the same six fine evaluations. Rung accuracy is
measured on 16 Latin-hypercube points at seed 9001, comparing every rung
against the independent DOP853 truth. Both holdouts live inside the
0.25-fraction design window around the canonical inputs.

## Out-of-domain rejection

`classify_inputs` gates every input before any evaluation runs. Outside
the qualification window the input is `out_of_window`; outside the
contract's declared bounds it is `out_of_contract`. Rejected inputs cost
nothing and produce no observation. Qualification claims are made only
inside the window — nothing is extrapolated.

## Negative results and limits

The verdict is aggregate: losing seeds are recorded as negative results,
not dropped, and any failed gate fails the overall verdict. The measured
report is
[benchmarks/e28_02_qualification.md](../benchmarks/e28_02_qualification.md).
On those seeds the verdict passed, but seed 100 is a negative result:
promotion lost to the fine-only control there. The limits are part of the
report: the reference shares the case's equations, winner miss is
dominated by design coverage rather than rung fidelity, and four seeds
cannot establish a promotion win.
