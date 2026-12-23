# OrbitOpt 1.0 release acceptance (E33-02)

One offline gate over the claims E33-01 shipped against. Run it from
the repository root:

```sh
PYTHONPATH=src python3 -m orbitopt release-acceptance -o /tmp/release-acceptance
```

It exits 0 only when every check passes and writes
`release-acceptance.json` (digest-bound, format
`orbitopt.release-acceptance/1`) to the output directory. The same
checks run as `tests/test_e33_02_release_acceptance.py`; the full
test drives two real solver runs and takes a few minutes.

The five checks, in `orbitopt.acceptance`:

1. **Guided Workbench flow** — a bundled example goes through
   compile, confirm (human gate), solve, verify and replay on the
   offline mock provider, reaches a `VERIFIED` chip, replays `EQUAL`,
   and its scientific report carries independent guard verdicts and
   budgets.
2. **Earth-Mars workflow** — a form builds, reviews, approves and
   runs the workflow on injected candidates only (no evaluator,
   propagator or network), and the sealed bundle replays `passed`.
3. **Inconclusive verdicts** — the unverified `fc001` example reads
   `UNVERIFIED` with `not_assessed` claims in its report, and an
   `inconclusive` evidence seal verifies but blocks the
   qualification gate.
4. **Failed verdicts** — an unknown statement fails compile, a failed
   guard grade shows as `failed` in the report, and a tampered sealed
   bundle seals a `failed` verdict the gate blocks.
5. **Sealed offline replay** — a frozen Earth-Mars bundle qualifies
   in a clean copy with a verified seal, and the frozen directory is
   byte-identical afterwards. `qualification_reproduced` is reported
   honestly as `false`: replay re-derives screening and the
   independent reference, not evaluator qualification.

A check that raises is recorded as failed with the error, so one
broken workflow does not hide the others.
