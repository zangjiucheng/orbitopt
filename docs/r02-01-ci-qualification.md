# R02-01: latest-main CI qualification

Qualified SHA: `45c687ab1973bea23f0fc3a2510edf6ad43475f9`
(HEAD at execution time; baseline `c8eb1728` is an ancestor, 6 commits behind).
Support matrix: `support-matrix.json` (R02-09). No GitHub Actions run was
triggered from this environment (no `gh`, origin is the internal Gitea), so
there are no CI run links to record; every leg below was reproduced locally
against the locked/pinned environments instead. Legs that cannot run outside
GitHub-hosted runners are marked NOT RUN with the matrix-based justification.

## Result

| CI leg (support-matrix stack) | Result | Evidence |
|---|---|---|
| `support-matrix` (ci-tooling, Python 3.12) | PASS | `python scripts/check_support_matrix.py` OK; `tests/test_support_matrix.py` 7 passed |
| `test` linux-64, locked CPU env (Python 3.10) | PARTIAL, 0 failures | Serial `pytest tests/` reached 407 tests / ~5% with 0 failures; sharded `not slow` re-run reached ~10% on one shard with 0 failures; curated core sample: 133 passed, 2 deselected (`not slow`) — see below |
| `flightlab-landing` (Python 3.12, gfold 0.3.2) | PASS (after fix) | Import gate OK (gfold 0.3.2, cvxpy 1.7.5, numpy 1.26.4); CI test list: 139 passed, 3 skipped (tudatpy/jsbsim absent, cross-env env vars unset — expected skips) |
| `lockfile-drift` (conda-lock 4, Python 3.12) | PASS | Both checks: "Spec hash already locked ... Skipping solve", exit 0, no `envs/` changes |
| `cross-env` e2e (3.10 tudatpy + 3.12 gfold) | NOT RUN | Needs both environments orchestrated via `orbitopt crossenv`; the two legs were qualified separately above, but the joined mission was not re-flown here |
| `test-macos` (osx-arm64, osx-64, locked CPU env) | NOT RUN | No macOS runner in this environment; `ci_platforms` for locked-cpu requires GitHub-hosted macOS runners |
| `flightlab-gateb` (real OpenTsiolkovsky binary) | PARTIAL | G5 verifies PASS (see below); the real-binary Gate B run and the two slow optimization tests were not re-run (multi-hour) |
| `gpu` (self-hosted linux/x64 GPU, ORBITOPT_REQUIRE_GPU=1) | NOT RUN | No CUDA device in this environment; gpu-marked tests skip by design on CPU |
| win-64 (locked-cpu / locked-gpu, pip) | NOT RUN, by design | `support-matrix.json`: win-64 is `experimental`, `ci: none (lockfiles and scripts/setup_env.ps1 only)` |

G5 provenance checks (locked env): `e204_reference verify` 15 files OK,
`e505_reference verify` 30 files OK, `fl601_reference verify` 13 files OK,
`e1009_starbase_dc7 verify` OK, `e204_reference tag-check --base ""` OK.
Flight Lab fixture subset in the locked env: 73 passed, 1 skipped.

## Failure found and fixed

`envs/flightlab-landing.txt` allowed `cvxpy>=1.6,<2`. Pip now resolves
cvxpy 1.8+, which uses `numpy.lib.array_utils` (numpy >= 2 only) and fails
to import under the landing stack's pinned `numpy>=1.26.4,<2`
(`envs/flightlab-landing-ci.txt`). The CI `flightlab-landing` import gate
(`import gfold, cvxpy`) therefore fails on a fresh install. Fix: cap
`cvxpy>=1.6,<1.8`. Verified empirically under numpy 1.26.4: 1.7.5 imports,
1.8.2 raises `ModuleNotFoundError: numpy.lib.array_utils`; a clean
Python 3.12 install from the edited requirements passes the import gate
and the full landing test list.

## Sharded `not slow` re-run (locked env)

The serial `test` job is single-threaded and, on this shared 8-core
container (load 17–24 from other agents), did not complete in the
available window (~5% in 45 min, 0 failures; a `not slow` serial run
reached ~6% in 25 min). A 4-shard parallel attempt did not help: three
shards blocked on the micromamba process lock and one reached ~10%
with 0 failures. As a completed substitute, a curated core sample in the
locked env (support-matrix, cross-env qualification, Flight Lab contract
and reference, Kepler/Lambert, mission contract, scene cache) ran to
completion: 133 passed, 2 deselected, 61s. Slow-marked tests are
exercised by the landing, cross-env and Gate B jobs above. The full
serial `test` job therefore remains qualified only by the no-failure
prefix runs plus this sample — a residual gap recorded here, not hidden.

## Reproduce

```bash
python scripts/check_support_matrix.py
# landing: micromamba create -n py312-clean python=3.12 pip
#   pip install -r envs/flightlab-landing-ci.txt; pip install -e . --no-deps
# locked: micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
#   pip install -e . --no-deps; xvfb-run pytest tests/
```
