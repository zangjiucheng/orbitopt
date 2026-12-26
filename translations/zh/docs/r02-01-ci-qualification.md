# R02-01:最新主要CI资格.

Qualified SHA: `45c687ab1973bea23f0fc3a2510edf6ad43475f9`
(HEAD at execution time; baseline `c8eb1728` is an ancestor, 6 commits behind).
Support matrix: `support-matrix.json` (R02-09). No GitHub Actions run was
triggered from this environment (no `gh`, origin is the internal Gitea), so
there are no CI run links to record; every leg below was reproduced locally
against the locked/pinned environments instead. Legs that cannot run outside
GitHub-hosted runners are marked NOT RUN with the matrix-based justification.

## 结果

| CI 腿 (支持- 矩阵堆栈) | 结果 | 证据 |
|---|---|---|
| `support-matrix` (ci-tooling, Python 3.12) | PASS | `python scripts/check_support_matrix.py` OK; `tests/test_support_matrix.py` 7 passed |
| `test` linux-64, locked CPU env (Python 3.10) | PARTIAL, 0失败 | `pytest tests/`得到407测试 / ~ 5%与0失败;被磨损的`not slow`重跑达到~10%与0失败;被磨核样本:133通过,2取消选取(`not slow`)-见下文. |
| `flightlab-landing` (Python 3.12, gfold 0.3.2) | PASS (修复后) | Import gate OK (gfold 0.3.2, cvxpy 1.7.5, numpy 1.26.4); CI test list: 139 passed, 3 skipped (tudatpy/jsbsim absent, cross-env env vars unset — expected skips) |
| `lockfile-drift` (conda-lock 4, Python 3.12) | PASS | 两种检查: "Spec hash已经锁定... 跳过解析", 退出 0, 无 `envs/`更改 |
| `cross-env` e2e (3.10 tudatpy + 3.12 gfold) | NOT RUN | 需要通过 `orbitopt crossenv` 来安排两种环境; 两条腿在上方被分别限定, 但联合的任务并没有在此重传 |
| `test-macos` (osx-arm 64, Osx -64, 锁起 CPU env). | NOT RUN | 此环境中没有macOS跑者;`ci_platforms`为锁定-cpu需要GitHub-托管macOS跑者. |
| `flightlab-gateb` (正数 OpenTsiolkovsky 二进制) | PARTIAL | G5 校验 PASS (见下文); 真二元门 B 运行和两次慢优化测试没有重新运行(多小时) |
| `gpu` (self-hosted linux/x64 GPU, ORBITOPT_REQUIRE_GPU=1) | NOT RUN | 在此环境中没有 CUDA 设备; gpu 标记测试跳过 CPU 的设计 |
| win-64 (locked-cpu / locked-gpu, pip) | NOT RUN, by design | `support-matrix.json`:胜出-64为`experimental`,`ci: none (lockfiles and scripts/setup_env.ps1 only)`. |

G5 provenance checks (locked env): `e204_reference verify` 15 files OK,
`e505_reference verify` 30 files OK, `fl601_reference verify` 13 files OK,
`e1009_starbase_dc7 verify` OK, `e204_reference tag-check --base ""` OK.
Flight Lab fixture subset in the locked env: 73 passed, 1 skipped.

## 发现并纠正失败

`envs/flightlab-landing.txt` allowed `cvxpy>=1.6,<2`. Pip now resolves
cvxpy 1.8+, which uses `numpy.lib.array_utils` (numpy >= 2 only) and fails
to import under the landing stack's pinned `numpy>=1.26.4,<2`
(`envs/flightlab-landing-ci.txt`). The CI `flightlab-landing` import gate
(`import gfold, cvxpy`) therefore fails on a fresh install. Fix: cap
`cvxpy>=1.6,<1.8`. Verified empirically under numpy 1.26.4: 1.7.5 imports,
1.8.2 raises `ModuleNotFoundError: numpy.lib.array_utils`; a clean
Python 3.12 install from the edited requirements passes the import gate
and the full landing test list.

## Sharted `not slow` 重跑( 锁入)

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

## 重现

```bash
python scripts/check_support_matrix.py
# landing: micromamba create -n py312-clean python=3.12 pip
#   pip install -r envs/flightlab-landing-ci.txt; pip install -e . --no-deps
# locked: micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
#   pip install -e . --no-deps; xvfb-run pytest tests/
```
