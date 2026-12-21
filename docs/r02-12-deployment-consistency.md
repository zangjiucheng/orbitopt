# R02-12: deployment and documentation consistency with qualified main

Checked 2026-12-21 against the R02-01 qualified SHA
`45c687ab1973bea23f0fc3a2510edf6ad43475f9` (see
`docs/r02-01-ci-qualification.md`; the qualification commit `376174f` is its
child, so the qualified content is `45c687ab` plus that fix).

## Result: deployment is stale; documentation versions are consistent

| Check | Expected | Observed | Verdict |
|---|---|---|---|
| GitHub `main` HEAD | `45c687ab` (or a descendant) | `c8eb1728a7bc375beb0c79f21c2135594e1ab802` ("Merge envcompare-space-weather", 2026-12-03) | **FAIL** |
| Latest Pages deploy run | a run at `45c687ab` or later | run `47231286775`, "Deploy GitHub Pages", success, at `c8eb1728`, 2026-12-03T23:52:27Z | **FAIL** |
| Live site carries `45c687ab` content | `docs/quickstart.md` "Python and platform support" / `support-matrix.json` table; `docs/multibody.md` R02-03/JPL section; `docs/traceability/historical-epics.html` | all absent from `https://zangjiucheng.github.io/orbitopt/` (quickstart has only the pre-existing "Python 3.10–3.12 is supported" line; traceability page 404) | **FAIL** |
| Live site carries the qualification record | `docs/r02-01-ci-qualification.html` | 404 (expected: that page only exists from child `376174f`, so this probe alone does not date the site) | informational |
| Package version in docs | matches deployed `pyproject.toml` | `0.1.0` at `c8eb1728`, `45c687ab`, and this branch's HEAD; no hardcoded version string in `docs/` or `README.md` (runtime reads `importlib.metadata.version("orbitopt")`) | PASS |
| Python support badge / matrix | matches `support-matrix.json` | README badge `3.10 \| 3.11 \| 3.12` and `pyproject.toml` classifiers/`requires-python` agree at `45c687ab` and HEAD; `python scripts/check_support_matrix.py` passes, `tests/test_support_matrix.py` 7 passed | PASS |

So the only discrepancy is the deployment itself: the online site is built
from the R02-01 *baseline* `c8eb1728`, 6 commits behind the qualified SHA
(and 18 behind this branch's HEAD `4a09bf5`). The R02-09 support matrix,
R02-03 JPL reference, and R02-10 traceability content in the qualified tree
is not live. No documentation version string needs fixing; changing the
package version to mask the lag would create the drift this task checks for.

## Why no redeploy was performed here

`.github/workflows/pages.yml` deploys only on a push to GitHub `main`
touching `docs/**`, `src/orbitopt/**`, `scripts/generate_api_reference.py`,
or the workflow itself. This environment cannot trigger it:

- `git remote -v` points at the internal Gitea mirror, not GitHub; GitHub
  `main` is only reachable read-only (`git ls-remote https://github.com/…`
  returns `c8eb1728`).
- No `gh` CLI and no `GH_*`/`GITHUB_*` token is present, so no
  `workflow_dispatch` or push is possible from this container.
- Context Forge merges land on the Gitea epic branch
  (`615-epic-r02-review-remediation-round-2-main`), not on GitHub `main`;
  nothing in this task's tooling syncs the epic branch to GitHub.

Redeploy evidence is therefore recorded as **not yet performed**, not
claimed. The redeploy is a single human/maintainer step once the qualified
tree reaches GitHub `main` (see below).

## Redeploy procedure (once GitHub `main` is synced)

1. Push the qualified-or-later tree to GitHub `main`
   (`45c687ab` minimum; prefer the epic-branch HEAD `4a09bf5` so R02-07/R02-08
   also go live, after their own qualification).
2. Confirm a new "Deploy GitHub Pages" run appears at that SHA:
   `https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml`
   (or `gh run list --workflow=pages.yml --branch=main`).
3. Re-run the probes in the table above. Acceptance: quickstart contains
   "Python and platform support", multibody contains `external_cr3bp` /
   R02-03, `traceability/historical-epics.html` returns 200, and
   `r02-01-ci-qualification.html` returns 200.
4. Append the redeploy run ID, its SHA, and the probe results to this file.

## Reproduce the check

```bash
curl -s https://api.github.com/repos/zangjiucheng/orbitopt/commits/main | head -5
curl -s "https://api.github.com/repos/zangjiucheng/orbitopt/actions/runs?per_page=5&branch=main" \
  | python3 -c "import json,sys; [print(r['id'], r['created_at'], r['name'], r['head_sha'][:10], r['conclusion']) for r in json.load(sys.stdin)['workflow_runs']]"
curl -s https://zangjiucheng.github.io/orbitopt/quickstart.html | grep -c "Python and platform support"
python scripts/check_support_matrix.py
python -m pytest tests/test_support_matrix.py -q
git log --oneline c8eb1728..45c687a
```
