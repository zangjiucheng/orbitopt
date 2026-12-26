# R02-12:与合格主机的部署和文献一致性

Checked 2026-12-21 against the R02-01 qualified SHA
`45c687ab1973bea23f0fc3a2510edf6ad43475f9` (see
`docs/r02-01-ci-qualification.md`; the qualification commit `376174f` is its
child, so the qualified content is `45c687ab` plus that fix).

## 结果:部署停滞;文件版本一致

| 检查 | 预期 | 观察 | 判决 |
|---|---|---|---|
| GitHub `main` HEAD | `45c687ab` (或后人) | `c8eb1728a7bc375beb0c79f21c2135594e1ab802` ("Merge envcompare-space-weather", 2026-12-03) | **FAIL** |
| 最近部署的页面运行 | 在`45c687ab`或以后运行 | run `47231286775`, "Deploy GitHub Pages", success, at `c8eb1728`, 2026-12-03T23:52:27Z | **FAIL** |
| 现场播放`45c687ab`内容 | `docs/quickstart.md` "Python and platform support" / `support-matrix.json` table; `docs/multibody.md` R02-03/JPL section; `docs/traceability/historical-epics.html` | `https://zangjiucheng.github.io/orbitopt/`(快速启动仅有已存在的"Python 3.10-3.12被支持"行;可追溯性页面404. | **FAIL** |
| 现场记录 | `docs/r02-01-ci-qualification.html` | 404(预期:该页只存在于孩子`376174f`),因此仅此探测器不与站点日期相接. | 资料 |
| 文件软件包版本 | 匹配已部署的 `pyproject.toml` | `0.1.0` 在`c8eb1728`,`45c687ab`,而这个分支的HEAD;`docs/`或`README.md`没有硬编码的版本字符串(运行时间为`importlib.metadata.version("orbitopt")`) . | PASS |
| Python支持徽章/矩阵 | 匹配 `support-matrix.json` | README badge `3.10 \| 3.11 \| 3.12` and `pyproject.toml` classifiers/`requires-python` agree at `45c687ab` and HEAD; `python scripts/check_support_matrix.py` passes, `tests/test_support_matrix.py` 7 passed | PASS |

So the only discrepancy is the deployment itself: the online site is built
from the R02-01 *baseline* `c8eb1728`, 6 commits behind the qualified SHA
(and 18 behind this branch's HEAD `4a09bf5`). The R02-09 support matrix,
R02-03 JPL reference, and R02-10 traceability content in the qualified tree
is not live. No documentation version string needs fixing; changing the
package version to mask the lag would create the drift this task checks for.

## 为什么这里没有进行重新部署

`.github/workflows/pages.yml` deploys only on a push to GitHub `main`
touching `docs/**`, `src/orbitopt/**`, `scripts/generate_api_reference.py`,
or the workflow itself. This environment cannot trigger it:

- `git remote -v`指向内基特亚镜,而非GitHub;GitHub.
  `main`只可读取(`git ls-remote https://github.com/…`)
  返回 `c8eb1728`。
- No `gh` CLI and no `GH_*`/`GITHUB_*` token is present, so no
  `workflow_dispatch`或从这个容器可以推出.
- 背景 Forge 合并了吉特亚史诗分支的土地
  (`615-epic-r02-review-remediation-round-2-main`),不在GitHub `main`上;
  此任务的工具设置中, 没有任何内容将史诗分支同步到 GitHub 。

Redeploy evidence is therefore recorded as **not yet performed**, not
claimed. The redeploy is a single human/maintainer step once the qualified
tree reaches GitHub `main` (see below).

## 重新部署程序(GitHub `main`被同步)

1. Push the qualified-or-later tree to GitHub `main`
   (`45c687ab` minimum; prefer the epic-branch HEAD `4a09bf5` so R02-07/R02-08
   此外,在取得自己的资格后,还进行现场直播。
2. Confirm a new "Deploy GitHub Pages" run appears at that SHA:
   `https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml`
   (或`gh run list --workflow=pages.yml --branch=main`.
3. 重新运行上表中的探测器. 接受:快速启动包含
   "Python和平台支持",多体包含`external_cr3bp` /
   R02-03,`traceability/historical-epics.html`返回200,并
   `r02-01-ci-qualification.html`返回200.
4. 附加调用运行 ID,它的SHA,以及探测结果到此文件.

## 重写支票

```bash
curl -s https://api.github.com/repos/zangjiucheng/orbitopt/commits/main | head -5
curl -s "https://api.github.com/repos/zangjiucheng/orbitopt/actions/runs?per_page=5&branch=main" \
  | python3 -c "import json,sys; [print(r['id'], r['created_at'], r['name'], r['head_sha'][:10], r['conclusion']) for r in json.load(sys.stdin)['workflow_runs']]"
curl -s https://zangjiucheng.github.io/orbitopt/quickstart.html | grep -c "Python and platform support"
python scripts/check_support_matrix.py
python -m pytest tests/test_support_matrix.py -q
git log --oneline c8eb1728..45c687a
```
