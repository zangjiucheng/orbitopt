# Flight Lab再生与回归 CI (FL-601)

Flight Lab跑可以归因于精确的工具链,由OpenTsiolkovsky驱动的Gate B输油管有一个数字回归基线. 本页为业务摘要;许可证在[`THIRD_PARTY.md`](https://github.com/zangjiucheng/orbitopt/blob/main/THIRD_PARTY.md).

## 被钉住的工具链

| 工具 | 键 | 何处 |
|---|---|---|
| Python / conda 堆栈 | Python 3.10, tudatpy 1.0, NumPy 1.26.4, … | `envs/{cpu,gpu}.yml` + `envs/*.conda-lock.yml` (CI活 → `lockfile-drift` 失败 spec/lock skew) |
| 天体(框架桥) | `astropy=6.1.7`,准确 | `envs/{cpu,gpu}.yml` |
| IERS 地球导向数据 | `astropy-iers-data` 从锁定文件(E8-04快照被绑),**无下载**在任何引用回归中 | `orbitopt.reference_eop`通过`scripts/{fl601,e204}_reference.py` (`_pin_earth_orientation`). |
| gfold (FL-303 登陆解析器) | `gfold==0.3.2`, exact (wheels need Python >= 3.11) | `envs/flightlab-landing.txt`; CI job `flightlab-landing` runs it on Python 3.12 via `envs/flightlab-landing-ci.txt` |
| jsbsim (E4 6-DOF spike) | `jsbsim==1.3.3`,散装 | `envs/sixdof-requirements.txt` |
| OpenTsiolkovsky (外部二进制) | v 1.0.0,每个平台SHA-256 | `scripts/fetch_opentsiolkovsky.py`( 拒绝其它字节; `--check` 验证安装的内容) |

`orbitopt.flightlab.contract.write_run`所写的每份飞行结果清单都载有`manifest.toolchain`下的所有这些内容(解释器,轨道opt,每个工具分发器的已安装版本或`"absent"`,OpenTsiolkovsky's plaed版本和实际在磁盘上找到的SHA-256). `tests/test_flightlab_contract.py`称记录完成.

### 如何查看已安装的版本(任务 # 295)

The lookup (`orbitopt.flightlab.toolchain.installed_version`, also used by the
verification-report provenance in `orbitopt.verify.report`) never imports the
tool. It asks `importlib.metadata` first; a package that answers is reported at
its recorded version. A conda build can ship no `dist-info` — `tudatpy` from the
`tudat-team` channel does not — and then `importlib.metadata` raises
`PackageNotFoundError` for a package the run demonstrably used: CI run
44140956089 sealed `tudatpy: absent` into the cross-environment envelope of the
very environment that flew the ascent. So the lookup falls back to the
environment's own `conda-meta/<name>-<version>-<build>.json`, and a tool that is
importable but recorded by neither source is reported as
`installed (version unknown)` — never `absent`, which would misdescribe the
environment.

倒计时键只在发行名上被键入,因为缺失的`dist-info`是一个频道如何构建软件包的属性,而不是一个软件包. 每个工具的结论(CI运行44401859923并在当地检查):

| 工具 | 安装路径 | `dist-info`? | 后果 |
|---|---|---|---|
| `tudatpy` | 康达, `tudat-team` | **no** | conda-meta给出了所安装的锁文件(`1.0.0` in `cpu.conda-lock.yml`;CI信封并列表携带). |
| `gfold` | 管轮 (`envs/flightlab-landing.txt`) | 对 | 首个源答案; `tests/test_flightlab_toolchain.py`指它报告一个版本,而不是 `absent` |
| `cvxpy` | 皮普 (`envs/flightlab-landing.txt`) | 对 | 以 `gfold` (未安装时跳出) |
| `jsbsim` | 活塞式轮子(`envs/sixdof-requirements.txt`) | 对 | 作为 `gfold` |
| `pygmo` / `pykep` | 针锋相对 | 是( 通过 pip 安装conda- forge 构建) | 不在`TOOL_DISTRIBUTIONS`; E2-04/E5-05所收录的剧本,其承诺的`PROVENANCE.json`携带`pygmo: 2.20.0`,所以那里没有假的`absent`. |

`pyyaml`被导入为`yaml`,因此在拨打`find_spec`前,可导入但未录入的倒数地图分布名会导入名称.

### 为什么回归从未下载 IERS 数据

The frame bridge rotates OpenTsiolkovsky's Earth-fixed states into GCRS
with astropy, which needs Earth-orientation data (UT1-UTC, polar motion).
astropy downloads the latest IERS-A table by default, and that table changes
every day as predictions become measurements: the same flight's GCRS
positions moved by tenths of a metre between days, far beyond the
micrometre tolerances (the regression's first CI run failed on 7,670
samples). `fl601_reference.py run` / `update` therefore use only the table
bundled with the pinned `astropy-iers-data`. E8-04 hardened this into the
shared mechanism in `orbitopt.reference_eop`: the reference directory
carries `earth_orientation.json` (mode `pinned-bundled`), which records
the recording stack's exact versions, the default offline table it used
(IERS-B) and the effective UT1-UTC / polar motion at the reference epoch;
every run verifies the installed stack reproduces all of it and refuses
with `ToolchainMismatch` instead of silently flying a different Earth
orientation (astropy 6 vs 8 disagree offline by ~28 m of track). E2-04
keeps its four-row snapshot in `override` mode -- one mechanism, per-mode
policy. Bumping `astropy-iers-data` in the lockfile invalidates the
snapshot; re-record with `update` (audited) and the
`[fl601-reference-update]` tag. Record it in the locked environment
(CI's), not a local one. Tolerance policy, bands and the change history
live in [reference-tolerance-audit.md](reference-tolerance-audit.md).

## CI布局 (. GitHub /活活流/ci.yml).

只使用文档的更改跳过CI;用作测试输入的基准JSON仍然被锁定. 工作分工为:


* **`test` (linux -64, 被锁入内地)**-Flight Lab单位测试运行于该站.
  仅录入的固定装置: OT适配器测试回放录出 v 1.0.0
  通过 CLI 输出, 因此这里不需要 OT 二进制( 不存在) 。
  这工作还经营着`tests/test_flightlab_reference.py`,
  篡改已承诺的回归引用。
* **`flightlab-gateb` (慢, linux -64, 有锁入)**-取取被钉.
  OpenTsiolkovsky 二进制 (SHA-256经下载验证,版本出质),
  飞出B出入口
  (`leo_two_stage`目标+`synthetic_two_stage`车,上升段-只,.
  `refly=False`,`run_recovery=False`)与正二进制并作比较.
  每个 轨迹 样本、事件和检查
  `tests/data/flightlab/reference/` 所声明的容忍度
  `tests/data/flightlab/reference/tolerances.json`. 两者也一样
  G5卫:`verify`(参考文件与出处摘要相匹配)和
  `tag-check` (任何触摸`tests/data/flightlab/reference/`需要的diff)
  `[fl601-reference-update]` 在一个承诺消息中的push/PR范围.
* **`flightlab-landing`** — Python 3.12 with gfold 0.3.2: recovery tests,
  E2-04和E5-05回放/校正后卫.
* **`cross-env`** — locked TudatPy Python 3.10 plus a Python 3.12 landing
  环境; 验证密封交换, E5-05加入任务.
* **`test-macos`** — compute tests on the locked arm64/x86_64 environments.
  Flight Lab导航测试使用抓取文件夹/设置而不是
  退出运行或用户偏好 。 没有B出入口的航班运行在macOS CI上.

## 参考数据集

```
tests/data/flightlab/reference/
  gateb-leo-two-stage/     the recorded Gate B run dir (manifest, trajectories,
                           events, verification + raw opentsiolkovsky/ outputs)
  tolerances.json          the declared per-quantity tolerances
  PROVENANCE.json          sha256 of every file above, written by the script
```

更新( 例如, 重新固定 OpenTsiolkovsky 时, 或当预定的物理改变土地 ) :

```bash
python scripts/fetch_opentsiolkovsky.py --force   # new pin already in the script
python scripts/fl601_reference.py update          # refly the run, rewrite PROVENANCE.json
git add tests/data/flightlab/reference
git commit -m "test(flightlab): re-record Gate B reference for OT vX.Y.Z [fl601-reference-update]"
```

CI拒绝了其他任何内容:手编辑的参考文件失败了`verify`(在快活中),未标记的参考修改失败了`tag-check`,一个意外的物理变化失败了数字`compare`.

## 手动 macOS- arm 64 运行

CI's Gate B 的工作是 Linux 唯一的(OT macOS 二进制被钉住并取回同样的方式,但我们保留了一条可口的CI平台). 在 OT- 接针或物理敏感变化后, 在 Apple Silicon Mac 上这样做 :

```bash
# 1. locked env (osx-arm64 section) -- see envs/README.md
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps

# 2. the pinned OT binary (macos-arm64 asset, SHA-256 verified)
python scripts/fetch_opentsiolkovsky.py          # installs + --check

# 3. the regression, exactly as CI runs it
python scripts/fl601_reference.py verify
python scripts/fl601_reference.py run --out /tmp/gateb
python scripts/fl601_reference.py compare /tmp/gateb
```

期望`compare`通过;在一个真正的三角地上,它只有在被宣布的容忍度过紧的情况下才能分出 -- -- 即`tolerances.json`更新,它通过与参考本身相同的更新标注+标记-承诺路径.

RAAN灵敏度和固定-历元优化测试与同一地心定向表下未优化插入相比. 他们同时进行下线IERS-A和IERS-B; 一个绝对的RAAN 与另一个表格记录不是他们的先知。 RAAN能耐不变.

## E2-04: the frozen dual-branch reference mission (task #257)

E2-04 tests mission integration using an **illustrative ascent fixture** and
an actual simulated booster return (kept by E5-01 as a fast-test exception --
see the E5-01 section below). `scripts/e204_reference.py` constructs
its two-sample ascent arcs from constants: separation has 35 t of booster
propellant, and insertion is prescribed at 400 km / 51.6°. Neither ascent
optimization nor continuous ascent propagation runs in this regression.

The scenario is `src/orbitopt/data/mission_two_stage_leo_recovery.yaml`.
It replays the frozen ascent, checks the separation fork and mass bookkeeping,
and flies the pinned recovery plan with gfold 0.3.2. Parking propagation is
explicitly `not_checked` and non-applicable to its full-mission gate; the
separate M-07 regression covers that leg. The shipped CI environments separate
landing and TudatPy, rather than proving these packages can never coexist.

`tests/data/mission/reference/e2-04-frozen-mission/`包含参考,容能和`PROVENANCE.json`(输入/文件散列和记录工具链). CI 工作检查来源、参考更新标记、重建输入和数字重排:

```bash
python scripts/e204_reference.py verify
python scripts/e204_reference.py run --out /tmp/e204
python scripts/e204_reference.py compare /tmp/e204
```

参考跑道瞄准了四行的`earth_orientation.json`快照来显示其帧转换,并随后还原了呼叫者的表. 这避免了Astropy 6 / 8选择不同的IERS表下线. 嵌入式数字事件数组使用所申报的容积;布尔、密钥和检查结果仍然准确。

| 终止原因 | 绝对比较预算 |
|---|---|
| 重建 上升段 位置/速度 | `1e-6 m` / `1e-6 m/s` |
| 流动位置/速度 | `0.01 m` / `1e-4 m/s` (不变) |
| 着陆启动计划燃料/持续时间 | `0.001 kg` / `0.01 s` |

The planning budgets apply only to advisory `landing_start` fields: 1 g is
50 times tighter than the solver's 0.05 kg stopping budget, and 10 ms is a
tenth of the closed-loop integrator step. See the [acceptance results](acceptance-e1-e4.md).
The portability fix preserves every recorded flight output. Its metadata-only
update used `python scripts/e204_reference.py update --tolerances-only`, which
verifies existing hashes before adding the frame snapshot and comparison
policy, while retaining the original recording toolchain.

For an independently justified reference change, use
`python scripts/e204_reference.py update`, review the resulting provenance and
numeric diff, and commit with `[e204-reference-update]`. CI's `verify` and
`tag-check` guards remain required.

## E5-01: the full mission chain flies a computed ascent (task #268)

E5-01为上升段的腿堵上E2-04的证据缺口:被包装为M-07的情景(`src/orbitopt/data/mission_two_stage_leo.yaml`; `ascent.mode:
optimize`) is flown now, and `tests/test_mission_e5_real_ascent.py` grades
WHERE the chain's evidence came from -- station times equal the engine's
event log (including solver-determined `max_q`/`impact` times the chain never
asks for), the parking handoff equals the computed track sample at the
engine's `seco` event, staging states equal flown track samples, and the raw
OpenTsiolkovsky outputs sit beside the run directory. Run it like the M-07
step (same `flightlab-gateb` job, same stack):

```bash
python scripts/fetch_opentsiolkovsky.py
pytest tests/test_mission_e5_real_ascent.py -m slow -v
```

没有tudatpy,M-05 轨道传播的腿被收录为`not_checked`(从未通过),恰好是E2-04的场景所宣布的; 快速警卫到处跑 记录的飞行合同检查不需要计算堆栈

E5-01例外,刻意地保留:E2-04被冻结的任务保留了被预设分离/SECO常数作为FAST整合测试的合成双样上升段. 假想中附加了例外,即建造者、其测试模块和`PROVENANCE.json`(`opentsiolkovsky: not used ...`),以及`tests/test_mission_e5_real_ascent.py`出行,如果出现其他消费者,或者如果假想表面会生长出一个指针来注射上升段/SECO状态.

## E5-05: the reproducible full-physical reference mission (task #272)

**Recorded:** commit `64f64a6`, from code `74f30c8`, seals the computed-ascent
RTLS mission under `tests/data/mission/reference/e5-05-reference-mission/`.
The vehicle decision is resolved: `synthetic_two_stage_rtls` preserves
stage-1 propellant and restarts its upper stage. The committed trajectory
reaches **265.5 × 278.1 km at 51.0°** from Kourou. It supersedes the blocked
400 km/CMA-ES proposal; recording now flies a fixed OT program, not a new
pygmo search. See the [vehicle decision](adr/flightlab-0008-rtls-capable-vehicle-redesign.md).

| 参考文物 | 含义 |
|---|---|
| `mission-optimized/` | 记录的历史目录名称:计算出 OT 上升段,原始后端输出,目标,恢复和合并报告. 没有证据表明这段录音是经过优化的。 |
| `mission/` | 重放基线:所记录的上升段+新模拟回收. |
| `earth_orientation.json` | 从录制数据包中取出四行IERS-A,在帧转换时放入范围. |
| `PROVENANCE.json` | 30文件散列,记录代码/工具链,情景/车辆文摘和犬科分离手接身份. |
| `tolerances.json` | 比较预算;修改预算是经过审计的参考资料更新。 |

The recovery uses the E5-05c fixed recipe (`search: keep`): IIP boostback
cutoff, throttled speed-cutoff entry, closed-loop landing forecast, 0.1 s
final integration and a 3.6 g landing-law cap. Touchdown is graded against
its 10 t reserve and speed limits. The committed single-environment report
passes applicable phases but its **physical gate remains `not_checked`**:
parking propagation was not run. No missing propagation is counted as a pass.

### 重弹

使用带有 gfold 0.3.2; 不需要 OT 可执行文件或 pygmo 的登陆堆栈进行此重放 :

```bash
python scripts/e505_reference.py verify
python scripts/e505_reference.py run --out runs/e505
python scripts/e505_reference.py compare runs/e505
```

`verify`检查承诺的散列. `run`通过消化和从它的犬类分离状态再飞回来消耗所记录的上升段;`compare`的分级输出. [computed mission guide](computed-mission.md)增加了场景导出和当地取景.

`python scripts/e505_reference.py update`用OT v 1.0.0再发布固定程序上升段与被钉住的恢复食谱, 在承诺信件中使用 `[e505-reference-update]` 。 `tag-check --base SHA`只守护此参考目录;Gate B和E2-04参考文献有自有标记. 切勿再产生结果来掩盖无法解释的漂移.

### 容忍来源

上升段重放 文摘-同. 回收带是飞行状态的`0.01 m` / `1e-4 m/s`;钟表/质量记账方式的`1e-6`. 咨询起落起落的燃料/时间诊断使用`0.001 kg`/`0.01 s`,与溶解器的趋同和整分解是正当的. 检查身份和判决都准确无误。 脚本和参考容忍文件文件每一份比较预算;[tolerance audit](reference-tolerance-audit.md)涵盖更广泛的参考政策.

### 两个环境(交叉工作)

`crossenv_e505_plan.yaml` replays the computed ascent and **runs parking
propagation** in the locked TudatPy environment. A separate Python 3.12
environment re-flies gfold recovery from the sealed handoff. Both stages
set `options.earth_orientation_snapshot` to the reference snapshot so their
GCRS/ECEF conversions use the recording table, rather than interpreter-specific
IERS defaults; each stage report records the snapshot digest. The
[one-command example](https://github.com/zangjiucheng/orbitopt/blob/main/docs/computed-mission.md#add-parking-propagation-across-environments)
supplies both interpreters; then run:

```bash
python scripts/e505_reference.py crossenv-check runs/crossenv-e505
```

The checker verifies both exchange envelopes, handoff identity, joined
physical-gate evidence and recovery numerics against the reference. Since
E5-06 it re-grades the joint full-mission gate itself from the sealed
envelopes: all five physical checks must pass, each pinned to the envelope
digest of the environment that measured it, and the joint job also runs the
negative tests (`tests/test_crossenv_qualification.py`: deleted propagation
evidence, a broken shared separation state and a fabricated landing failure
must each grade `failed` or `not_checked`). The existence of a plan or a green
single-stack recording is insufficient. E2-04 remains the fast synthetic
fixture.

## E5-07: the physics qualification reference, Starship-class (task #291)

E5-07 is a **Physics Qualification Reference**, deliberately distinct from
E5-05: E5-05 is the **Software Integration Reference** -- a synthetic
vehicle with recorded, relaxed-and-documented limits, proving the chain
works end to end, never an engineering-grade verification of a real
vehicle. E5-07 instead flies
`src/orbitopt/data/flightlab/vehicles/starship_class_public_estimate.yaml`
(Super Heavy + Ship, Block 1 figures, every parameter with a public source
or an `ASSUMPTION` tag) against
`src/orbitopt/data/flightlab/scenarios/leo_starship_class.yaml`, where the
55 kPa Max-Q cap is public and the 3.0 g structural/loads cap is an
explicit ASSUMPTION -- never relaxed: the recording peaks at 2.89 g with a
throttle schedule inside the published 40-100 % Raptor band. The recorded
flight reaches **232.5 x 292.1 km at 51.98°** from Kourou, Max-Q 37.5 kPa.
Aerodynamic uncertainty (nose tables generated with ~+/-30 % accuracy, nose
length assumed) is recorded as a **sensitivity range** in
`PROVENANCE.json`, not as widened limits.

| 参考文物 | 含义 |
|---|---|
| `mission-optimized/` | The recording: computed fixed-program OT v1.0.0 ascent (target, raw backend output, trajectories incl. the booster's ballistic arc) + joined report. No optimizer ran. |
| `mission/` | 重放同样记录的上升段的基线(`compare`的回放目标). |
| `RECOVERY_GAP.md` | 为何助推器 RTLS为**未飞行**-参见下. |
| `earth_orientation.json` | 被冻结的IERS-A快照(与E5-05同名的同名一行已定稿,同名历元. |
| `PROVENANCE.json` | 文件散列,工具链/依赖性矩阵,被冻结的输入文摘,aero +/ -30%灵敏度注释和`distinct_from`行将E5-05命名为软件集成参考. |
| `tolerances.json` | `compare` / `crossenv-check`的比较带;更改它们是一个已审计的参考更新. |

### 报告恢复差距,但没有放松

The flight target declares RTLS with soft-touchdown assumptions. The
vehicle's architecture is restart-2 with an aerodynamic entry (boostback +
landing burn, no entry burn), but the FL-302 `plan_boostback_entry` script
family accepts only entry-burn counts 1 or 2, and each needs more
ignitions than the vehicle has -- `entry_burns=0` is refused outright.
Running `entry_burns=1` would fly an engine architecture the vehicle does
not have: a relaxation dressed as a result. So `RECOVERY_GAP.md` carries
the verbatim planner rejections, the mission declares no recovery stage,
the recovery-phase checks grade `not applicable`, the physical gate caps at
`not_checked`, and **`full_mission` is not declared anywhere in the E5-07
chain** (the joint gate reports NOT-DECLARED; E5-05 remains the joint-gate
demonstration). The booster's un-flown boostback/landing budget is intact.

### 重放和交叉检查

重新播放不需要OT可执行文件——任务通过摘要消耗所记录的上升段:

```bash
python scripts/e507_reference.py verify          # committed hashes
python scripts/e507_reference.py run --out runs/e507
python scripts/e507_reference.py compare runs/e507
```

`crossenv_e507_plan.yaml`在tudatpy环境中会飞行任务腿-和**停车轨道轨道传播,**,`options.earth_orientation_snapshot`被设定为参考快照(舞台报告必须记录其摘要):

```bash
orbitopt crossenv run --plan src/orbitopt/data/crossenv_e507_plan.yaml \
  --env tudat=/path/to/tudatpy/bin/python -o runs/crossenv-e5-07
python scripts/e507_reference.py crossenv-check runs/crossenv-e5-07
```

检查器重新验证密封的信封、外国环境中的轨道传播证据,以及`tolerances.json`内部的参考物所实现的轨道。 `update`会重新发布整个链条(唯一允许移动引用的方法;与`[e507-reference-update]`一起承诺);`tag-check --base SHA`会守护那个标记.
