# E11-05 — Starbase aero model qualification (task #312)

Epic # 307,基地承诺`add2cae`. E5-08记录了12.80%星基级-1碎片撞击速度与12%独立-模型波段(`docs/e5-08-new-vehicle-report.md`)相差,E10-04确认为真正的拖曳模型差异:通过被宣布为CA极地的双相碎片集成器来重放所记录的分离状态,给予+12.7%().`tests/data/mission/reference/e5-08-new-vehicle-starbase-reports/
debris-model-difference.json`) (中文(简体) ). 这项任务使助推器 的起动牵引模型 与这种差异相适应——高纯度相邻的积分加公共类数据以及记录的碎片飞行本身,包括E11-01 网格平分/部署状态——并报告差距所在。 机读为[`e11_05_starbase_aero_qualification.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e11_05_starbase_aero_qualification.json);再现为`PYTHONPATH=src python benchmarks/bench_e11_05_starbase_aero_qualification.py --out …`(5 – 10 min,CPU只)并检查为`PYTHONPATH=src pytest tests/test_booster_aero_e11_05.py`.

## 合格模型

`orbitopt.flightlab.booster_aero` builds the power-off Cd(Mach) from the
repo's own semi-empirical primitives (`nose_aero`: Taylor–Maccoll wave drag,
Rayleigh pitot Cp, PG-corrected turbulent Cf, DATCOM base term): forward
nose+shoulder, wetted skin friction, base drag, a stowed-protuberance
increment, and — engines-first — a full-Newtonian aft face over
`aft_face_fraction` of the body cross-section. Three qualification sources
anchor it:

* the E11-01 `grid_fins` block of the DC8 vehicle (deployed-state Cd,
  `public_estimate`,出自:
  [e11_01_grid_fin_authority.md](e11_01_grid_fin_authority.md));
* (Starbase和DC7):a
  机内起降 Cd倒置是最强的“ 公共数据” 这个 repo
  持有;
* the DC7 booster stage's declared ballistic coefficient
  (BC = 3600 kg/m², dry 275 t, d = 9 m ⇒ implied Cd ≈ 1.20), the F9-class
  车辆表是建立在已公布的图样上。

DESIGN ASSUMPTIONS (echoed in the JSON): stowed fin t/c = 0.12 (±50 %,
linear into the stowed increment); protuberance interference K = 1.9
(1.5–2.3); aft-face opening fraction 0.85 (±10 %); flat carry-deck forward
base (errs high subsonic by ≤ ~0.05).

## A部分——组件表对已宣布的极地

Engines-first stowed build-up: 0.87 @ M0 → 0.754 @ M1 → 1.059 @ M1.1 →
1.408 @ M2 → 1.558–1.61 @ M4–M12. Against the declared DC8 booster table
(0.8 / 0.9 / 1.3 / 1.25 / 1.2 / 1.15): within the declared ±30 %
`public_estimate` band at M0–M0.8 (×1.09, ×0.88), 18–40 % **above** it at
M1.1–M8 — the declared table reads low against a blunt aft-face upper bound,
consistent with real aft cavities being partly vented (hot bleed, open
engine bays). The DC7 BC anchor (Cd ≈ 1.2) sits inside the declared band and
below the full-Newtonian build-up, the same direction. Axial, stowed: the
protuberance increment adds 0.064 to the vehicle's own power-off table
(Starbase v1 has no fins or legs: its qualified axial polar **is** the
declared one, bit-for-bit — see `axial_stacked_stowed_starbase_v1`).

## B部分——记录飞行倒置(决定性证据)

Both debris CSVs were inverted: a_drag from central-differenced recorded
ECEF velocity with the twin's own gravity (J2) + Coriolis + centrifugal
force package removed, projected on −v, divided by recorded q·S, rows with
q > 50 kPa (Mach 4.5–6 dense band). Starbase inverts to Cd_eff 0.334–0.348
against declared 0.355–0.377 (bin ratios 0.914 / 0.957 / 0.980, mean 0.960);
DC7 to 0.321–0.338 against 0.350–0.376 (mean 0.934). **The recorded flights
run 4–7 % BELOW the declared polar.** Every physically supported power-off
correction this qualification produces — protuberances (+0.064), deployed
fins (+1.3–2.3 at α = 0), blunt aft face (+) — moves the replay *further*
out of band. There is no defensible correction that closes the E10-04 gap.

## C部分——同态重放(E10-04协议,不变)

| 极点 | 双重影响 | 记录 | Δ % |
|---|---|---|---|
| 已宣布,星基(控制) | 1741.2分/秒 | 1545.0分/秒 | **+12.70** |
| qualified axial, Starbase v1 (= declared) | 1741.2分/秒 | 1545.0分/秒 | **+12.70** |
| + E11-01 已部署(约束) | 796.3分/秒 | 1545.0分/秒 | −48.5 |
| 已宣布,DC7(控制) | 1744.1分/秒 | 1587.4分/秒 | +9.87 |

The control reproduces the committed E10-04 numbers to 0.03 pt (+12.70 vs
+12.68; DC7 exact) — same separation state (raw ECI columns at t_sep, rotated
with the verified `_ecef_to_eci` convention), same recorded mass, twin's own
integrator. The fin-deployed bound shows the Cd lever is large — but points
the wrong way (v1 debris flew with no fins, and the lever only adds drag).

## D部分——栅格-指向/部署Cd状态

Stowed increment +0.064 (two-side fairing friction + frontal blockage,
K = 1.9). Deployed-minus-stowed at zero incidence, referred to the body:
+1.59 @ M0, +2.29 @ M1.0 peaking, falling to +1.29 @ M12 (E11-01
`cd_add_mach` plateau; the α > 0 flying state adds the normal-force and
induced terms on top, E11-01 Part A). At the next vehicle revision these
become the two axial polars: `ca_stacked_stowed(declared, DC8_STOWED, S)`
and that plus `fin_state_delta_cd(gf)`.

## E部分——主-模型 / 独立-模型在合格台上同步.

One module generates the table; both models consume the same numbers.
`booster_aero.interp_cd` reproduces `BoosterModel.cd()` (main model, np.interp
clamped) bit-for-bit (`interp_agreement_abs = 0.0` over 9 probes), and the
twin's `_debris_to_impact` takes the same table directly. Coasting from the
sealed E10-07 separation handoff with the qualified DC8 engines-first table:
main 1059.0 m/s vs twin 988.2 m/s — 7.17 %, inside the same 12 %
model-agreement band E10-07 uses (its own re-flight delta is 8.7 %). The
sync claim is asserted in `tests/test_booster_aero_e11_05.py` to 0.1 pt.

## 判罚 — 大门 12% 不变, 星基地保持红色

The qualified power-off model leaves the Starbase debris replay at **+12.70 %
> 12 %**, so the check stays recorded as a genuine aero model difference
(接受分支2. 新的证据将它定位: 记录的航班
倒置 *下级* 所申报的极地,所以残留不是 助推器 Cd
错误——是OpenTsiolkovsky与双子相通的空气/大气线.
在密度高的空气中, 正是E10-04放它的地方。 DC7案留在里面
乐队(+9.87%). 没有碰过密封文物:YAML是
文摘封存,合格的表格在这里作为模块生成
在下一次车辆修订时采用一个命令
(`booster_aero.cd_engines_first_table()` / `ca_stacked_stowed()` /
`fin_state_delta_cd()`,出处标记为`qualified (E11-05)`.
