# E11R-02 — where the E11-06 entry peak-q difference lives (task #415)

Epic #409. The E11-06 gate record archived the independent point-mass twin
re-flying the sealed continuous-burn script with an entry peak dynamic pressure
**+18.2 %** above the main model's, against the unchanged **12 %**
`reflight.entry_peak_q` band, so that one check is red by design while the
other eight agree (`speed +4.6 %`, `tilt 2.2°`, `peak_g 0.84 g`):
`twin.json` under
[`tests/data/mission/reference/e11-06-starbase-continuous-burn-reports/`](https://github.com/zangjiucheng/orbitopt/blob/main/tests/data/mission/reference/e11-06-starbase-continuous-burn-reports/README.md).
The archive named the candidates — atmosphere model, grid-fin drag
implementation, angle-of-attack and attitude, integration step, event
extraction — without pricing any of them. This task prices them and leaves the
tolerance alone. The machine reading is
[`e11r_02_peak_q_error_budget.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e11r_02_peak_q_error_budget.json);
reproduce with
`E11_ENGINE_STAGES=1 E11_FINS_FIXED=1 python benchmarks/bench_e11r_02_peak_q_error_budget.py --out …`
(≈1 min, CPU only, and the script refuses to run without the gate's two
environment variables) and check with
`PYTHONPATH=src pytest tests/test_e11r_02_peak_q_error_budget.py`.

## 方法

E10-07预算协议,一次一个公约改变,每行被测量的双子重飞而不是手计算,用**模型 峰值q的点数**(主峰q 100 pts)表示. 封闭是精确的建筑, 所以没有什么隐藏在剩余:

```
delta = (twin − twin-on-main-profile) + (twin-on-main-profile − main)
      =    density-profile form line  +   everything else
```

重新运行此堆上的被封候选人 复制了存档:**+17.81 %**与**+18.19 %**相比 存档(0.4 pt of 漂移,主峰135.57 kPa在此与136.67 kPa相接存档),计划可行,走廊速度241.0 m/s,倾斜11.9 °. 大门还读出红色.

## 预算

| 线条 | 点 | 改变了什么 |
|---|---|---|
| 密度图示窗体 | **+21.10** | 双回流读取主 模型 密度剖面 |
| … the 0–25 km segment alone | +20.96 | 相同的交换,仅在25公里以下 |
| ...在25公里以上 | +0.17 | 同一互换,仅在25公里以上 |
| 其他的都一样 | −3.29 | 两人共享一个配置后留下的空白 |
| … integration step 0.10 → 0.05 s | +0.53 | 双步骤减半 |
| ...J2掉下 | +0.27 | 点- 质量重力双向 |
| .地缘潜力-几何高度 | −0.34 | 双胞胎自己的US76读取时不使用层表转换 |
| ...进入窗口定义 | 0.00 | 主 模型 的自有音轨重新收录到双子窗口上 |
| 测量三角洲 | **+17.81** | (关闭错误 0,到机器精度). |

One convention swap takes the gap from 17.8 pts to 3.3 pts, and it overshoots:
the rest of the twin pulls the *other* way, so the profile line is not merely
the biggest contributor — it is larger than the discrepancy itself, and no
other single difference can be worth 18 pts. The archived candidates are
priced out by that closure: the step is 0.5 pt, gravity 0.3 pt, the height
convention 0.3 pt, and the event-extraction difference is *exactly* zero (the
main model's peak q is the same number whether it is read over its own
ignition→crossing window or over the twin's cutoff→crossing window).

Grid-fin modelling could not be dismissed the same way, because the fins carry
so much of this trajectory: the twin re-flown with its own fin force switched
off dives through the corridor at 617 m/s and its entry peak is 52 pts
*higher*. That line is therefore not a cross-model line — it is reported to
show the size of the lever. The fin candidate closes for the same reason as the
others: with only the density profile shared, everything left is 3.3 pts.

## 配置文件分割的地方

这两个执行都忠实于其已公布的来源——这是模型-*表单*的区别,而不是出错. 双胞胎结合了US76地层方程与自身地缘潜能转换(.`orbitopt.verify.
full_recovery_reflight._twin_us76`, layer continuity across the 11/20/32/47/51/
71 km bases is asserted in the E10-07 test). The main model flies the published
piecewise-exponential table (`orbitopt.entry._ATMOSPHERE`), whose base heights
below 100 km are 0, 25, 30, … km: **no base between the ground and 25 km**, so
the entire troposphere and lower stratosphere is one exponential with scale
height 7.249 km, while US76 bends at 11 and 20 km.

| 小时(公里) | 主干(公斤/立方米) | twin US76 ρ (kg/m³) | 主/双 |
|---|---|---|---|
| 0 | 1.225 | 1.225 | 1.000 |
| 5 | 0.6146 | 0.7364 | 0.835 |
| 8 | 0.4063 | 0.5258 | 0.773 |
| 11 | 0.2686 | 0.3648 | **0.736** |
| 15 | 0.1547 | 0.1948 | 0.794 |
| 20 | 0.07761 | 0.08891 | 0.873 |
| 25 | 0.03899 | 0.04008 | 0.973 |
| 40 | 0.003972 | 0.003995 | 0.994 |
| 100 | 5.297e−7 | 5.788e−7 | 0.915 |

The two profiles agree exactly at sea level, disagree by up to 26 % inside the
0–25 km segment (worst near the 11 km tropopause) and by at most 8.5 % above
it — where density no longer matters to peak q. The peak sits inside that
segment in both models: **main 9.96 km, twin 11.34 km** (the height and time of
the peak are now recorded by the twin, `entry_peak_q_height_m` /
`entry_peak_q_t_s`). So the two models are not disagreeing *at* the peak by
18 %: the twin integrates denser air over the whole descent, the air builds
faster along its path, and its peak arrives both higher up and 21 points of q
above the main model's.

## 判罚——12%不变,大门保持红色

差异是**真实 模型 - 在密度剖面上形成差异, 本地化为单 0 – 25 km 在已公布的分件- 责任表中的正 模型 飞行**,其中99为该段所承载的剖面线的%并准确关闭. 这个波段内部没有执行差异来固定,所以接受分支2适用:该差异被保留,记录,现在解释,12%的波段未受影响——拓宽它会隐藏26%的剖面差异,下一次车辆修订时的表格修订可以去除. `tests/test_e11r_02_peak_q_error_budget.py`锁定了乐队,关闭,剖面线的主导地位和活的剖面比较,所以未来对两个大气的改变模型也必须移动归属.

One real implementation difference was found while auditing the twin, and it
does **not** touch this band: the twin's thrust model reads `cmd.throttle` but
ignores `cmd.min_throttle_scale`, the 13 → 5 → 3 flag the gated main model
flies. That flag is set only by the landing law (`landing.py:1867`), i.e. after
the corridor crossing, so it cannot move the entry peak q — but it does bias the
*impact* lines of the same gate, and it is recorded in the report for the
follow-up that grades those.
