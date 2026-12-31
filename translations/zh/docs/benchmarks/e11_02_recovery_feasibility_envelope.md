# E11-02 — recovery feasibility envelope (task #309)

E11-02 screens the separation state against a recovery feasibility envelope (orbitopt.flightlab.recovery.feasibility) BEFORE the planner searches: one reference rollout plus an analytic fuel floor decides IN/OUT and predicts the flight reason with zero search fevals. Envelope conditions: fuel floor (rocket equation on the separation velocity), corridor reach/miss/tilt/arrival-speed, closed-loop landing forecast, entry q and g, landing propellant reserve margin — every one measured on the planner's own physics. Era note: the DC8 hold-out arms are the E10-03 era (the DC7 sealed POWERED recipe flown on the DC8 vehicle, no grid fins); the envelope that applies to DC8 as authored (E11-01 grid-fin mission) is graded in parts A/B/E.

## 1. 参考判决(A部分)

| 钻机 | 光谱 | 在信封内 | 联合国 | 预测原因 | 未筛选原因 | 匹配 |
|---|---|---|---|---|---|---|
| `dc7` | `recipe` | IN | 无 | `None` | `-` | 对 |
| `starbase` | `recipe` | IN | 无 | `None` | `-` | 对 |
| `dc8_fins` | `dc8_fins_a60` | OUT | _ 倾斜 | `CORRIDOR_MISSED` | `CORRIDOR_MISSED` | 对 |
| `dc8` | `recipe` | OUT | _预报 | `CORRIDOR_MISSED` | `CORRIDOR_MISSED` | 对 |

## 2. 边界地图(B部分)

- `dc7`:18 / 49 内部;重度场和治理地圖 在`docs/benchmarks/figures/e11_02_boundary_dc7.png`;格子 = 下程 ± 9 km x 速度 ± 60 /s 在热地接发.
- `dc8_fins`:0 / 49 内部;重度场和治理地圖 在`docs/benchmarks/figures/e11_02_boundary_dc8_fins.png`;格子 = 下程 ± 9 km x 速度 ± 60 /s 在热地接发.

## 3. E10-03搁置协议(C部分).

每个样本未经筛选(真实情况,E10-03工人逐字记录)和筛选(预测)。 A *错误拒绝*-屏幕OUT-但飞行着陆是屏幕不允许出的唯一错误.

| 手臂 | 无 | 屏幕进入( L) | 未登陆( N) | 未着陆( N) | 关闭但着陆( 假拒绝) | 协议 | 拒绝的样本代码匹配 | 事实与犯罪 |
|---|---|---|---|---|---|---|---|---|
| `dc7_pinned` | 168 | 44 | 0 | 124 | **0** | 1.0 | 124/124 | 44 / 44 (匹配) |
| `starbase_pinned` | 168 | 11 | 0 | 157 | **0** | 1.0 | 157/157 | 11 / 11 (匹配) |
| `dc8_robust` | 168 | 0 | 0 | 168 | **0** | 1.0 | 168/168 | 0 / 0 (匹配) |
| `dc8_binary` | 168 | 0 | 3 | 165 | **0** | 0.9821 | 165/165 | 0 / 0 (匹配) |

Total false rejects (screen OUT, flight landed): **0** — the screen's only unforgivable error is zero.

## 4. 双边界复制(D部分)

E10-07的独立双胞胎从同一个分离状态上从自己的大气线上,风上,和鳍模型上重放被封存的脚本;波段被校正到基线跑上,再被应用到边界对C所选.

| 运行 | 边界边 | 协议 | q (千帕) (千帕) | 负载(g) | 速度( 毫秒) | 倾斜 (deg) | 误(m) | 推进剂(吨) |
|---|---|---|---|---|---|---|---|---|
| `D|base|dc7` | — | 没有 | 147(单位:± 20%) ✗. | 7.6(单位:± 2克) | 277 (单位:± 40%) | 0.0712 (in, ±3deg) ✓ | 122 (in, ±1500m) ✓ | 166(单位:± 3%) ✗. |
| `D|base|dc8_fins` | — | 没有 | 131 (单位:± 20%) | 7.09(单位:± 2克) | 279(单位:± 40%) ✗. | 26.1 (out, ±3deg) ✓ | 823 (in, ±1500m) ✓ | 301 (单位:± 3%) |
| `D|pair|in|dc7_pinned|502|1|cal` | IN | 对 | 160 (单位:± 40%) | 7.47(单位:± 2克) | 270 (单位:± 40%) | 0.0444 (in, ±3deg) ✓ | 65.8 (in, ±1500m) ✓ | 154 (单位:± 6%) |
| `D|pair|out|dc7_pinned|501|3|cal` | OUT | 对 | 166 (单位:± 40%) | 7.32(单位:± 2克) | 256 (单位:± 40%) | 0.0326 (in, ±3deg) ✓ | 315 (in, ±1500m) ✓ | 162 (单位:± 6%) |

Baselines carry the band calibration (1.5x the measured twin-vs-planner delta, floored at the E11-01 FIN_TOL values); twin disagreement is reported, never hidden. The twin's arrival-speed channel is the known atmosphere-line quantity (E11-01 measured 24%): when that quantity alone disagrees, the boundary verdict rests on q/g/tilt/miss/prop.

## 5. 搜索预算(E部分)

| 状态 | 全面搜索:墙壁/畸形/判决 | 筛选:墙壁/畸形/原因 |
|---|---|---|
| `E|dc7|in-nominal` | 59.8 s / 132 fevals / `CORRIDOR_MISSED` | 61.0 s / 132出羽/被接受 |
| `E|dc7|out-corner` | 59.9 s / 0 fevals / `CORRIDOR_MISSED` | 1.5 s / 0 fevals / `CORRIDOR_MISSED` |
| `E|dc8_fins|out` | 40.1 s / 0 fevals / `CORRIDOR_MISSED` | 0.8 s / 0 fevals / `CORRIDOR_MISSED` |

被筛选的呼叫在OUT状态上花费了零搜索的快感并返回了预测的飞行原因;全搜索花费了预算(通过规划者自己的搜索钩计算,与默认路径相同的选项). 在推进剂地板下,规划者自己的后卫也跳过搜索,所以节省的是一站一站一站-一个廉价的参考推开,以对抗全分分级整合(40 x 在转角的细胞上)-而地板内屏幕则将整个全预算通关. DC8-时代臂的真正预算是300 +-飞行ES训练(见承诺的E10-03报告),屏幕为信封外的各州退下.
