# E10-05恢复规划器强力优化(DC7).

JSON(`provenance`,`seed_manifest`. 为什么每个样板的重新规划得分3 /36 固定的剧本得分11 /36 ,而一个场景-暴走的被规划的剧本能战胜两者? 在密封的DC7被扣留。

## 1. 裁判

| 手臂 | 着陆 | CI95组 | 威尔逊·CI95 |
|---|---|---|---|
| `fixed` | 11/36 | [0.25, 0.3333] | [0.18, 0.4686] |
| `replan40` | 3/36 | [0.0, 0.1667] | [0.0287, 0.2183] |
| `robust` | 11/36 | [0.25, 0.3333] | [0.18, 0.4686] |

Paired, Holm修正(3家族):

| 组合 | 不和谐 | 微调 | p (霍尔姆语) |
|---|---|---|---|
| 固定对再计划40 | 9-1 | 0.2222 | 0.064453125 |
| 固定对坚固 | 0-0 | 0.0 | 1.0 |
| 重新规划 40 vs 稳健 | 1-9 | -0.2222 | 0.064453125 |

## 2. 为何重新规划失败(诊断)

2×2 (已固定x再计划40):两者都是2,只固定9,只重新计划1,既不是24.

每只手臂的混合原因 :

- `fixed`: `CORRIDOR_MISSED` 25
- `replan40`: `CORRIDOR_MISSED` 33
- `robust`: `CORRIDOR_MISSED` 25

Budget ladder on the diagnostic subset (fixed-landed ∪ replan-landed ∪ first 6 both-failed controls, n = 18):

| 最大 _ 级 | 着陆 | 固定着陆保存 | 两人均被救出 |
|---|---|---|---|
| 10 | 2 | 1 | 1 |
| 120 | 2 | 1 | 1 |

## 3 强臂

(1+8)-ES trust-region stages, trained on seeds [401, 402] x 5 (+ nominal), 66 candidates total:

| 阶段 | 西格玛 | 候选人 | 最佳着陆(火车) | 分数 |
|---|---|---|---|---|
| 0 | 4% | 33 | 4/11 | 0.6664 |
| 1 | 10% | 33 | 4/11 | 0.6664 |

被选中的脚本 = 阶段 0 (sigma 4.0%); 训练登陆 4 / 11 ; 被搁置登陆 11 / 36 。 平局保持了现任者(较小的区域): 训练时没有地方扰动击败记录的脚本 。

Script movement from the recorded vector (robust arm, per parameter): boostback delay [s] +0.00, boostback aim past pad [km] +0.00, boostback throttle +0.00, boostback pitch [deg] +0.00, boostback yaw trim [deg] +0.00, entry trigger alt [m] +0.00, entry cutoff speed [m/s] +0.00, entry throttle +0.00

## 4. 种子显示和分裂

See `seed_manifest` in the JSON: hold-out [8, 9, 10] x 12 (the sealed DC7 grid), training [401, 402] x 5, recorded search seed 287, ES seed 41171. Training and hold-out seeds are disjoint by construction (asserted in the bench).
