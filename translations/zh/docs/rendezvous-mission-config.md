# 任务组合

一个会合任务是一个YAML文件,在Schema版本`1.0`. 参考文献为`src/orbitopt/data/leo_rdv_001.yaml`;其值为任务接受数,固定在任何优化运行之前,而不是运行时发现的金枪鱼.

```bash
orbitopt rendezvous studio --config PATH -o runs/my-rendezvous   # any file this schema
```

## 任务和动态

| 键 | 含义 |
|---|---|
| `mission.id` / `title` / `kind` | 身份; `kind: rendezvous-two-impulse`. |
| `dynamics.frame` | 各州惯性框架-`GCRS`. |
| `dynamics.mu` | Earth μ. The loader demands the exact packaged value 3.9860044150×10¹⁴ m³/s²; the Lambert solver's solar-system default can never leak in. |
| `dynamics.j2` | 计划并核实模型-J2上. |

## 轨道和几何

| 键 | 含义 |
|---|---|
| `target.*` | 酋长:海拔高度,轨道倾角;RAAN;纬度论证. |
| `chaser.altitude_m` | 副高地;低于目标,所以漂移沿V-出行. |
| `chaser.initial_separation_m` | 在共享的 历元 t 0 (coplanar in v 1.)中分离. |
| `hold_point.rel_lvlh` | LVLH相抵持地;到来意味着以零相对速度在此徘徊. |

## 预算、容忍度、窗口

| 键 | 含义 |
|---|---|
| `budget.delta_v_budget_m_s` | 总QQV上限,在优化前固定. |
| `tolerances.max_position_error_m` / `max_relative_speed_m_s` | 在停放地(50 m/0.2 m/s为LEO-RDV-001.)起降门. |
| `windows.drift_max_s` | 出发口必须在一个漂移阶段内穿过。 |
| `windows.transfer_tof_min_s` / `max_s` | 飞行时间窗口,优化前固定. |
| `phasing.departure_gate_y_m` | V-出行的酒吧大门. |
| `optimizer.*` | 牛顿针对J2校正所设定的耐受/穿透上限. |

## 安全区块(可选、添加剂)

一个配置可能携带一个`safety`区块([ADR rendezvous-0002](adr/rendezvous-0002-safety-constraints-whole-trajectory.md);其存在将舟子规划器由`plan_rendezvous`改为`plan_rendezvous_safe`,其目标在限制范围内:

| 键 | 含义 |
|---|---|
| `keep_out_radius_m` | 在目标周围保持球体,检查每个样本。 |
| `cross_track_max_m` | 走廊连接在跨道出行。 |
| `cone_half_angle_deg` / `cone_range_m` | 终端圆锥禁止停靠点附近的前行. |
| `approach_speed.range_knots_m` / `cap_m_s` | 距离依赖的相对速度天花板,分片-线性. |
| `passive_contingency_s` | No-thrust coast from t0, gate and hold point must stay clear. |
| `check_sample_dt_s` | 强度检查网格; 燃烧时代总是被采样. |

## 强健运动

`src/orbitopt/data/leo_rdv_001_robustness.yaml`是`orbitopt.rendezvous.robustness`所消耗的单项运动计划(紧张武器,集束,坚守分出),它宣布[verification report](rendezvous-verification-report.md)中稳数背后的散射研究,不是任务配置.
