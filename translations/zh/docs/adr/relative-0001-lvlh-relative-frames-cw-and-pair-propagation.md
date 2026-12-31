# ADR相對 -0001:LVLH相框,CW为只规划模型相框,非线性对接接受(E12-02).

- **Status:** Accepted
- **Date:** 2026-11-24
- **Deciders:** E12 Orbital Rendezvous & Mission Operations (Epic #389), E12-02 (#392)
- **Code:** `src/orbitopt/physics_io.py`, `src/orbitopt/relative/`
- **Evidence:** `docs/benchmarks/e12_02_cw_validity.json` (+ `.md`),
  `tests/test_e12_02_relative_dynamics.py`, `tests/test_e12_02_cw_validity.py`
- **Builds on:** `physics_io` unit/frame contract (the geocentric band
  请检查date=中的日期值 (帮助) ADR刻意不碰, `orbitopt.core`常数集

## A. 背景和问题

`physics_io.py` rejected LVLH and VVLH as "a body-fixed orbital frame, not
an Earth-centred one" — correct as long as every interface was heliocentric
or geocentric. E12 rendezvous work needs the opposite: relative states
chief-centred in a frame that *rotates with the chief*. The risk is not
adding the frame, it is what an eager generalisation erodes: the geocentric
band checks are this project's unit-system tripwire, and CW — the obvious
fast model — is exactly the kind of model that gets silently used where it
does not apply.

## 决定

1. **LVLH / RTN作为新`"orbital"`家族加入帧登记.**,不是作为
   惯性/旋转分化的变异:x射线出(R),y
   along-track (T), z orbit-normal (N); RTN ≡ LVLH; VVLH stays a rejected
   以提示方式拼写。 `check_frame_family`再学出一门家庭标签;
   `EARTH_CENTRED_METRES`光谱,它的波段和每个现有的地心
   检查是字节相同的。 `RELATIVE_STATE`(以主为中心,
   0-月球距离)和`RELATIVE_PAIR`(两个绝对态,GCRS)
   或 EME2000-J2需要赤道相框) 骑同.
   `PhysicsIOSpec`机器和其他所有机器一样.
2. **`orbitopt.relative` is numpy-only and three modules**: `frames`
   (dcm-based ECI ↔ LVLH with the ω×ρ̇ velocity rule, round-trip exact to
   64),`cw`(已分批的封闭式状态过渡),`propagation`
   (`propagate_pair`:非线性双航天器双体+可选J2;
   固定步骤 RK4 在堆叠的 12-状态上,以首席为中心 LVLH输出.
3. **CW is a planning model, and the boundary is measured, not asserted.**
   配套基准扫射10米.100公里,持续时间可达:
   5轨道,主偏心0.0.2,有和无J2. 结果:
   线性化错误随着分离而四倍增长——绝对
   error ∝ ρ², ≈ 10⁻⁴·ρ² per orbit: 0.01 m at 10 m, 1.05 m at 100 m,
   105 m at 1 km, so the *relative* error is ~1 % per orbit only at
   ρ ≈ 100 m and scales with ρ (no "1 % at any scale") — grows ~t²,
   and is dwarfed by any chief eccentricity ≥ 0.01
   (129 % of a 100 m separation at one orbit). The envelope gate
   (`test_e12_02_cw_validity.py`) 标出索赔: 通知长,1公里,
   1轨道,误差 < 25% 分离——验收运行
   `propagate_pair`.

## 后果

- `"orbital"`框架的以酋长为中心的国家,像任何其他国家一样验证
  光谱状态,所以每个现有的边界(光谱检查-加高)都有;但是,
  相对的波段检查*离职*, 和一个分离的跨越
  带表示单位系统出错,而不是相去甚远的对-对光谱
  仍然检查两个绝对状态 与完整的地心带。
- CW输出被刻意检查为**没有**波段(CW漂移已经).
  (b) 将实际错误隐藏在那里);
  宣传员的绝对状态为*为:*.
- 超过近圆形的酋长或视野的任何东西都会穿过信封(J2)
  许多轨道上的平地漂移,偏心的CW,Hill/LP)已超出范围.
  对于这一层,需要自己以同样的基准承认
  纪律。
