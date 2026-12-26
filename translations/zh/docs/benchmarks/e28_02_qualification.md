# E28-02 被拒资格

Case `e28.orbit-j2`: the E28-01 promotion plan (48 Kepler -> 12 coarse -> 6 fine) and a fine-only control drawing the same six fine evaluations, qualified on holdout seeds [100, 101, 102, 103] (E28-01 used 0, 1) and a rung-accuracy holdout of 16 points at seed 9001, all inside the 0.25-fraction window around the canonical inputs. The thresholds below were pinned before the holdout was drawn (see `orbitopt.science.qualification.preregistered_thresholds`): per-rung error caps sized from the canonical-input errors, median spend at most 1.5x the fine-only control, and the median promotion winner miss no worse than the median fine-only winner miss.

Python 3.12.13, numpy 2.5.4, scipy 1.18.1, orbitopt from git 03732bb, total 0 s.

## 运行精度与 DOP853 真理

| 忠诚 | 无 | 最大错误 (m) | 中位错 (m) | 最大费用 | 阈值(m) | 通过 |
|---|---|---|---|---|---|---|
| `kepler-2body` | 16 | 82847.4 | 62963.3 | 40 | 200000 | 对 |
| `rk4-j2-coarse` | 16 | 3603.3 | 2442.44 | 1576 | 10000 | 对 |
| `rk4-j2-mid` | 16 | 8.82044 | 6.26399 | 6176 | 100 | 对 |
| `rk4-j2-fine` | 16 | 0.0310294 | 0.0221414 | 24576 | 1 | 对 |

## 促销与优待种子

| 种子 | 晋升失职(m) | 纯细错失( m) | 晋升支出 | 仅花费精细 | 在预算内 |
|---|---|---|---|---|---|
| 100 | 468748.9 | 269171.5 | 134608 | 109976 | 对 |
| 101 | 464877.7 | 999071.9 | 135008 | 108296 | 对 |
| 102 | 635678.5 | 2688764.8 | 132568 | 109736 | 对 |
| 103 | 406521.7 | 1312416.6 | 133128 | 107136 | 对 |

中度误差为466813.3米,而只差为1155744.2米; 中位数支出133868与109016(ratio 1.23,上限为1.50.). 准确性:PASS. 晋升:PASS. 总计:PASS.

## 负结果

- 种子 100:晋级失败,小姐 468748.9相较于精细的 269171.5相比 (用 134608相比为 109976相比).

## 域外拒绝

每个探测器在进行任何评估之前被分类;下面的每个探测器都没有花费.

- `in_domain`:`{'a_m': 7000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 5400.0}` (在合格窗口内).
- `out_of_window`: `{'a_m': 7000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 1800.0}` (t_prop: 1800.0 outside qualified window [4050.0, 6750.0]).
- `out_of_window`: `{'a_m': 7000000.0, 'e': 0.0, 'i': 0.9, 't_prop': 5400.0}` (e: 0.0 outside qualified window [0.037500000000000006, 0.0625]).
- `out_of_contract`:`{'a_m': 5000000.0, 'e': 0.05, 'i': 0.9, 't_prop': 5400.0}` (输入一_:5000000.0位于其下限6600000.0'm').

## 限制

- 仅在Canonical输入周围的0.25设计窗口内合格;在其外,输入被拒绝,而不是被推断出.
- 该参考文献为同为双体+J2方程的独立DOP853集成,而非独立的物理:协议度量光碟化和J2省略.
- Winner miss distance is dominated by design coverage (48 screened points versus 6 direct fine points), not by rung fidelity; four seeds cannot establish a promotion win.
- _估计的单位不是墙上的时间或能量。
