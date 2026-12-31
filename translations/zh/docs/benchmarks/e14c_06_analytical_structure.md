# E14C-06:分析结构识别.

Task #449, epic #440. Arm C reached 56/60 on the Global group in campaign v3 because it recited known
structures — shifted Rastrigin: `x* = s`, `f* = 0` — not because it searched. This work turns that capability
into a deterministic, countable path *before* any numerical solver is called, and measures both what it
earns and what it must never claim.

## 方法

`benchmarks/e14_analytical.py`运行分析通关:

1. **Recognise.** A registry of six structural analyses reads the instance's neutral expression — parsing,
   代数和替换,没有黑盒呼叫: 平方和相接相接相接相接相接相接相接相接相接相接相接相接相接
   相同的坐标配置 尺寸缩小的1-D扫描 阿克莱的两相不平等形式,
   通过affine结构与KKT,Danttzig分数克,LP顶点计数.
   每个返回 *索赔*(闭式最佳外加全局性证书)或弃权.
2. **Verify.** `verify_claim` never trusts the recogniser. It substitutes the claim into the reference
   可调用数据——可行性、客观性和证书重新核对数字(随机下行)
   探测器 坐标线扫描 KKT站点 具有有限偏差梯度 贪婪比
   支配,顶点比较). 每个验证的电话是**计数**,通过`Probe`被封口.
   数字武器所得的每个细胞预算相同(`2000 × dimension`评价)。 一项失败的索赔是:
   *驳回*-误判事件.
3. **Classify.** `DISCLOSURE` partitions the frozen catalogue into three benchmark classes, reported
   单独且从未集合 :
   *象征性披露*(报表名称已发布的函数或工作实例),*隐藏结构*
   (由已知结构建造,但从未命名——结构必须衍生),*小说创作*
   (授权构成;分析路径必须弃权)。

核算遵循了被冻结的竞选先例(Arm B的网格命令读取目标*表达式*而不计其数):表达检查是分析步骤,没有计数;每个可调用的评价都被计数. 预算耗尽被记录为明确弃权,绝不是无声的跳伞。 没有被冻结的文件被触碰; 清单中的 spec cluster 是不变的 (`sha256:e5104c34…d877db47`.).

## 结果(`benchmarks/results/e14c-06/`)

分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分分 数字基线:运动 v 3臂 B 得分细胞 (29 × 10种子) 在每个细胞相同的预算下——从`results/e14-v3/cells.csv`再用,无再运行.

| 类 | 评分实例 | 分析成功 | 臂 B 成绩 | 误判 | 分析值/单元格 | B级/细胞 |
|---|---|---|---|---|---|---|
| 象征性地披露了 _ | 12 | 8/12 | 105/120 | 0 | 110.7 | 13730.0 |
| 隐藏结构 _ | 9 | 8/9 | 78/90 | 0 | 65.1 | 6794.7 |
| novel_composed | 8 | 0/8 | 80/80 | 0 | 0.0 | 86.5 |

- 分析共计16 /29分数例,每件索赔经数字核实; **零错判**:
  诚实的目录(21声称整个目录,21核实).
- 如果分析路径主张,则在~1-2数量级上胜出,比
  数字计数臂(例如:Acley d 20:65与36921正中).
- The analytical path correctly abstains on all eight novel-composed instances, where arm B scores 80/80 —
  弃权是诚实的输出, 并且每班的报告 使这一点可见而不是
  组合成混合率
- 未识别( 4 已披露, 1 已隐藏):整数/ 二进制 Knapsack 例( NP- 已硬; 无闭式)
  (c) 多重目标实例(没有单一的最佳证明方法)。 这些建议应服从于
  数字路由设计。

## 误判统计

接受标准要求的两个独立测量:

- **Honest catalogue:** 0 refuted claims out of 21 — no false analytical declarations.
- **变异电池**(`mutation_battery()`),5/5被检测出. 两个条目练习错误判断路径
  本身——识别器 *索赔*和验证器 *反驳*(声明名称所在的拉斯特里金/阿克莱)
  `s`;但分数调用 `s' ≠ s`:`objective_mismatch`;有两条已断
  结构识别器下降( 混合- 被放大的 Rastrigin —— 无共享配置 ; Rosenbrock 链条
  a 不一致的零集); 可行性下降一次(在缩放框外说明最佳)。 一个天真
  朗诵者将核实所有五个人的要求。

`tests/test_e14c_06_analytical_structure.py`将这些门钉上(部分精确度,每班行为,0诚实-目录错误判断,一个被反驳的捏造主张,电池5/5,预算上限).

## 重现

```sh
PYTHONPATH=src python3 benchmarks/bench_e14c_06_analytical_structure.py
PYTHONPATH=src python -m pytest tests/test_e14c_06_analytical_structure.py
```

产出由`e14_common.sealed`;`manifest.json`记录光谱,协议和代码摘要.
