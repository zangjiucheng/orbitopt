# 发射场和运载火箭数据:来源、信心和限制

两个小型参考数据库:

| 文件 | 目录 | 装填器 |
|---|---|---|
| `src/orbitopt/data/launch_sites.yaml` | 平台位置、高度、地球旋转增益、牧场安全方位角走廊 | `orbitopt.launch_sites` |
| `src/orbitopt/data/launch_vehicles.yaml` | LEO / GTO / TLI能力,C3- vs-负载曲线,上级重启/海岸 | `orbitopt.launch_vehicles` |

**This is planning-level data, not authoritative data.** It is good enough
to rank trajectories and reject clearly infeasible ones. It must not be
quoted as a vehicle's or range's actual capability. For a real mission,
use the provider's current user's guide and a mission-specific performance
quote.

## 每个记录都包含着

每个数据项记录其来源。 JSON计划执行,加载者拒绝不执行的条目:

| 字段 | 网站(`sources[*]`) | (轨道入口/`c3_curve`/`upper_stage`) |
|---|---|---|
| `source` / `ref` | 所需经费 | 所需经费 |
| `provenance` | required: `official` · `public_estimate` · `derived` | required: `official` · `public_estimate` |
| `accuracy` | 说明或估计准确性 | 不变 |
| `as_of` | `YYYY[-MM[-DD]]`:文档的发布日期或网页访问日期 | 不变 |

发射场必须至少列举每个战地组(`location`,`altitude`,`azimuth_corridors`,`rotation_speed_gain`)的一个来源. 否则`load_launch_sites`会增加`ValueError`.

### 证据词汇

- **正式**:取自发射商发表的一份文件
  或机构,例如用户手册、参考指南或车辆网页。
  数字是官方的,但还是四舍五入,经常引用为
  未说明的参考轨道,可以在问题之间变化。
- **_ 估计数**:其他一切. 包括二级参考
  (Isakowitz等),公开汇编 (维基百科坐标:GCAT)
  launch log), hand-digitized plots (NASA LSP performance curves) and
  reconstructions from mission history. **These are approximations. Do not
  present them as facts.**
- **来源**:通过其他字段的轨道选择计算,例如:
  从纬度和高度计算出旋转增益。 它的信心是
  这些投入分别列出。

发射场还保留了`confidence: published | approximate`的简易场,用于其方位角走廊. `published`指走廊限制出现在已公布的文件中. `approximate`表示它们是从实际飞行的倾角被重建而来.

## 对报告的信心

使用此数据的产出报告其来源:

- `LaunchConstraints.describe()` (由
  `examples/12_launch_constrained_transfer.py`)有一个`data_sources`区块.
  它拥有总的`confidence`和每件C3后的一个记录.
  limit (the vehicle's `c3_curve`) and the DLA limit (the site's `location`
  and `azimuth_corridors`).
- `orbitopt launch-window <site> ...` (表格输出) 以 a为结尾
  网站位置及其使用的通道的"数据源"块.
  `--azimuth`的走廊取代了现场的走廊,所以它们
  未列出。 `--json`输出不变.
- 编程:`site.data_sources()`;`vehicle.data_sources()`;
  `orbitopt.data_provenance.format_data_sources(...)` /
  `data_sources_report(...)`.

如果**任意**捐助项目是估计数,则总信心为`public_estimate`. 只有在每件物品都是正式的或衍生出来的时,才使用`official`.

## 已知的限制

运载火箭

- **C3 curves are all `public_estimate`.** Falcon 9, Falcon Heavy and
  Atlas V 551由NASA发射服务方案地块手取数字
  (约 ± 10%). SLS,Vulcan和长征曲线来自演示文稿
  或任务历史(约 ± 15 – 20%). 没有使用官方的C3表.
- LEO/GTO官方数字为头号. 它们经常被四舍五入
  引自未说明的轨道(轨道倾角,高度;GTO;v)
  to GEO), and Falcon numbers assume full expendability. They are not
  提供方之间没有正常化的可比性。
- 某些TLI值是读取或接近C3曲线的估计数。
  C3 ≈ −2 km²/s². The Falcon 9 TLI value (4400 kg) is lower than its own
  曲线 (5200 kg). 两者都是估计数。
- 高级`max_restarts`/`max_coast_s`都为`public_estimate`.
  从飞行特派团,而不是从公布的资格证书中推断
  限制。 实际限制取决于任务包、推进剂起爆和
  热能受限.
- 这里没有来源说明哪个地点或发射方向是C3曲线
  坚持住 每个曲线都从原点往东
  火箭大多是苍蝇(`c3_curve.reference_site`. 对于另一个地点或
  方向 解析命令计数地球自转速度的减少多少
  并读到C3的表格,
  逃跑的燃烧。 这是一个估计,不是轨迹:它留下了转折,
  降落区和中转区
- 有效载荷适应器质量、取景限制、性能储备和
  可重复性(德龙船或RTLS)不是模拟的.

发射场

- 帕德坐标主要来自公开汇编(约100;m;
  星座基座大约为500 m,因为没有来源将其两个轨道垫相分离.
  这对旋转增益和发射窗口时间来说是足够的,但
  这不是调查等级。 每个网站都有一个参考页。
- 只有库鲁的走廊来自发射提供文件. 这个
  东边和西边的走廊属于二级
  (2004. 重建了中国遗址和拜科努尔的走廊
  飞行倾角(大约为± 5°)。 Starbase的40 – 115 °来自a.
  关于FAA's 2026星基PEIS的单次报告,而不是FAA.
  文档本身。 设定了真正的范围安全限制
  取决于车辆和降落区,不公开。
- 倾角仅指直通上升段. 狗腿动作,什么
  真实的车辆是飞行的, 不属于走廊模型。

日期

- `as_of`给出文件的发布日期,或年份为网络
  页面已访问。 提供者的网页不经通知而更改。 重新检查
  在依赖价值之前

## 更新数据

复制 YAML文件并编辑,保留 `source`, `provenance`, `accuracy`和 `as_of`每个项目. 然后装上`load_launch_sites(path)`/`load_launch_vehicles(path)`. 仅在您直接从提供者或代理文件取出时, 标出 `official` 值, 并引用该文件的问题和日期 。
