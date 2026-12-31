# 实验记忆

`orbitopt.agent.experiments`保存了保存的[runtime](runtime.md)运行的数据库. 它记录了每跑的配置,它的策划者和提供者,它的种子和解决步骤,最佳目标,最大的限制违反,四个验证状态,以及评价,墙钟和道具的运行成本. 数据库可以恢复,查询,缓存和比较运行. 它是一个SQLite索引,旁边有一个内容地址的JSON商店,它使用标准库,IR和运行时间. 它没有进口LLM SDK.

```python
from orbitopt.agent.experiments import ExperimentDB, compare, lookup, query, record_run, resume_plan
from orbitopt.agent.runtime import RuleBasedPlanner, save_run, solve

digest = save_run(solve(problem, planner=RuleBasedPlanner(), seed=0), "runs/a")
with ExperimentDB("experiments") as db:
    record = record_run(db, "runs/a", expected_manifest_digest=digest)
    record.status, record.objective, record.statuses
    query(db, problem_digest=problem.digest(), verified=True).to_text()
    step = record.best_step
    found = lookup(db, problem, solver_id=step.solver_id, options=step.options, seed=step.seed, x0=step.x0,
                   evaluations=step.evaluations)
    found.hit, found.evaluations          # True, 0
```

## 数据库

`ExperimentDB(root)` 打开或创建目录 `root`.

| 路径 | 内容 |
|---|---|
| `index.sqlite` | 每个记录一行,它的解题步骤和缓存密钥. |
| `artifacts/sha256/<2 hex>/<64 hex>.json` | 每一个运行文件,存储在它确切的字节的SHA-256下. |

该指数以WAL模式运行,使用30繁忙的超时. 每个写作都是一个`BEGIN IMMEDIATE`交易,所以两个同时写作的过程互相等待. 每个语句都将它的值作为参数. 排序列来自固定列表 。

`ArtifactStore.put`在其目录中将一个blob写入一个临时文件并重命名为位置. 一个读者从不看到半个blob,两个同字节的作者以一个文件结尾. `get`将它所读到的再次散去,并在字节变化时提出`ArtifactError`. 店内接收UTF-8 JSON,没有NaN或无限,只与`json.loads`相配. 它从不解析、评价或进口所储存的数据。

每个过程或线程使用一个`ExperimentDB`.

## 记录

`ExperimentRecord.to_dict()`对`agent-experiment-1.0.json`进行验证. `from_dict`先检查计划并提升`MalformedRecordError`.

| 外地 | 含义 |
|---|---|
| `run_id` | 运行的 `sha256:`摘要 `manifest.json`,值 `save_run`返回. |
| `problem_digest`, `fingerprint`, `trace_digest`, `result_digest` | 问题在于IR的文摘和硬约束指纹,痕量文摘和`result_digest`的最好结果. |
| `sealed_digest` | 封存跑道的明快文摘 (`orbitopt.optimization.run/2`. |
| `problem_id`, `family` | The family is the `family` argument, else `problem.metadata["family"]`, else the problem id. |
| `planner`, `provider`, `model` | From the trace: the planner name, and the chat provider and model behind an LLM planner (`None` for the rule-based planner and for a 1.0 trace). |
| `seed`, `steps` | 跑出种子和每个解子步骤:每个计划员决定(`iteration-0003`)和每个最终-验证候补(`verify-1-scipy.slsqp`),其解子,可选,出种子,起点和评价允许. |
| `best`, `objective`, `sense`, `max_violation` | 最佳结果的标签,它宣称的第一个目标,以及它最大的硬约束违反(0,当问题没有. |
| `statuses` | The final report's four statuses, or the best candidate's screen when no final verification ran. |
| `status`, `stop_reason`, `limits`, `usage` | 如是迹相. `usage`持有迭代,评价,活物和墙上秒. |
| `budget` | 追踪的`outcome.budget`:每个地方的限值会缩短运行时间(舞台,资源,效果,标签,备抵). 在字段存在之前存储的记录读取为空列表 。 |
| `created_at` | When the run was recorded, UTC, ISO 8601 with microseconds. |
| `orbitopt_version` | 运行运行的版本,从跟踪;`0+unknown`为1.0跟踪,没有表示. 缓存密钥使用. |
| `integrity` | `checked`(默认摄入)或`replayed`. 见下文。 |
| `files` | 每个运行文件在运行目录中按其路径运行,到存储中的其摘要. |
| `parent_id`, `resumed_from` | 与记录运行的链接, 或 `None`. |

## 记录运行

`record_run(db, run_dir, *, expected_manifest_digest=None, verify="check", tools=None, registry=None, family=None, parent_id=None, resumed_from=None)`信任`run_dir`:

1. 它读作`manifest.json`. 它的文摘是运行的ID. 与
   `expected_manifest_digest`,不同文摘被拒绝.
2. 已经记录的运行返回了它的第一个记录,没有记录。
3. 每个文件 清单名称和每个文件 封存运行,必须
   在记录的文摘上写上安全的名字和大麻 一个名字与`..`,一个
   绝对路径、回击或 `[A-Za-z0-9_.-]` 之外的任何字符
   在读完之前先把`UnsafePathError`加起来. 检查是
   运行时间的`safe_relative`,运行时间的`replay`使用.
4. `verify="check"` 默认,运行时间
   [`check_run`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#run-directories-and-replay)跑出,被钉入
   manifest bytes read in step 1. It checks the trace against its digest
   对照节省的结果,检查密封的结果是
   追踪是最佳的, 并让警卫重新等级 密封跑与
   候补人员记录的结果。 无解者出行. 任何发现在
   `CheckReport.integrity`拒绝用`RunIntegrityError`跑出. 这个
   记录的`integrity`是`checked`.
5. With `verify="replay"`, the runtime's `replay` runs instead. It does the
   与候补执行者进行相同的检查,然后重新执行记录
   建议。 任何发现和区别都会拒绝逃跑 一个伪造者
   重写任何结果 并且每份摘要都在这里失败 因为解答者
   重算结果 。 纪录的`integrity`是`replayed`.
6. 记录的号码来自 检查的追踪, 商店得到
   精确的字节 。 档案放进店里 然后
   记录在一个交易中输入索引。 两人的碰撞
   留下无参考文献的blobs,这是下一个摄入的再利用.

使用默认值来便宜记录运行. 重放一个您想要从缓存中服务的步骤的运行, 因为只有 `replayed` 记录有缓存项( 见下文) 。

一个被取消的运行像其他任何的重放,因为取消时被解除并重放的微量记录会在那里被取消. 1.0追踪没有被取消点,所以被取消的1.0运行不重复播放等:用默认的检查记录. 被墙钟所终结的跑被回放拒绝,除非重放精确地复制.

Wall-hourt 字段不是微量文摘的一部分,而回放不对它们进行比较. 没有`expected_manifest_digest`,谁可以重写目录也可以重写`usage.wall_s`.

`export_run(db, run_id, dest)`写了一张记录的跑回商店,每个文件通过它的文摘检查. `replay`再跑出`dest`.

## 缓存

一个缓存条目是产生经核实的,完全重放运行的最佳结果的一步. 一个`checked`记录没有条目: 它的密钥会说一个有这些选项的解子和这个种子产生这个结果,只有重新执行才能证明这一点. 它的钥匙是`cache_key(problem_digest, solver_id, options, seed, x0, evaluations, *, version, policy)`:

- 选项和起步点是正常的。 键已排序, `None` 值
  被丢弃,每个数字都是浮点,空绘图等于 `None`.
  IR文摘的12显著数字上的数字.
- `evaluations`是该级津贴.
- `VersionPolicy`读取轨道opt版本:`exact` (默认),`minor`
  (`major.minor`),或`any`. 记录被输入到所有三个,所以
  查找选择策略 。

`lookup(db, problem, *, solver_id, options=None, seed=0, x0=None, evaluations, version_policy=VersionPolicy.EXACT, version=None, tools=None)` 在键下行走条目,最先更新,返回一个`CacheLookup`. 只有在下列情况下才提供入境服务:

- 它的记录仍然被分析 并被核实 和`replayed`。
- 每一个被封存的档案 都会被卷进它的文摘
- 它通过记录和存储的问题来回答`problem`.
- 警卫重新对被封存的`problem`进行分级
  `verify_run`,被钉入了记录的"清单"摘要. 判决通过
  需要`constraints_satisfied`,所以目标或剩余值为无
  更长的重评价, 域漏洞或 stale 缓存失败 。

每个其它条目在`CacheLookup.ignored`中被命名为`corrupt`(丢失或已更改的文物,或不可读的记录)或`stale`(插入,但不再验证这个问题,例如因为现在一个工具回答不同了). 它再也没有归还。

击中两次 `CacheLookup.hit`是真实的,结果`Provenance.cache_key`是问题文摘,由警卫检查`stale_cache`. `CacheLookup.evaluations`总是0. 这是按照运行时间的计分器, 对于它,一个记录的缓存点击是免费的。 `recorded_evaluations`是最初运行花费的. 后卫的再分级再次评价所储存的点数,`check_evaluations`计算. 关于测试的问题,即每个检查条目一次评估,由独立柜台证实每个评估都打电话。

## 续会

`resume_plan(db, run_id)` 返回一个`ResumePlan` 有问题(从店里读出),跑出种子,它的政策,记录的建议顺序,限制,用到什么,和`remaining`,是`limits` 减去`used`,永远不低于零. `resumable`在限制,取消或失败的策划者结束跑道时是真实的. 运行时间不变 。 要抓起跑道,请使用`RecordedPlanner`在`plan.limits`,`plan.policy`和`plan.seed`下提供`plan.proposals`,再复制完成的迭代. 然后交给有剩余限度的活计师.

## 查询、比较、汇总

`query(db, *, problem_digest=None, solver_id=None, status=None, verified=None, family=None, seed=None, since=None, until=None, order_by="created_at", descending=True, limit=50, offset=0)` 返回有记录的`Page`和`total`,匹配次数. `solver_id` 匹配一个运行 解决器在任何步骤。 `seed`为跑出种子. `since`和`until`将`created_at`捆绑在一起,天真的日期是UTC. `order_by`是`ORDER_BY`(`created_at`,`objective`,`max_violation`,`evaluations`,`wall_s`,`tokens`)之一. 缺失的值排序为最后,运行的ID会断开链接. `limit`为1至1000.

`compare(db, run_ids)`将并列运行:目标,最优目标,`gap`(在目标意义上比最优更糟糕多),`relative_gap`(`gap / max(1, |best|)`,警卫的客观尺度),评价,墙上秒,道具和四个状态. 最好的是每份问题摘要,在`constraints_satisfied`通过的跑道中。 因此,目标更好的不可行的运行将出现负差,永远不会成为最佳。

`aggregate(db)`向每个家庭提供`verified`和`unverified_best`跑的跑道数量,其余的跑道,以及中位评价,墙上秒和道具.

`Page`,`Comparison`,`Aggregate`和`ResumePlan`各有`to_dict()`(JSON-已就绪)和`to_text()`(平表).

## 移徙

`schema_version`持一整数. `MIGRATIONS[i]`从`i`到`i + 1`. 0版本开始一个新的文件,所以创建的表格是迁移0. 打开一个数据库会运行一个交易中缺失的步数,所以一个步骤会提高版本的位置。 `ExperimentDB(root, migrations=...)`是后一步的钩子. 一个数据库比代码所知道的步数更新,或者一个不是实验数据库的SQLite文件,会提高`SchemaVersionError`.

| 步骤 | 版本 | 它会做什么 |
|---|---|---|
| 0 | 1 | 创建表格。 |
| 1 | 2 | 重写 `integrity` `iterations_replayed`, 取消的运行在重放可以取消前得到, 重写为 `checked` . 这样一来,通过每个字节和再级的检查并重放其迭代,但没有结果. |

## 错误

每个出错都是`ExperimentError`,但`UnsafePathError`除外,运行时间为两个软件包定义并提升. 分会课.

| 错误 | 何时 |
|---|---|
| `RunIntegrityError` | 运行目录被更改,被伪造,不重放,或者不是运行. `problems`列出调查结果. |
| `UnsafePathError` | 文件名会留下目录 。 |
| `InvalidIdError` | id不是`sha256:`和64小写六进制数字. |
| `UnknownRunError` | 没有记录有ID,也没有链接名称没有记录运行. |
| `ArtifactError` | 一个存储的blob 丢失, 更改, 或不是 JSON 。 |
| `MalformedRecordError` | 记录不符合其计划。 |
| `SchemaVersionError` | 数据库比代码更新,或者不是一个实验数据库. |

## 计量

The rule-based planner ran each instance with seeds 0 to 4, and each run
was recorded, then looked up with its best step (a hit) and with another
seed (a miss). The table gives medians over the five seeds. It was measured
on one machine (Apple M1 Pro, macOS, Python 3.12, the `orbitopt-py312`
environment). Every run was verified, and every hit was served.

| 实例 | 运行评价 | `solve` | 仅`replay` | 点击 |  ̅ | 每一次评价 |
|---|---|---|---|---|---|---|
| cqp-worked-d 2 | 807 | 53 m | 107 m | 5.2 m | 0.14 m | 1 |
| 叶-温多尔-德 2 | 419 | 37 m | 73 m | 5.7 m | 0.17 m | 1 |
| 拉斯特里金-d 5 | 7848 | 343 m | 444 m | 7.4 m | 0.18 m | 1 |

`record_run` was timed again in each mode: five seeds, each run ingested
into a fresh database three times, 15 timings per cell, on the same
machine. The table gives the median with the range.

| 实例 | 运行评价 | `solve` | `verify="check"` | `verify="replay"` | 检查摄入量的评价 |
|---|---|---|---|---|---|
| cqp-worked-d 2 | 807 | 52 m | 8.6 (7.8到11.6). | 111 (95到115). | 3 |
| 叶-温多尔-德 2 | 419 | 35 m | 10.0 (9.1到10.4). | 75 (71到80). | 3 |
| 拉斯特里金-d 5 | 7848 | 305 m | 13.9 (13.0到16.5). | 401 (382到455). | 3 |

限制这些数字的是什么:

- 重复播放的摄入器会再次运行每个解答,然后是最终解答
  验证的副手第二次,当它重新给被封印的级别时
  运行。 它比跑步本身花费更多 并且随它而成长 它花了112,
  77和397 ms在默认更改前,在相差内相同.
- 检查摄入量并不取决于运行的评价. 它评价
  三个问题: 封口和两个候补
  点。 Rastrigin 摄入量的简介将它的一半时间用于
  `jsonschema` (追踪,问题两次,结果和记录),
  13文件用`fsync`各写给店里,
  a tenth in the guard. Rastrigin's trace has five iterations and the others
  two, which is the difference between the rows.
- 命中并不取决于跑步的大小. 上面写着四个封存的文件
  转到一个临时目录 并运行一次警卫。 资料显示大部分
  在`jsonschema`检查存储问题两次
  记录一次。 后卫对所储存的点进行了一次评价.
- 错失是问题摘要(大约为0.09 ms),以及一个索引的SQLite读取.
  在安装的版本被缓存之前, 从软件包读取
  元数据将 1.7 ms 的 1.9 ms 成本误入.
- 每个记录的查询费用是0.25 ms,几乎全部
  对从索引中读取的每个记录进行计划检查。

## 测试

`tests/test_e14_07_experiment_memory.py`通过公开的API在实际运行中驱动软件包:基于规则,记录和模拟的LLM规划者在`cqp-worked-d2`上,`lp-wyndor-d2`和`rastrigin-d5`出自E14-10目录,以及一个工具评价的问题,其工具计算每一次评价. 它包括了来回行走,一意孤行地摄取,六个被篡改的文件,一个重写清单的伪造者,一个列出运行外的文件,缓存点击,漏出,版本政策,腐败和 stale 的条目和零评价会计,取消后和评估后恢复计划,根据运行中得出的值检查缺口,0版本数据库的迁移钩子,一次创建和写入一个数据库的过程,有敌意的ID,过滤值和文件名,以及记录计划.

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_07_experiment_memory.py
```
