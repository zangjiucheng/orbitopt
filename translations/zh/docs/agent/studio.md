# 优化工作空间

Mission Control's **优化**工作空间在一个窗口中运行整个E14链. 你用文字描述一个问题,[compiler](compiler.md)把它变成[IR](../optimization/ir.md)问题,你检查并编辑这个问题作为数学. 然后确认并运行[runtime](runtime.md) 工作空间显示每个迭代,会合曲线和[verification guard](../optimization/verification.md)的四个状态相接. 保存的运行重放没有模型呼叫.

Open it from the **Advanced** menu (**Optimize**, or Ctrl/Cmd+2) or from the
command palette (**Optimize** or **Open project workspace**). The page is a
project workbench. The tree on the left lists the project's resources
(**Statement**, **Problem**), its stages (**Compile**, **Confirm**,
**Solve**, **Verify**), its runs and the **Library**. The centre shows the
editor of the selected node, with the stage strip above it and an output dock
below it (**Log**, **Convergence**, **Verification**). One primary button at
the top right names the next step: **Compile**, **Answer and compile**,
**Confirm and solve** or **Replay**. The chip beside it shows the latest
run's verification.

A first run takes five clicks: **Optimize**, an example on the start page,
**Compile**, **Confirm and solve** (which solves and verifies), and
**Replay**. Choose **Help › Tutorials › Optimize from Plain Language…** for
an interactive walkthrough in the app.

[![The Optimize workspace after a verified run of the bounded convex QP example](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-finished-verified.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-finished-verified.png)

## 安装和提供者

工作空间运行解析器,所以需要代理外加:

```bash
pip install -e '.[agent]'
```

没有他们 Mission Control仍然开始. 然后,优化页面只显示安装提示和缺失模块。

Open **Preferences** with Ctrl+, (Cmd+, on macOS), from the command palette
(Ctrl/Cmd+K), or with the gear at the right of the stage strip. Its
**Connection** section selects a provider shared by Optimize and Research.
The solver planner applies only to Optimize. You can also get here from
**Connections…** in Research chat or the method form.
**Offline mock** compiles bundled examples or a JSON replies file loaded with
**Load replies…** in the Statement editor. **Environment (LLM_*)** uses the same
[variables as the CLI](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/providers.md#configuration-from-the-environment).
Start with `orbitopt --env-file .env app` to load them from a file.

For **Local server**, **OpenAI-compatible** or **DeepSeek**, enter the model
ID and any required API base URL. You can also set a per-request timeout.
Keyed providers read `LLM_API_KEY` at call time. **Apply settings** saves the
connection details and planner locally without saving credentials. Changing the
connection clears the Research conversation and leaves the script and model budgets intact.

**有章可循**计划者选择没有模型呼叫的解析器. 选择 **LLM** 来使用该步骤的选定提供者 。 舞台跑道显示活跃的模型和规划师.

[![The Connection section of Preferences with local server fields and the solver planner](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-settings.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-settings.png)

## 重放一个科学案例

从寄存器检出,打开**优化**,再在树上打开**图书馆-科学研究**. 选中的大小写会自动重放 。 点击 **重播**再次运行. 选择输入和模型来检查模拟曲线,被搁置的评价,预测间隔和获取分数. 这些表格显示记录的基准分数。 代理匹配可因数字库构建而异. 如果徽章显示 **记录不同**, 请在消化线上徘徊, 查看哪些值会改变 。 案件见[Scientific experimentation](../science/index.md)和模型参考.

[![Science replay showing the conduction case, surrogate predictions and acquisition scores](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-science.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-science.png)

## 编译

在起始页上选择一个捆绑的例子,或者选择 **说说你的问题**并输入一个语句,然后按 **编译**. 声明编辑器以回合,符号和时间来显示结果.

| 结果 | 你看见的 | 下一个 |
|---|---|---|
| 获得接受 | 问题在编辑器中打开,其中列出编译器的假设. | 检查,编辑,确认. |
| 需要澄清 | 每个问题都有答案字段。 编译器的草稿在编辑器中打开,一个缺失的值显示为红色的`?`和验证错误. | 回答和再编译,或用手完成草稿. |
| 不支持 | 分类和解释。 | 重写,或用手写问题. |
| 拒绝:未经批准更改 | 授权结果。 你的问题被保持原样。 | 说你自己的话,或者保留你的版本。 |
| 编译失败, 提供者出错 | 错误 | 重新编译,或手工编辑. |

[![The clarification state: the compiler asks for the missing unit cost c](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-clarification.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-clarification.png)

`Answers:`下的提示后附有一个答案,因此它成为了主人自己的单词. 后编译可以引用它来授权更改. **手写**跳过编译器,从一变式模板开始.

## 编辑和确认

"问题"编辑器将问题归为数学:目标,限制及其名称,界限,参数和单位. 它还显示了来自`classify`的问题类,对于一个被捆绑的例子,也显示了已知的参考答案. 每个目标和制约都带有其起源,`user`或`compiler`,一个制约表明它是否被锁定. 没有数学库。 渲染器将IR表达式转换为丰富的文本(上标,`·`,`Σ`),当表达式不解析时会回落到表达式文本上.

它下面的标签按单元格编辑变量,参数,目标和约束单元格. 善良和感官是从列表中挑选出来的. 每次编辑都会运行IR验证器,`parse_problem`. 其出错以他们的JSON-指针路径列出,而违法的细胞被以消息为工具提示而被涂上. 摘要仅在问题有效时显示 。

[![An upper bound typed as text: the validator's error and no digest](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-editing-error.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-editing-error.png)

编辑到一个目标或一个约束使项目成为你的:它的出处变为`user`,一个约束变为锁定. 列列出您对被保护项的更改, 用编译器自己的 `revision_diff` 来计算 。 之后的语句更改为"**编译** stale",主按钮再读出"**编译**". 这一汇编是一份订正。 它将您当前的问题作为基础发送,编译器拒绝对您文本不授权的被锁项的任何更改 。 然后,你的版本保持不变。

**确认和解决**将问题冻结,展示其文摘并开始跑步. 只有确认的问题才能运行,**编辑**解冻. 在运行标记和芯片**暂停**之后进行编辑,直到你再次解决为止。

## 运行、 监视和取消

解析在背景线上运行,然后**校验**相继从所存储的字节中重新分级. 选择运行, 或者在树上选择 **解决** 来观看 。 每次计划员提议后, 运行编辑器和码头更新:

- **计量**显示与跑道相对抗的迭代,评价与道具
  限制。 托肯斯包括编译符号.
- **交汇曲线** 在码头的**趋同**标签中,将目标设定为累积
  评估,在可行点上排行最优。 满了
  点是警卫认为可行的点。 红色十字架是行不通的,一个
  空心圆是守卫不能分级的一分 钻石是
  交替解析器的点从最后的 验证. 最好的点是
  绿色戒指和**最佳验证** 只有在运行被证实时
  否则,它的戒指被打碎了琥珀并读作**最好,没有证实**.
- **迭代表**列出每项提案:其种类,解决者,
  评估、目标、屏幕的可行性、诊断和
  注释。 一个被拒绝的求婚是一行红色的`rejected`.

[![A run in flight: iteration 1 done, the planner thinking about iteration 2](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-running.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-running.png)

**取消** (或Ctrl+.) 设置运行时的合作取消旗. 运行时间在每次迭代前检查,所以运行在飞行后步停止. 运行像其他任何具有`cancelled`状态的运行一样被保存下来,它迄今为止的最好点被显示为未验证.

[![A cancelled run: two iterations recorded, the best point unverified](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-cancelled.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-cancelled.png)

## 作为脚本的项目

**脚本**节点将整个工程显示为一个文本:问题,它的不确定性和解析器设置. 它跟随其他编辑。 您也可以修改文本本身 。

[![The Script editor with a change from the chat that is not applied yet](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimize-script.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimize-script.png)

1. 在树上选择 **脚本**并更改文本.
2. 主按钮变为 **应用脚本**. 其他编辑器被锁定直到您申请为止
   文本或单击 **丢弃更改**。
3. 当文本有错误时,按钮被关闭,行被标记,原因是
   在文本下。 除非整个脚本有效,否则不会应用任何东西.

一个脚本是YAML:

```yaml
script: orbitopt.optimize/1

problem:
  id: suppliers
  title: Two suppliers
  variables:
  - {name: x1, lower: 0, upper: 6}
  - {name: x2, lower: 0, upper: 8}
  parameters:
  - {name: p1, value: 3.0}
  - {name: p2, value: 3.2}
  objectives:
  - {name: cost, expression: p1*x1 + p2*x2}
  constraints:
  - {name: need, expression: x1 + x2, sense: '>=', rhs: 10}

uncertainty:
  criterion: cvar
  alpha: 0.9
  parameters:
  - name: p1
    distribution: {kind: uniform, lower: 2.5, upper: 4.5}

solver:
  samples: 384
  budget: 200000
  seed: 0
```

| 节次 | 内容 |
|---|---|
| `script` | 形式 每个剧本都需要这行. |
| `problem` | [optimization IR](../optimization/ir.md)的田地. 默认的字段可能会被忽略 。 |
| `statement` | 要编译的描述,取而代之的是`problem`. 一个剧本持有其中之一。 |
| `uncertainty` | 可选的 `criterion`为`expectation`,`worst-case`,`mean-variance`,`cvar`,`chance`或`dro`. `alpha`属于`cvar`和`chance`,`risk_aversion`为`mean-variance`. 发行量为[uncertainty IR](../optimization/uncertainty.md). |
| `solver` | 不确定:`samples`,`budget`和`seed`. 无一:`planner`(`rule`或`llm`)和`seed`. |

模型 连接及其密钥是应用程序设置,从来不是脚本的一部分. 将 `'>='` 写入引文中,因为 YAML 读出一个赤色的 `>` 作为文本块的起始.

### 通过聊天修改它

聊天在剧本右边. 它需要[connected model](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/studio.md#install-and-providers); 离线模拟它关闭。 在起始页面上,**通过聊天设置**为空项目打开.

1. 输入您想要的, 例如“ 购买至少 12吨, 并防范最坏的
   10% of the prices". Press Enter.
2. 模型答案,其已更改的脚本出现在左边. 换行是
   标记。
3. 检查他们。 点击 **应用脚本**接手, 或 **丢弃更改**.

模型不能应用脚本或启动运行. 有出错的剧本可以追溯到一次. 如果它仍然有错误,它会被丢弃,聊天会说原因. 当一个号码缺失时,模型被告知要求它. 它并不总是这样做。 因此,聊天会列出您和之前的剧本都未命名的数字,这样您就可以检查它们.

每个信件都会将脚本,上次运行的结果和对话结果发送给您所连接的模型,并花去其符号. 日志显示有多少人。 **新设**清谈.

### 文件和记录

您的评论保留在文本中, 直到另一个编辑器更改工程 。 **另存为...**将文本写入他们的文件. **打开...**,或起步页上**装入问题...**从这样的文件开始一个新项目.

脚本更改为已编译出的问题会被记录为编辑,因为表格的改变,所以运行仍然从其编译记录中回放.

## 验证报告

**验证报告**下,四个状态中每个状态都有自己的行,结果和理由:解相会合,约束满足,独立核实和优化认证. 在任何候选人被评分前,所有四人都读作"`not run`",从未读作"`passed`". 该行上行命名出出源:最终验证,或运行时或没有最终验证运行时现任者屏幕. 运行状态徽章只为`verified`. `unverified_best`跑道为琥珀并读作"警卫没有通过的一个可行的点".

[![Unverified best: feasible, converged, but nothing independent could check it](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-finished-unverified.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-finished-unverified.png)

策划者永远无法改变问题. 运行时间拒绝了这样的提议,从不应用. 工作空间列出每个被拒绝的建议书及其违反代码和路径. 也比较了跑步的硬约束指纹与被确认出问题的指纹.

[![A scripted planner asks to drop a constraint and loosen a tolerance; both are refused](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-policy-violation.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-policy-violation.png)

**导出报告...**将报告写为JSON并作可读的HTML页面,具有相同的四个状态,违规情况,预算和重复情况.

## 实验和重放

运行会保存工程文件夹下的一个实验目录 `runs/`. 一个无标题的工程生活在`$ORBITOPT_OPTIMIZATION_RUNS/untitled-<stamp>`,或者在未设置变量时位于`~/orbitopt/projects/untitled-<stamp>`. 该文件夹在第一次运行时被写入 :

| 路径 | 内容 |
|---|---|
| `studio.json` | 格式 `orbitopt.studio.experiment/1` : 每一个编译回合(即时,基础问题,结果,结果摘要),您开始编辑的问题,您作为操作编辑,提供者类型和 模型 ,计划者,种子和摘要. 它没有证书。 |
| `compile.cassette.jsonl` | 每一个编译器的电话,记录。 手写的问题没有。 |
| `run/` | 运行时间的运行目录,如`save_run`所写. |

工程的`project.json`记录着每个运行都带有其显示的文摘,运行目录外,因此无论谁编辑运行,都无法也编辑它的取号. 一个运行, 优化了早期版本的标签, 保存了它们保存在 Mission Control 设置中的文摘 。

[uncertainty](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/uncertainty.md#solve-with-uncertainty-in-optimize)出问题了 省下一对强力 下面的台阶用于其他跑道.

**重播**(此跑)和**打开运行...**(任何实验或赤跑目录,包括`./runs/optimization`的一个)重放而无模型:

1. **编译**:每发从磁带上再次运行,
   `ReplayProvider`并必须给出同样的结果和结果摘要.
2. **编辑**:录制的编辑在录制的起步问题上再次运行,
   结果必须与确认的文摘和
   `run/problem.json`.
3. **运行**:运行时间的`replay`检查每一个字节并重新执行.
   记录提案。

The badge reads **EQUAL** only when no stage diverged and the run matched a
pinned digest. A run that no project pins was checked only against its own
manifest, so it reads **UNVERIFIED**. A changed result, a forged edit list or
an edited cassette reads **DIVERGED** and names the stage. The slider steps through the recorded iterations, and the curve, the
table and the statuses follow it.

[![Replay: EQUAL across compile, edits and run, stepped to iteration 1 of 2](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-replay.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/optimization-studio-replay.png)

A cancelled run records where the cancel fired (trace 1.1), so `replay`
re-executes it up to that point and reads EQUAL. A cancelled 1.0 trace has no
recorded position and reads DIVERGED, as it does in the runtime.

## 计量延迟

Measured offscreen on one machine (macOS arm64, Python 3.12, the
`orbitopt-py312` environment), from the click to the phase change, through
the real background thread. Each value is the median of five repeats, with
the range.

| 行动 | 中间 | 范围 | 何以限制 |
|---|---|---|---|
| 编译示例( mock) | 55 m | 54 to 188 ms | 编译员的支票和录音带 真正的模型会增加自身的耐久性,这并不能衡量. 缓慢的先重复加载工具注册. |
| 运行已绑定的 QP到 `verified` | 100 m | 98 to 509 ms | 最终验证的候补解析者. 缓慢的首次重复进口 切入。 |
| 重放实验 | 141 m | 139 to 149 ms | 复放行解相及相续解相. |
| 运行一个 10- D Rastrigin( 规则规划器) | 1.02 s | 1.02至1.03 s | 差异演化对IR表达的评价. |
| 当运行的第一个解答在飞行中时取消 | 132 m | 89 to 199 ms | 飞行中的剩余解(361 ms). 运行时间检查仅在迭代之间取消 。 |

While a solve runs, a 10 ms UI timer fired with a median gap of 10.4 ms,
a 95th percentile of 24 ms and a worst gap of 142 ms. The solver shares the
Python interpreter lock with the UI thread.

## 测试和截图

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m pytest -q tests/test_e14_09_studio.py tests/test_e14_09_studio_widgets.py
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python scripts/capture_optimization_studio.py --out docs/assets
```

`test_e14_09_studio.py` 覆盖介绍者没有窗口. 它检查合法和非法的过渡,编辑器及其验证,锁定项保护,澄清流程,并运行到`verified`和`unverified_best`. 它还检查取消并重放,重放时没有模型呼叫,有三种篡改,恶意的脚本策划者,提供商不携带密钥. `test_e14_09_studio_widgets.py`通过工作台的主动作和它的线程驱动上面的每一个州,与截图脚本使用的驱动程序相同.
