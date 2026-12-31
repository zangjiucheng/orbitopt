# 实验活性标准

A campaign artifact is the evidence a later reader re-runs a decision on, so
it has to load everywhere: the Science Workspace, an experiment database, a
parser in another language. Those all speak strict RFC 8259 JSON, which has no
`NaN` or `Infinity` — a frozen artifact carrying those bare tokens is not
invalid data, it is unreadable data. E15C-07 found exactly that in the first
frozen E15-10 campaign file: the interval of an arm that never ran, and the
difference statistics of gated tests, had been serialized as `NaN`.

标准指出,每个`orbitopt.science`和基准运动的文物如何被写出,一个未经衡量的统计数据是什么样子。

## 规则

1. **Strict JSON only.** An artifact never contains `NaN`, `Infinity` or
   `-Infinity`-没有序列器发出它们,装入器拒绝解析
   他们。
2. **Unmeasured is `null` paired with a status.** A statistic that was not
   测量到的——手臂从未跑过,发作失败,数量未定义——是
   `null`加上一个明确的状态字段,从不单`null`:

   | `status` | 含义 |
   |---|---|
   | `ok` | 统计是测量的;无效的字段是数字。 |
   | `not_run` | 没有数据可以测量;无效字段为 `null`. |
   | `fit_failed` | 尝试并失败了 ; 无效的字段为 `null` 。 |
   | `undefined` | 此记录未定义数量; 无效字段为 `null`. |

3. **Versioned shape.** A campaign artifact declares `schemaVersion` and is
   [实验活性
   Schema](https://zangjiucheng.github.io/orbitopt/api/schemas/experiment-artifact-1.0/) before it
   已写入。 第一审包括E15-10竞选文件,格式
   `orbitopt-e15-10-campaign-1.1`.

## 序列器层

上面所有的东西都住在`orbitopt.science.artifact`,

| 函数 | 行为 |
|---|---|
| `to_strict(document)` | 深度转换文档:非无限浮点变为`None`,拖曳变为列表. |
| `dumps_strict(document, **kwargs)` | `to_strict`,然后`json.dumps(..., allow_nan=False)`-通过建造无法排放出被禁的活物. |
| `loads_strict(text)` | JSON; 一个赤裸的`NaN` / `Infinity` 使 `ArtifactFormatError`. |
| `ensure_strict(document)` | 拒绝仍携带非无限浮标的内存文件——在文物边界上行走的`NaN`是一个出厂的bug,而不是清洗成不明的`null`. |
| `validate_artifact(document, schema_name)` | JSON- Schema验证已申报的`schemaVersion`计划. |
| `write_artifact(path, document)` | 校正,`ensure_strict`,用`dumps_strict`写作. |
| `read_artifact(path)` | `loads_strict`+对所读内容进行计划验证. |

一个制作人自己标出未计量的统计数据,在它知道为什么失踪的时候——见`summarise()`和`compare()`在`benchmarks/bench_e15_10_campaign.py`,并将文件交给`write_artifact`.

## CI检查

`tests/test_e15c_07_artifact_standard.py` is the enforcement line a generated
artifact cannot skip: every `benchmarks/results/**/*.json` must parse with
`loads_strict`, the campaign artifact must validate against the schema, every
`null` statistic must carry its status, and `write_artifact` must refuse both
a schema violation and a stray non-finite float.

## 移走一个古老的文物

从文件中已存在的数据迁移到一个标准前的竞选文件——没有重新运行 :

```
PYTHONPATH=src python scripts/e15c07_migrate_campaign_artifact.py \
    benchmarks/results/e15/e15_10_campaign.json
```

一个赤裸的`NaN` / `Infinity` 成为`null` 与一个状态对齐(当基础统计缺失时为`not_run`,否则为`ok`),文档宣布为`schemaVersion: "1.0"`,结果通过标准写作机验证并重写. 迁移具有一能性,它会中止而不是猜测任何所剩无几的非无限漂浮在已知地外的地位.
