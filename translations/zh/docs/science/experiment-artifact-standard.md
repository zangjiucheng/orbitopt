# 实验工艺标准

A campaign artifact is the evidence a later reader re-runs a decision on, so
it has to load everywhere: the Science Workspace, an experiment database, a
parser in another language. Those all speak strict RFC 8259 JSON, which has no
`NaN` or `Infinity` — a frozen artifact carrying those bare tokens is not
invalid data, it is unreadable data. E15C-07 found exactly that in the first
frozen E15-10 campaign file: the interval of an arm that never ran, and the
difference statistics of gated tests, had been serialized as `NaN`.

标准写着每件`orbitopt.science`和基准运动文物的写法,

## 规则

1. **Strict JSON only.** An artifact never contains `NaN`, `Infinity` or
   `-Infinity` — 没有序列器发出它们,装货机拒绝解析
   他们。
2. **Unmeasured is `null` paired with a status.** A statistic that was not
   测量到的——手臂从未跑过,发火失败,数量未定义——是
   `null`加上一个明确的状态字段,从不单`null`:

   | `status` | 含义 |
   |---|---|
   | `ok` | 统计被测量;无效字段是数字。 |
   | `not_run` | 无数据可计量;无效字段为 `null` 。 |
   | `fit_failed` | 尝试并失败了; 无效的字段为 `null` 。 |
   | `undefined` | 此记录未定义数量; 无效字段为 `null` 。 |

3. **Versioned shape.** A campaign artifact declares `schemaVersion` and is
   [实验造型
   Schema](https://zangjiucheng.github.io/orbitopt/api/schemas/experiment-artifact-1.0/) before it
   已写入。 第一审包括E15-10竞选文件,格式
   `orbitopt-e15-10-campaign-1.1`.

## 序列器层

Everything above lives in `orbitopt.science.artifact`, so no producer has to
remember it:

| 函数 | 行为 |
|---|---|
| `to_strict(document)` | 深度转换文档:非无限浮标变为`None`,拖曳变为列表. |
| `dumps_strict(document, **kwargs)` | `to_strict`,然后`json.dumps(..., allow_nan=False)` – 建造无法排放禁物. |
| `loads_strict(text)` | JSON; 一个赤裸的`NaN`/`Infinity`令牌提高`ArtifactFormatError`. |
| `ensure_strict(document)` | 拒绝仍携带非无限浮标的内存文件——在文物边界上漂移的`NaN`是生产错误,而不是清洗成解释不明的`null`的东西. |
| `validate_artifact(document, schema_name)` | JSON- Schema验证申报的`schemaVersion`计划. |
| `write_artifact(path, document)` | Validate, `ensure_strict`, write with `dumps_strict`. |
| `read_artifact(path)` | `loads_strict`+对所读内容进行计划验证. |

A producer marks unmeasured statistics itself, at the point where it knows
why they are missing — see `summarise()` and `compare()` in
`benchmarks/bench_e15_10_campaign.py` — and hands the document to
`write_artifact`.

## CI检查

`tests/test_e15c_07_artifact_standard.py` is the enforcement line a generated
artifact cannot skip: every `benchmarks/results/**/*.json` must parse with
`loads_strict`, the campaign artifact must validate against the schema, every
`null` statistic must carry its status, and `write_artifact` must refuse both
a schema violation and a stray non-finite float.

## 移走一个古董

从文件中已经存在的数据移出一个标准前的竞选文件——没有重新运行:

```
PYTHONPATH=src python scripts/e15c07_migrate_campaign_artifact.py \
    benchmarks/results/e15/e15_10_campaign.json
```

一个赤裸的`NaN` / `Infinity` 成为`null` 与一个状态对齐(在基础统计缺失时为`not_run`,否则为`ok`),文档宣布为`schemaVersion: "1.0"`,结果通过标准写法验证和重写. 迁移是一元化的,它中止而不是猜测任何遗留的非无限漂浮在已知的域外的状况.
