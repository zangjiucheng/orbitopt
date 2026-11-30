# Experiment Artifact Standard

A campaign artifact is the evidence a later reader re-runs a decision on, so
it has to load everywhere: the Science Workspace, an experiment database, a
parser in another language. Those all speak strict RFC 8259 JSON, which has no
`NaN` or `Infinity` — a frozen artifact carrying those bare tokens is not
invalid data, it is unreadable data. E15C-07 found exactly that in the first
frozen E15-10 campaign file: the interval of an arm that never ran, and the
difference statistics of gated tests, had been serialized as `NaN`.

The standard says how every `orbitopt.science` and benchmark campaign artifact
is written, and what an unmeasured statistic looks like instead.

## The rule

1. **Strict JSON only.** An artifact never contains `NaN`, `Infinity` or
   `-Infinity` — no serializer emits them, and the loader refuses to parse
   them.
2. **Unmeasured is `null` paired with a status.** A statistic that was not
   measured — the arm never ran, a fit failed, the quantity is undefined — is
   `null` together with an explicit status field, never `null` alone:

   | `status` | Meaning |
   |---|---|
   | `ok` | The statistic was measured; the nullable fields are numbers. |
   | `not_run` | No data to measure from; the nullable fields are `null`. |
   | `fit_failed` | A fit was attempted and failed; nullable fields are `null`. |
   | `undefined` | The quantity is not defined for this record; nullable fields are `null`. |

3. **Versioned shape.** A campaign artifact declares `schemaVersion` and is
   validated against the [Experiment Artifact
   Schema]({{ site.baseurl }}/api/schemas/experiment-artifact-1.0/) before it
   is written. The first instance covers the E15-10 campaign document, format
   `orbitopt-e15-10-campaign-1.1`.

## The serializer layer

Everything above lives in `orbitopt.science.artifact`, so no producer has to
remember it:

| Function | Behaviour |
|---|---|
| `to_strict(document)` | Deep-converts a document: non-finite floats become `None`, tuples become lists. |
| `dumps_strict(document, **kwargs)` | `to_strict`, then `json.dumps(..., allow_nan=False)` — emitting a forbidden token is impossible by construction. |
| `loads_strict(text)` | Parses strict JSON; a bare `NaN`/`Infinity` token raises `ArtifactFormatError`. |
| `ensure_strict(document)` | Refuses an in-memory document that still carries a non-finite float — a stray `NaN` at an artifact boundary is a producer bug, not something to launder into an unexplained `null`. |
| `validate_artifact(document, schema_name)` | JSON-Schema validation of the declared `schemaVersion`'s schema. |
| `write_artifact(path, document)` | Validate, `ensure_strict`, write with `dumps_strict`. |
| `read_artifact(path)` | `loads_strict` + schema validation of what was read. |

A producer marks unmeasured statistics itself, at the point where it knows
why they are missing — see `summarise()` and `compare()` in
`benchmarks/bench_e15_10_campaign.py` — and hands the document to
`write_artifact`.

## CI check

`tests/test_e15c_07_artifact_standard.py` is the enforcement line a generated
artifact cannot skip: every `benchmarks/results/**/*.json` must parse with
`loads_strict`, the campaign artifact must validate against the schema, every
`null` statistic must carry its status, and `write_artifact` must refuse both
a schema violation and a stray non-finite float.

## Migrating an old artifact

A pre-standard campaign file is migrated in place from data already in the
file — nothing is re-run:

```
PYTHONPATH=src python scripts/e15c07_migrate_campaign_artifact.py \
    benchmarks/results/e15/e15_10_campaign.json
```

A bare `NaN`/`Infinity` becomes `null` paired with a status (`not_run` when
the underlying statistic is absent, `ok` otherwise), the document declares
`schemaVersion: "1.0"`, and the result is validated and rewritten through the
standard writer. The migration is idempotent, and it aborts rather than
guessing a status for any leftover non-finite float outside the known fields.
