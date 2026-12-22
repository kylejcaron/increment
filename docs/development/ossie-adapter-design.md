# Ossie import and export for Increment Metrics

**Proposed contract, 2026-12-22.** Read metric definitions from an Apache Ossie 0.3 model into an Increment Metrics catalog, and write supported catalog metrics back to Ossie. The catalog stays the contract Increment, Terrine and the Malloy exporter use. This extends [Shared metric definitions](shared-metric-definitions-design.md).

## Scope

| What would an analyst try? | What works today? | What will this plan do? | Why, or how will we check? |
|---|---|---|---|
| Use an Ossie sum, count or ratio in an Increment experiment | Only [hand-written shared metrics](../guides/data-model.md#metrics) | Add | Proof 1, 6 |
| Measure an imported metric per eligible user, or as a conversion | Hand-written metrics only | Add, through the user's metrics file | Owner asked how; Proof 2 |
| Use the same import in Terrine or Malloy | Both read a hand-written catalog | Add; no new API expected | Proof 4; check Terrine in its repository |
| Send formula metrics to Ossie | Malloy export only | Add | Owner agreed to ship both directions together; Proof 3–5 |
| Send per-user means or conversions to Ossie | Not possible | Refuse | Ossie 0.3 cannot carry the roster restriction |
| Import from a model with only `ANSI_SQL` expressions | Not possible | Add as an opt-in | Decision 3 |
| Import computed fields or composite keys | The catalog has neither | Refuse with a route | Decision 4 |
| Keep using existing metrics files | [Conformance tests](https://github.com/kylejcaron/increment/tree/main/packages/metric-definitions/conformance) | Keep unchanged | Those tests still pass |

Not proposed: editing Ossie files, storing populations inside them, Ossie's query interfaces or ontology, computed columns, composite row keys.

## Attaching populations

The Ossie file is usually generated and will be overwritten, so users never edit it. They keep their own metrics file, which imports what it needs and adds what Ossie cannot say:

```yaml
version: 1
import:
  ossie: shop.ossie.yaml
  use:
    revenue: orders.total_revenue        # our name: Ossie name
    order_count: orders.order_count
    average_order_value: average_order_value
  datasets:
    orders: {time: placed_at, entities: {customer: customer_id}}
    customers: {entities: {customer: id}}
populations:
  eligible_customers: {source: customers, entity: customer}
metrics:
  revenue_per_customer:
    per_unit_mean: {measure: revenue, population: eligible_customers}
  purchase_conversion:
    conversion: {event_count: order_count, population: eligible_customers}
```

Attaching a population takes two steps:

1. Under `datasets`, say which field identifies the customer in the fact and in the roster. `entities` means what it already means on a catalog source.
2. Declare the population and the metrics that use it, exactly as for hand-written measures.

Increment needs the entity and the event `time` of each fact even for an ordinary ratio, so step 1 applies to every imported metric used in an experiment.

**The roster can live outside Ossie.** An eligible group is often a separate table. Declare it as an ordinary source beside the import:

```yaml
sources:
  trial_accounts:
    table: analytics.trial_accounts
    row_key: customer_id
    entities: {customer: customer_id}
populations:
  trial: {source: trial_accounts, entity: customer}
```

**Populations, entities and event time are never inferred.** `SUM(orders.amount) / COUNT(DISTINCT customers.id)` imports as a ratio of totals, not a per-customer mean, because it does not say who was eligible. A lone time field may be `updated_at`, and a relationship may point to a buyer or a recipient. Error messages can suggest candidates; the user chooses.

Alternatives considered:

| Option | Why not |
|---|---|
| Convert once, then edit the generated catalog | The two files drift, and converting again discards the edits |
| Put populations in Ossie `nonportable_extensions` | Regenerating the model removes them, and other tools may ignore them |
| Attach populations in Python only | Increment loads a file, so it would need a second attachment API |
| Find entity keys from Ossie relationships | Saves a line, but can silently choose the wrong key |

## The `import` block

Inside `import`, field and metric names are Ossie names. Everything outside it uses catalog names and physical columns.

| Key | Meaning |
|---|---|
| `ossie` | Path relative to this file |
| `dialect` | Optional. `ANSI_SQL` allows those entries when `sql` is absent; see below |
| `use` | Catalog name to Ossie metric. Dataset metrics are `dataset.metric` |
| `datasets` | Per dataset: `entities`, `time`, `row_key`, `dimensions`, `joins`; all optional |

- **Only what is asked for is read.** An unsupported metric elsewhere in the model does not matter. Imported sources carry the fields their metrics need, plus any listed `dimensions` and `joins`. This also keeps unrelated Ossie edits from changing a saved Increment catalog.
- **`time`** is the event time. If it is missing, consumers that need it refuse and say so.
- **`row_key`** is accepted only when Ossie declares no primary key. A composite key is refused; replacing it with one of its columns would miscount rows.
- **`dimensions`** maps a field to its catalog type, such as `{channel: string}`. Use it for grouping, or when a filtered field has no Ossie `datatype`. A type that contradicts Ossie is an error.
- **`joins`** lists Ossie relationships to include, for grouping in Malloy.
- **Measures and formulas.** A single sum or count becomes a measure. Anything else becomes a formula.
- **Formula operands** take the name of the one identical measure in the file. If there is none, or several, the user names them: `average_order_value: {metric: average_order_value, operands: [revenue, order_count]}`. Generated names would change when `use` changes and break Increment's bindings.
- **Sources** keep the dataset's name. A name declared both natively and by import is an error. Native measures may use an imported source.

Names resolve by Ossie's rules: unquoted names ignore case, quoted names do not. The catalog keeps the spelling Ossie declares.

`load()` resolves the import and returns an ordinary `Catalog`, so consumers see no new types. `increment_metrics.ossie.import_ossie` offers the same import from Python.

## What maps

| Ossie | Catalog |
|---|---|
| Table source, dotted or structured | `table`. A query source is refused |
| Field that names one column | Column or dimension. A computed field is refused if a used metric needs it |
| `SUM(field)`, with or without `COALESCE(…, 0)` | `sum` |
| `COUNT(key)`, `COUNT(DISTINCT key)`; `COUNT(*)` and `SUM(1)` in a dataset metric | `count_rows` |
| `SUM(CASE WHEN key IS NOT NULL THEN 1 ELSE 0 END)` | `count_rows`; dbt writes column counts this way |
| `FILTER (WHERE …)`, or the equivalent `CASE` in a sum | Filter: comparisons and `IN`, joined by `AND`, on the same dataset |
| `+ - * /`, parentheses, `NULLIF(x, 0)` as a divisor, `AGG(dataset.metric)` | Formula |
| Listed single-column relationship to a row key | Join |
| `Decimal` and `Float`; `DateTime` and `DateTimeTz` | `number`; `timestamp`. Other matching types map directly |

`key` is the dataset's row key. Averages, medians, windows, minimums, maximums, other distinct counts, `OR`, computed arguments and vendor expressions are refused.

dbt writes a plain row count as a model-level `SUM(1)`, which does not say which dataset it counts. That is refused. The route is one native line on the imported source: `order_count: {source: orders, count_rows: true}`.

Three rules affect the numbers:

1. **Empty sums.** Ossie's `SUM` over no rows is null; a catalog sum over complete, empty input is zero. Importing a bare `SUM` therefore changes an empty result from null to zero, and revenue less store refunds stays defined when there were no store refunds. Export keeps the catalog's zero.
2. **`ANSI_SQL`.** Ossie leaves the meaning of these entries undefined, but many converters write nothing else. `dialect: ANSI_SQL` is the user's confirmation that names are Ossie fields and `/` keeps fractions. Without it, a count ratio written for a database with integer division could change from 0 to a fraction unnoticed. No other dialect is read.
3. **Time zones.** The catalog's `timestamp` does not say whether a value has a time zone. Export marks such fields `is_time: true` and omits `datatype`, which Ossie defines as unspecified. Timestamp filters are refused both ways. Date filters convert, but Increment does not support them today and will refuse them.

## Export

`export_ossie(catalog, *, name, metrics) -> str` mirrors `export_malloy`: it writes the selected metrics and their dependencies, or refuses the whole selection.

- Sums become dataset metrics such as `COALESCE(SUM(source.gross_amount), 0)`, so the measure and every formula using it agree with the catalog.
- Row counts become `COUNT(order_id)`, using the row key.
- Filters stay on their own measure: `COALESCE(SUM(source.gross_amount) FILTER (WHERE channel = 'web'), 0)`.
- Formulas become model metrics using `AGG(orders.revenue)`. References to other formulas are expanded, because Ossie does not allow them.
- Division becomes `x / NULLIF(y, 0)`.
- Entity names, event time and time-zone intent are not fully preserved. Importing the file again needs its `datasets` block.
- Names that collide under Ossie's case rules, or between a field and a metric, are refused. If a dataset needs a field called `source`, `source.column` stops working, so summed columns are written as fields.

It refuses per-unit means, conversions, constant-only formulas, and filters on joined dimensions. Ossie 0.3 cannot restrict a fact to a roster in another dataset, so exporting a mean over `paying_customers` would count orders from everyone else. [Ossie #1114](https://github.com/apache/ossie/pull/1114), still a draft, may lift the joined-filter limit in a later version.

## Errors

Import problems raise the existing `CatalogError` with the file, line and a stable code. Each names the metric and the way forward:

```text
shop.ossie.yaml:41:12: 'net_revenue' sums the computed field 'net_amount'.
Add net_amount as a column in the source table or view, then point the field at it.
```

Export raises `OssieExportError`, shaped like `MalloyExportError`.

## Packaging and versions

- The adapter lives in `increment_metrics.ossie`. SQL parsing uses sqlglot behind an `increment-metrics[ossie]` extra; the core keeps its two dependencies. The extra's range must overlap Increment's `>=30.14,<30.18`.
- `CatalogError` moves to its own module so the loader and adapter do not import each other.
- The YAML input schema gains `import`. It is published separately from `Catalog.model_json_schema()`, which keeps describing the resolved catalog. Version 0.1.0a1 rejects a file with `import` rather than ignoring it.
- Develop against Ossie commit `58478883eb`. Before release, move to the official 0.3.0 schema and accept 0.3.x only. A 0.4 model is refused until tested.

## Consumer changes

**Increment's** `metric-definitions` extra moves to `increment-metrics[ossie]`, with a minimum version that accepts `import`. If sqlglot is still missing, `load()` raises a `CatalogError` with code `ossie_extra_missing`. Increment must map that code to an install route; its current handler would tell the user to repair a valid file.

Increment also reads every YAML file in a definitions directory, so it must skip the imported Ossie file, and must keep it inside that directory as it does the metrics file. The core exposes the paths a metrics file reads. The offline digest already hashes the resolved selection, so a relevant Ossie edit makes a saved catalog stale and an unrelated one does not.

Import does not remove Increment's own binding: users still map each measure to a native fact source and event, and set the window and unit.

**Terrine** should need no new API, since it loads the same file or `Catalog`. Verify that in its repository. **Malloy** export works on the resolved catalog.

## Practicality audit

A throwaway probe parsed 203 metrics from 64 distinct models in the Ossie and converter repositories on 2026-12-22. These are test fixtures, not a sample of real users, but they show where import would stop.

| Check | Failure | Response |
|---|---|---|
| First run | Reading only `sql`, 7 of 203 metrics import. 180 have no `sql` | Opt-in `ANSI_SQL` |
| Keys | 55 metrics then stop on a missing or composite key; 116 of 213 datasets declare no primary key | `datasets.row_key` for missing keys. Composite keys need a view with one key column |
| Real expressions | dbt writes column counts as a `CASE`, and row counts as `SUM(1)` with no dataset | Accept the first; one native line replaces the second |
| Event time | 162 of 213 datasets declare no time field | The user names it once in `datasets` |
| Computed fields | Only 2 metrics here, but likely more in real dbt projects (`amount - discount`); not measured | Refuse with a route |
| Vendor SQL | 92 metrics have only a vendor expression | Refuse. Reading vendor SQL would mean guessing its rules |
| Not proven versus broken | One unsupported metric could block a model | Read only `use` |
| Recovery | A regenerated model renames a metric | The error names the missing metric; one `use` line changes |
| Concurrent work | Several teams share one model | Each keeps its own metrics file |

So even with user-supplied keys, 31 of 203 import. Before building, try two or three real models. If composite keys or computed fields block most of their metrics, extend the catalog first.

## Proof

Extend the existing test tables and shop fixture. The regressions worth catching are wrong numbers and lost restrictions.

1. **Import table.** One row per accepted shape, and one per refusal code.
2. **Attachment.** The example above resolves to a catalog whose means and conversions equal the hand-written shop catalog's. Adding a measure to `use` leaves existing operand names unchanged.
3. **Round trip.** Exporting the shop's formula metrics and importing them again gives the same measures, filters and expanded formulas.
4. **Values.** In the conformance lane, run the exported model with Ossie's own `ost` engine on the shop's DuckDB data and compare with `expected.json`. Run an imported model through Malloy the same way. Include a filter that matches no rows, a zero denominator, and a field named differently from its column. `ost` needs a newer sqlglot, so it runs in its own environment.
5. **Schema.** Exported files pass Ossie's validator, and its dbt and Snowflake converters accept them.
6. **Increment.** A definitions directory containing the Ossie file loads, gives the same estimate and interval as the hand-written catalog, and refuses a stale offline catalog after a used metric changes.

## Decisions for the owner

1. Is the metrics file the right place to attach entities and populations?
2. Is it acceptable that an imported empty sum becomes zero instead of null?
3. Should users be able to opt in to `ANSI_SQL`, which Ossie does not consider portable?
4. Are computed fields and composite keys acceptable refusals in the first version, subject to the check on real models?
