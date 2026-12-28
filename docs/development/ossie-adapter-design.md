# Ossie import and export for Increment Metrics

**Goal:** a team can use sums, counts and ratios it already has in an Apache Ossie 0.3 model, and send the same kinds of metrics back. The Increment Metrics catalog stays the contract that Increment, Terrine and the Malloy exporter read. This extends [Shared metric definitions](shared-metric-definitions-design.md).

## Scope

The owner approved this scope on 2026-12-22.

| What would an analyst try? | What works today? | What will this do? | Why, or how will we check? |
|---|---|---|---|
| Use an Ossie ratio in an experiment. Differences and scaled formulas stay refused, as today | [Hand-written shared metrics](../guides/warehouse.md#metrics-shared-with-other-tools) only | Add | Proof 1, 5 |
| Measure an imported metric per eligible user, or as a conversion | Hand-written only | Add, through the user's metrics file | Proof 2 |
| Report an imported metric in Malloy or Terrine, grouped by a column | Hand-written only | Add; the user lists extra grouping columns | Proof 4 |
| Import a row count that names no table | Not possible | Add; the user names the table | dbt writes counts this way; Proof 1 |
| Import a model with only `ANSI_SQL` expressions | Not possible | Add as an opt-in | Proof 1 |
| Send sums, counts, filters and formulas to Ossie | Malloy export only | Add | Proof 3, 4 |
| Send per-user means or conversions to Ossie | Not possible | Refuse | Ossie 0.3 cannot restrict a fact to an eligible group |
| Import averages, computed fields, multi-column keys or joins | The catalog lacks the first three | Refuse with a route | Deferred by the owner |
| Read dbt files directly, including dbt's own Ossie 0.1 file | Not possible | Refuse 0.1 with a route | Deferred by the owner |
| Keep using existing metrics files | [Conformance tests](https://github.com/kylejcaron/increment/tree/main/packages/metric-definitions/conformance) | Keep unchanged | Those tests still pass |

We describe this as "imports sums, counts and ratios from Ossie 0.3", not as full Ossie support.

## Landscape

| Capability | Who offers it | Here |
|---|---|---|
| Import sums, counts, ratios and filters | [GrowthBook dbt sync](https://docs.growthbook.io/integrations/dbt), [Eppo dbt sync](https://github.com/Eppo-exp/dbt-eppo-sync) | In this release |
| User maps the experiment entity | GrowthBook: `--entities customer=user_id` | In this release, in the metrics file |
| Choose which metrics to import | GrowthBook: `--select` | In this release: `use` |
| Averages, computed measures | GrowthBook | Deferred: each needs a catalog change |
| Filters one join away | GrowthBook | Not expressible in Ossie 0.3 |
| Medians and distinct counts | GrowthBook | Deferred: the catalog has neither |
| Read dbt manifests | GrowthBook, Eppo | Deferred to a separate reader |
| Import everything, skip what fails | GrowthBook; `--strict` makes it an error | Not offered. A named metric that cannot import is an error |

GrowthBook's tool, run on the Rill sample project used below, translated all 6 metrics. This design imports the same 6 once the user names the table for row counts and opts in to `ANSI_SQL`.

## Attaching populations

The Ossie file is usually generated and will be overwritten, so users never edit it. They keep their own metrics file, which imports what it needs and adds what Ossie cannot say:

```yaml
version: 1
import:
  ossie: shop.ossie.yaml
  use: [revenue, order_count, average_order_value]
  datasets:
    orders:
      time: placed_at
      entities: {customer: customer}
      row_counts: [order_count, average_order_value]
    customers:
      entities: {customer: customer}
populations:
  eligible_customers: {source: customers, entity: customer}
metrics:
  revenue_per_customer:
    per_unit_mean: {measure: revenue, population: eligible_customers}
  purchase_conversion:
    conversion: {event_count: order_count, population: eligible_customers}
```

1. Under `datasets`, name the customer field in the fact and in the roster. `entities` means what it already means on a catalog source. The value is an Ossie field name, not a column; dbt's converter names that field after the entity. Increment needs the entity and the event `time` of each fact even for an ordinary ratio.
2. Declare the population and the metrics that use it, exactly as for hand-written measures.

An eligible group in a separate table is an ordinary source beside the import:

```yaml
sources:
  trial_accounts:
    table: analytics.trial_accounts
    row_key: customer_id
    entities: {customer: customer_id}
populations:
  trial: {source: trial_accounts, entity: customer}
```

**Populations, entities and event time are never inferred.** `SUM(orders.amount) / COUNT(DISTINCT customers.id)` imports as a ratio of totals, because it does not say who was eligible. A lone time field may be `updated_at`.

Rejected: converting once and editing the result, which drifts; storing populations in Ossie extensions, which regeneration removes; attaching them only in Python, which Increment's file-based loading cannot use; and finding entity keys from Ossie relationships, which can silently pick a buyer over a recipient.

## The `import` block

Inside `import`, names are Ossie names. Outside it, names are catalog names and physical columns.

| Key | Meaning |
|---|---|
| `ossie` | Path relative to this file |
| `use` | Ossie metrics to import. A list keeps each metric's own name. A map renames: `{revenue: orders.total_revenue}`. Write a dataset metric as `dataset.metric` |
| `dialect` | Optional. `ANSI_SQL` also reads those entries where `sql` is absent |
| `datasets` | Optional facts about a dataset; see below |

| Key under `datasets.<name>` | Meaning |
|---|---|
| `entities` | Entity name to field |
| `time` | Event-time field |
| `row_counts` | Used metrics whose one table-less count, such as `SUM(1)`, counts this dataset |
| `row_key` | The unique, non-null field for one row, when Ossie declares no primary key |
| `dimensions` | Extra fields to import, with their catalog types: `{region: string}` |

**What is read.** Only metrics in `use`. Others may be unsupported without blocking anything, and editing them does not change a saved Increment catalog. Imported sources carry only the fields that used metrics and `datasets` need. Adding a metric that filters on a new field changes its source, so saved catalogs that read that source need a rebuild.

**Row counts.** A model-level metric with two table-less counts is refused, because both would count the same table and their ratio would be 1. Import each count separately, then write `orders_per_session: {formula: order_count / session_count}`. Listing a metric under two datasets, or one that has no table-less count, is an error.

**What a metric becomes.** One sum or count becomes a measure. Anything else becomes a formula. To report a sum on its own, add a metric such as `total_revenue: {formula: revenue}`. With `import`, the `sources`, `measures` and `metrics` sections may be omitted.

**Operand names.** `<metric>` is the catalog name. A ratio of two aggregates creates `<metric>_numerator` and `<metric>_denominator`. Any other formula numbers its distinct aggregates `<metric>_1`, `<metric>_2`, from left to right. Adding to `use` never renames another metric's operands. Increment users bind these names to native events. A measure's filter is named `<measure>_filter`.

**Types.** A filtered field uses its Ossie `datatype` or its `dimensions` entry; if they disagree, the import is refused. If neither gives a type, a true/false test means `boolean` and equality with a string means `string`. Number and date filters need a declared type. A `datatype` that Ossie does not define is refused only where a filter or `dimensions` needs it. Text written as `'2026-01-01'` counts as a date when that type is `Date`. dbt output declares no types.

**Names.** Unquoted Ossie names ignore case and quoted names do not. The catalog keeps the declared spelling, so a name must also be a valid catalog name. Any two imported, generated or native names that match are an error, never an overwrite. Rename a metric in `use`, or rename the native declaration when a table name matches. Native measures may use an imported source.

`load()` resolves the import and returns an ordinary `Catalog`. `imported_files(path)` returns the files a metrics file reads, for consumers that manage directories.

## What maps

| Ossie | Catalog |
|---|---|
| Table source, dotted, quoted or structured | `table` |
| Field that names one column | Column or dimension |
| `SUM(field)` or `SUM(source.column)`, with or without `COALESCE(…, 0)` | `sum` |
| `COUNT(key)`, `COUNT(DISTINCT key)`, `COUNT(*)`, `SUM(1)` | `count_rows` |
| `SUM(CASE WHEN key IS NOT NULL THEN 1 ELSE 0 END)` | `count_rows` |
| `FILTER (WHERE p)`, `SUM(CASE WHEN p THEN x END)`, `SUM(CASE WHEN p THEN 1 END)`; `COUNT(CASE WHEN p THEN 1 END)`. `ELSE NULL` is allowed in both, `ELSE 0` only in a `SUM` | Filter on that measure |
| `+ - * /`, unary minus, numbers, parentheses, `NULLIF(x, 0)` only as a divisor, `AGG(dataset.metric)` | Formula |

| Ossie type | Catalog type |
|---|---|
| `String`, `Integer`, `Boolean`, `Date` | `string`, `integer`, `boolean`, `date` |
| `Decimal`, `Float` | `number`; export writes `Decimal` |
| `DateTime`, `DateTimeTz` | `timestamp`; export writes no type |
| `Time`, `Opaque` | None; a filter on one is refused |

`key` is the row key. A condition `p` is one or more comparisons, `IN` lists or true/false fields joined by `AND`, all on the measure's own dataset. `COUNT(*)` and `SUM(1)` need `row_counts` unless the metric belongs to a dataset or a `CASE` condition inside the sum names one. A `FILTER` does not name the table, by Ossie's own rule.

Everything else is refused, including averages, medians, windows, other distinct counts, `OR`, computed fields and arguments, query sources, multi-column keys, timestamp filters and vendor SQL.

Four points affect the numbers:

1. **Empty sums.** Ossie's `SUM` over no rows is null; the catalog's is zero when the data is complete. Import adopts zero. Revenue less phone refunds is then defined when there were no phone refunds.
2. **`ANSI_SQL`.** Ossie leaves these entries' meaning undefined. Opting in confirms that names are Ossie fields and `/` keeps fractions. Otherwise a count ratio from a database with integer division could change from 0 to a fraction unnoticed.
3. **dbt cumulative metrics.** Ossie's dbt converter writes a cumulative metric as an ordinary sum. It warns when converting, but the file does not say so. We cannot detect this, so the guide tells dbt users to check cumulative metrics before listing them.
4. **dbt dates.** A dbt metric can use a different date from the rest of its table. Ossie's converter records that date in the metric's `DBT` extension, and the table's default date in the dataset's. A metric without its own date uses the default. If the date it uses differs from the dataset's `time`, the metric is refused. When that date is the default, the usual fix is to set `time` to it. For a formula, that is safe only if the converter gave no `AGG_TIME_DIMENSION_LOSS` warning for it. Otherwise the route is a hand-written source and measure with the other date. One message states these conditions for every such metric. A ratio, a difference or any other formula whose sums and counts use different dates carries no record, and the import dates each of them by the one `time` of its table. The converter only warns, with `AGG_TIME_DIMENSION_LOSS`, as it does for a cumulative metric with `CUMULATIVE_SEMANTICS_LOSS`. The guide tells dbt users to leave out the metrics these warnings name.

## Export

`increment_metrics.ossie.export_ossie(catalog, *, name, metrics) -> str` mirrors `export_malloy`: it writes the selected metrics and their dependencies, or refuses the whole selection.

```yaml
version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  source: shop_db.main.orders
  primary_key: [order_id]
  fields:
  - {name: order_id, expression: {sql: order_id}}
  - {name: customer_id, expression: {sql: customer_id}}
  - {name: placed_at, expression: {sql: placed_at}, dimension: {is_time: true}}
  - {name: channel, expression: {sql: channel}, datatype: String, dimension: {}}
  metrics:
  - {name: revenue, expression: {sql: "COALESCE(SUM(source.gross_amount), 0)"}}
  - {name: order_count, expression: {sql: COUNT(order_id)}}
  - {name: web_revenue, expression: {sql: "COALESCE(SUM(source.gross_amount) FILTER (WHERE channel = 'web'), 0)"}}
metrics:
- {name: average_order_value, expression: {sql: "AGG(orders.revenue) / NULLIF(AGG(orders.order_count), 0)"}}
```

- References to other formulas are expanded, because Ossie does not allow them.
- Tables are dotted strings, because Ossie's Snowflake converter rejects the structured form.
- The row key, entity columns, time column and dimensions become fields. Time fields have `is_time: true`. A `timestamp` has no `datatype`, because the catalog does not record whether it has a time zone.
- Entity names and joined tables are not written. The file imports again without a `datasets` block, but its sources then have no entities or event time. A formula that names one measure comes back as a measure.
- Refused: per-user means, conversions, constant-only formulas, filters on joined dimensions or timestamps, and names that Ossie reserves or that collide under its case rules. A catalog field named `source` is also refused, because it changes what `source.column` means.
- Also refused: a dataset, field, measure or column named after a SQL function that is called without parentheses, because an engine may call it instead: `current_catalog`, `current_date`, `current_datetime`, `current_role`, `current_schema`, `current_time`, `current_timestamp`, `current_user`, `localtime`, `localtimestamp`, `session_user`, `system_user` and `user`. Import refuses these names too where they stand alone without quotes.
- A model cannot have the name of a table's schema, such as model `shop` with `shop.orders` or `db.shop.orders`, because `ost` may read that table as the model's own dataset. The user passes another `name`.

Export needs no extra. We claim Ossie's validator and its `ost` engine. A trial export with a three-part table name also passed Ossie's Snowflake converter, which we do not test continuously. We do not claim dbt: its converter drops these metrics.

## Errors

Import problems raise `CatalogError` with the file, line and a stable code. Each message names the metric and the line to add. If several `use` entries fail, the error takes the first one's code and location and lists the rest, so a user fixes them in one pass. A population whose dataset is not listed under `datasets` gets the ordinary error for an undeclared name. For example:

```text
shop.ossie.yaml:41:12: 'order_count' counts rows but names no table.
Add it to row_counts under the dataset it counts: datasets: {orders: {row_counts: [order_count]}}
```

Codes: `ossie_extra_missing`, `ossie_unsupported_version`, `ossie_invalid_document`, `ossie_unknown_name`, `ossie_unsupported_metric`, `ossie_unsupported_source`, `ossie_row_key_required`, `ossie_row_count_table`, `ossie_type_required`, `ossie_dialect_required`, `ossie_time_conflict`, `ossie_name_conflict`.

Export raises `OssieExportError`, shaped like `MalloyExportError`.

## Packaging and versions

- Import uses sqlglot behind an `increment-metrics[ossie]` extra. Its range is `>=29,<30.18`, because Terrine needs 29 and Increment takes 29.0.1 to 30.17. Later 30.x releases parse `AGG` differently. The core keeps its two dependencies.
- Build against Ossie commit `58478883eb`; development builds read and write its version, `0.3.0.dev0`. Publishing waits for the official 0.3.0 release, a passing rerun against it, and separate owner approval. The published version writes `0.3.0` and reads 0.3.x only.
- `Catalog.model_json_schema()` describes a file without `import`, and the README says so.
- Version 0.1.0a1 rejects a file with `import` rather than ignoring it.

## Consumer changes

**Increment** reads every YAML file in a definitions directory, so it must skip the imported Ossie file. The file must be inside that directory, as the metrics file must, whether a directory or a single file is loaded. A team that generates the Ossie file elsewhere copies it in as part of that job; the refusal and the guide say so. Its `metric-definitions` extra moves to `increment-metrics[ossie]` with a minimum version that accepts `import`. A missing parser refuses with an install route. Users still map each measure to a native event and set the unit and window; import does not remove that step.

**Terrine** loads the same file, once it installs the extra. **Malloy** export works on the resolved catalog.

## Practicality audit

On 2026-12-22 two public dbt projects, dbt's Jaffle Shop (22 metrics) and Rill's sample shop (6), were converted with Ossie's dbt converter, and each metric was checked against these rules with a throwaway script. These are tidy demo projects; real ones may do worse.

| Check | What happened | Response |
|---|---|---|
| First run | 19 of 28 metrics fit with no settings | `row_counts` for four, `ANSI_SQL` for one and declared types for two bring it to 26. The rest are an average and a median |
| Table names | dbt quotes them; without quoted names, 0 of 28 fit | Accept quoted names |
| Types | Neither project declares any field type | Infer true/false and text; ask for numbers and dates |
| Ten metrics | About 17 lines, then Increment's own binding | Accept a list in `use`. The binding cost remains |
| Recovery | A regenerated model renames a metric | The error names it. Map the old name to the new one in `use`, and update `row_counts` if listed |
| Generated elsewhere | dbt writes to its own `target` directory, which Increment refuses | Copy the file in the job that generates it. A forgotten copy leaves old definitions, so the guide puts both steps together |
| Concurrent work | Several teams share one model | Each keeps its own metrics file |
| Wider Ossie files | In 64 of Ossie's test models, 7 of 203 metrics fit from portable SQL. 88 more have only `ANSI_SQL`, and 92 only vendor SQL | Opt-in `ANSI_SQL`; vendor SQL stays refused |

## Proof

1. **Import table:** one row per accepted shape and one per refusal code, through `load()`.
2. **Attachment:** the imported shop file and the hand-written one give the same mean and conversion in Malloy, against `expected.json`.
3. **Round trip:** exporting the shop's formula metrics and importing them gives the same arithmetic once each operand is replaced by its source, column and conditions.
4. **Values:** in the conformance job, Ossie's `ost` engine runs the exported shop model and Malloy and Terrine run the imported one, each against `expected.json`. Include a filter that matches no rows and a zero denominator. Ossie's validator accepts the export. A hand-written trial of this export already gave the expected values.
5. **Increment:** a definitions directory holding the Ossie file resolves to the same native metrics as the hand-written file, refuses an Ossie path outside the directory, and refuses a stale offline catalog after a used metric changes but not after an unused one does.
