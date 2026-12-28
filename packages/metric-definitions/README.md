# Increment Metrics

Define measures and metrics once, independently of a warehouse connection or an
analysis. This package validates definitions and selects the dependencies needed
by a consumer. It does not read warehouse data or evaluate metrics.

The distribution is `increment-metrics`; it imports as `increment_metrics` and
does not require Increment or Terrine.

Run this from the package folder, which holds `examples/`:

```python
from increment_metrics import Catalog, load

catalog = load("examples/shop/metrics.yaml")
selected = catalog.select(["average_order_value"])
assert set(selected.measures) == {"revenue", "order_count"}

schema = Catalog.model_json_schema()  # JSON Schema for a file without `import`
```

Use plain YAML mappings, lists, and scalars. Explicit YAML tags, aliases, and
merge keys are not supported.

## Version 1

- A **source** names a table, its unique non-null `row_key`, entity columns,
  and optionally its event-time column. Use simple ASCII identifiers for
  columns and each segment of a qualified `table` name, not SQL fragments.
- A **dimension** names a column and its type (`string`, `boolean`, `integer`,
  `number`, `date`, or `timestamp`). A named join maps a local `foreign_key` to
  another source's `row_key`. Use `join.dimension` to refer to a joined
  dimension. Only many-to-one joins to a unique key are supported.
- A **filter** names its source and a nonempty list of conditions, all of which
  must hold. A condition names a dimension and uses `eq`, `ne`, `lt`, `le`,
  `gt`, `ge`, or `in`. Use a typed scalar, or a nonempty list for `in`. Use
  ISO dates (`YYYY-MM-DD`) and ISO timestamps. Null is not a comparison value.
- A **measure** sums a column (`sum`) or counts qualifying rows
  (`count_rows: true`). Its optional filter applies only to that measure.
- A **population** names a source keyed by the declared entity. This is the
  eligible roster, not the set of entities with activity. The roster and the
  measured source must name the same entity; their physical key names may differ.
- A **metric** is a `formula`, `per_unit_mean`, or `conversion`. Formulas combine
  named measures and metrics with finite numbers, `+`, `-`, `*`, `/` and
  parentheses. Means average over an explicit population. Conversions count an
  eligible entity once if it has any qualifying events.

Compute formula operands at the requested unit or grouping, then apply the
arithmetic. For example, average order value is total revenue divided by total
orders, not the average of per-customer order values. Zero orders means the
ratio is undefined. A customer with known-complete coverage and no qualifying
orders contributes zero to a count or sum; missing coverage is not zero.

Validate physical keys and data coverage in the consumer. Included amounts must
be non-null; row, roster and dimension keys must be unique and non-null in the
same input snapshot. A consumer must reject a population or grouping it cannot
represent. A valid catalog does not establish that any workload can execute it.

The [shop fixture](examples/shop/) contains the definitions, input SQL, matched
scope, and hand-derived results. Existing product-specific settings such as
exposure rules and snapshot windows belong in the consumer, not in this file.

## Import from Ossie

If your team already has an [Apache Ossie](https://github.com/apache/ossie)
model, you can use its metrics instead of writing them again. This package
imports sums, counts and ratios from Ossie 0.3. It reads version `0.3.0.dev0`
and needs the `increment-metrics[ossie]` extra.

Suppose `shop.ossie.yaml` holds this model. The shop example has a
[longer one](examples/shop/shop.ossie.yaml):

```yaml
version: 0.3.0.dev0
name: shop
datasets:
- name: orders
  source: orders
  primary_key: [order_id]
  fields:
  - {name: order_id, expression: {sql: order_id}}
  - {name: customer, expression: {sql: customer_id}}
  - {name: placed_at, expression: {sql: placed_at}, dimension: {is_time: true}}
  - {name: amount, expression: {sql: gross_amount}}
- name: customers
  source: customers
  primary_key: [customer]
  fields: [{name: customer, expression: {sql: customer_id}}]
metrics:
- {name: revenue, expression: {sql: SUM(orders.amount)}}
- {name: order_count, expression: {sql: SUM(1)}}
- {name: average_order_value, expression: {sql: "SUM(orders.amount) / NULLIF(SUM(1), 0)"}}
```

The Ossie file is usually generated, so leave it unchanged. Beside it, write a
metrics file that names the metrics to import and adds what Ossie cannot say:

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

`load` reads this file like any other. Inside `import`, names are Ossie names:
`time: placed_at` and the second `customer` in `{customer: customer}` are Ossie
fields. Populations, entities and event times are never guessed. If you leave
out `time`, the source loads with no event time, even when Ossie marks a time
field. A population needs its Ossie dataset listed under `datasets`; otherwise the
error says only that the name is not declared.

To rename metrics, write `use` as a map from new names to Ossie names, such as
`use: {sales: revenue, orders_placed: order_count}`.

One sum or count, such as `revenue`, becomes a measure. Anything else becomes a
formula. To report a sum on its own, add a metric such as
`total_revenue: {formula: revenue}`. A sum over no rows is null in Ossie but
zero here when the data is complete.

To compare an imported metric in an Increment experiment, keep the Ossie file
in the definitions folder. An imported ratio has two parts of its own, so bind
`<metric>_numerator` and `<metric>_denominator`. An experiment cannot take a
sum or count by itself; take a mean or conversion of it:

```yaml
metric_definitions:
  file: shop.metrics.yaml
  use: [average_order_value, revenue_per_customer]
  sources: {orders: orders}
  measures:
    average_order_value_numerator: ordered
    average_order_value_denominator: ordered
    revenue: ordered
  metrics:
    average_order_value: {entity: customer, window_days: 7}
    revenue_per_customer: {entity: customer, window_days: 7}
```

`ordered` is a fact of your own definitions. The
[warehouse guide](https://github.com/kylejcaron/increment/blob/main/docs/guides/warehouse.md)
shows the rest of such a file.

Table and column names keep the case written in the Ossie file. Imported models
have been checked on DuckDB, which ignores case. Snowflake stores unquoted names
in capitals, so a tool that matches case exactly can fail to find `customer_id`
there. In that case, declare the source and its measures by hand with the stored
names.

Three settings often matter:

- **`row_counts`** names the table for a count that does not. Ossie's dbt
  converter writes row counts as `SUM(1)`, so list those metrics under the
  dataset whose rows they count. Check that dataset: the wrong one loads without
  an error and gives a different count or ratio.
- **`dialect: ANSI_SQL`**, directly under `import`, also reads expressions that
  have only an `ANSI_SQL` form. Ossie leaves their meaning open. Add this only
  if their names are Ossie fields and `/` keeps fractions in your database.
- **`dimensions`** lists fields to group by, with their types, such as
  `dimensions: {channel: string}`. Only fields that are listed or that a used
  metric needs are imported. A filter on a number or date also needs a type here
  if Ossie declares none.

If a listed metric cannot be imported, `load` raises an error with the file, the
line and what to change. Averages, medians, computed fields, keys of several
columns and most distinct counts are refused.

### Check dbt metrics before you list them

Two kinds of dbt metric can import with wrong numbers and no error, because the
Ossie file does not mark them. Ossie's dbt converter names them only in warnings
that it prints while it converts, so check its output. Leave these out of `use`:

- **`CUMULATIVE_SEMANTICS_LOSS`** names a cumulative metric. The file has it as
  an ordinary sum.
- **`AGG_TIME_DIMENSION_LOSS`** names a ratio, a difference or any other formula
  that combines sums or counts dated by different columns, such as revenue by
  `ordered_on` less refunds by `shipped_on`. The import dates every part by the
  one `time` of its table. Keep a formula across several tables only if each part
  uses its table's default date in dbt and `time` is that date. Otherwise leave
  it out.

Any other metric that dbt dates by a column other than the table's `time` is
refused, because a time window would select the wrong rows. If that column is
the table's default date in dbt, set `time` to it. Otherwise, declare a source
with that column as its `time`, and a measure on it, in your metrics file.

`Catalog.model_json_schema()` describes a file without `import`, so do not use
it to check a file that has one.

## Export to Ossie

`export_ossie` returns an Ossie model as YAML text. It needs no extra:

```python
from pathlib import Path

from increment_metrics import load
from increment_metrics.ossie import export_ossie

catalog = load("examples/shop/metrics.yaml")
model = export_ossie(catalog, name="shop", metrics=["average_order_value", "net_revenue"])
Path("exported.ossie.yaml").write_text(model)
```

Select formula metrics. The sums and counts they use, with their filters, become
metrics of the Ossie datasets. If any selected metric cannot keep its meaning,
nothing is exported. That includes per-unit means and conversions, because Ossie
cannot restrict a measure to an eligible population, and filters on timestamps
or joined dimensions.

Entity names and populations are not written. The exported file imports again
without a `datasets` block, but its sources then have no entities or event time.
Some engines reject column names that are SQL keywords, such as `desc` or `on`;
expose such a column under another name in a view. The export is checked with
Ossie's own validator and test engine, not with its converters; its dbt
converter drops these metrics.

## Use the same metric in another tool

| Consumer | Entry point | Scope |
| --- | --- | --- |
| Increment | `increment.warehouse.load`, with a `metric_definitions:` block | Ratios of two sums or row counts, and means and conversions over exactly the enrolled units |
| Terrine | `Model.from_metric_definitions`, then an ordinary `Design` | Named formulas over aligned window aggregates; readiness and roster binding stay native |
| Malloy | `increment_metrics.malloy.export_malloy` | Native fields and grouping over compatible fact or roster sources |
| Ossie | `increment_metrics.ossie.export_ossie` | Sums, counts, filters and formulas; per-unit means and conversions are refused |

The [migration and conformance guide](conformance/) shows how to reuse AOV
without rewriting an experiment or a Terrine Design. The comparison uses matched
DuckDB inputs and candidate builds, not released package compatibility.
