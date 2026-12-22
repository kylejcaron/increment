# Ossie import and export implementation plan

**Goal:** a metrics file can import sums, counts and ratios from an Ossie 0.3 model, and a catalog can export the same kinds back.

**Spec:** docs/development/ossie-adapter-design.md

Read the spec first; this plan does not repeat its rules.

| What would an analyst try? | What works today? | What will this plan do? | Why, or how will we check? |
|---|---|---|---|
| Import an Ossie sum, count or ratio | Hand-written metrics only | Add | Tasks 1, 2 |
| Attach a population to an imported measure | Hand-written only | Add | Task 1; values in Task 4 |
| Export formula metrics to Ossie | Malloy only | Add | Task 3; values in Task 4 |
| Use an imported metric in Terrine or Malloy | Hand-written only | Add; no change in either | Task 4 |
| Use an imported ratio, or a mean or conversion built on an imported measure, in an experiment | Hand-written only | Add | Task 5 |
| Averages, computed fields, multi-column keys, joins, population export, dbt files | Not available | Refuse with a route | Owner deferred them |
| Existing metrics files | Works | Keep unchanged | Existing package and conformance tests |

**Architecture:** the loader resolves an `import` block into ordinary declarations, then validates one `Catalog`, so consumers see nothing new. SQL parsing sits in one private module behind an optional extra. Export writes strings from the catalog and needs no parser.

**Tech stack:** Python 3.12+, Pydantic 2, PyYAML, sqlglot (`ossie` extra), pytest; Ossie's `ost` and validator in the conformance job only.

## Scope ledger

| Capability | Source | Confirmed? |
|---|---|---|
| Ossie before other sources | Owner: "ossie first, right?"; agreed | Yes |
| Import and export together | Owner: "should we do import an export at the same time based on the upcoming 0.3.0?"; later "go" | Yes |
| Users attach populations to imported measures in their own file | Owner: "how would users attach populations to imported measures?"; design offered, then "go" | Yes |
| `ANSI_SQL` opt-in; extra grouping columns; empty sums become 0 | Named in the offer the owner answered with "go" | Yes |
| Row counts where the user names the table | Named in the offer the owner answered with "go" | Yes |
| Leaving out averages | Owner chose "go" over "go with averages" | Yes |
| Leaving out joins, computed fields, multi-column keys, population export and a dbt reader | Listed as left out in the offer the owner answered with "go" | Yes |
| Use in Increment experiments | Existing approved contract: Increment reads this catalog. The offers the owner answered described "Increment setup" as remaining for users | Yes, as the purpose of the import |
| Leaving out medians, distinct counts and "import everything that works" | Medians and distinct counts were named to the owner as gaps; the last is agent-proposed | Shown to the owner with this plan |
| Supporting details: renaming in `use`, `row_key`, the dbt date check, `imported_files` | Agent-proposed to make the rows above safe | Shown to the owner with this plan |
| Publishing either package | Not requested | No; tracked separately |

## User path

**Practical?** The shortest complete file:

```yaml
version: 1
import:
  ossie: shop.ossie.yaml
  use: [average_order_value]
  datasets:
    orders:
      time: placed_at
      entities: {customer: customer}
      row_counts: [average_order_value]
```

The user types the file, the metric, the event time, the customer field, and the table that a bare row count counts. Ossie holds none of the last three as portable facts. An experiment then needs Increment's existing binding:

```yaml
metric_definitions:
  file: shop.metrics.yaml
  use: [average_order_value]
  sources: {orders: orders}
  measures: {average_order_value_numerator: order, average_order_value_denominator: order}
  metrics:
    average_order_value: {entity: customer, window_days: 14}
```

The metric name and entity are entered twice, and each ratio needs two operand bindings. Ten ratios need about 20 operand entries and 10 metric entries. Hand-written metrics have the same binding, but ratios can share operands there. Reducing this is a separate improvement to Increment's binding, not part of this plan.

**Conventional?** GrowthBook's `growthbook-dbt sync --entities customer=user_id --select …` asks for the same entity mapping and selection. Ours lives in a file because Increment has no server to sync to. GrowthBook reads event time from dbt; Ossie has no portable place for it.

**Worth it?** Each dataset line prevents a silent wrong answer: the wrong date, or the wrong customer.

## Global constraints

- Core runtime dependencies stay `pydantic` and `pyyaml`. The new extra is `ossie = ["sqlglot>=29,<30.18"]`. Tests pass on sqlglot 29 and on 30.17, which the package lock selects.
- `import increment_metrics` and `increment_metrics.ossie` work without sqlglot.
- Ossie version constant: `0.3.0.dev0`, at [apache/ossie](https://github.com/apache/ossie) commit `58478883eb6e9e2bd99dacda30a116de0c269cbb`. Its `core-spec/ossie-schema.json` lists every allowed key and `core-spec/spec.md` explains them. Real converter output comes from [apache/ossie-converters](https://github.com/apache/ossie-converters) at `fb84844e4a24c2db009b94573c3584e628661fc1`. No release task here.
- Refuse, never approximate. Every import error is a `CatalogError` with a file, line, stable code and next step.
- Public additions are exactly `increment_metrics.imported_files`, `increment_metrics.ossie.export_ossie` and `increment_metrics.ossie.OssieExportError`.
- Each task runs only: `uv run --project packages/metric-definitions ruff check packages/metric-definitions`, `uv run --directory packages/metric-definitions ty check`, `uv run --directory packages/metric-definitions tach check`, and its named test files. Task 5 runs `make lint`, `uv run ty check` and its named modules instead. Show each new test failing first.
- Wider checks run once per PR head in CI. If the work stays local, run them once on the final branch.

## Pull requests

- **PR A, Tasks 1–4:** the `increment-metrics` package. It can merge alone.
- **PR B, Task 5:** Increment's binding. Build and verify it on a branch stacked on A, because it proves the import works in an experiment before anything is published. **Do not open it yet.** It requires `increment-metrics>=0.1.0a2`, so an Increment release would not install until that version is on PyPI.

Two tracked follow-ups end the wait: publish the core once Ossie 0.3.0 is released, the tests pass against it and the owner approves; then rebase and open PR B.

Tasks run in order. Nothing runs in parallel, so no file or concept has two owners.

## Files

| File in `packages/metric-definitions/` | Responsibility |
|---|---|
| `src/increment_metrics/_document.py` (new) | Read YAML with locations; owns `CatalogError` |
| `src/increment_metrics/_ossie_sql.py` (new) | Only sqlglot user: expression text to a small typed form |
| `src/increment_metrics/_ossie_spec.py` (new) | Rules import and export share: version, name comparison, type mapping, reserved words. No sqlglot |
| `src/increment_metrics/_ossie_document.py` (new) | Read and validate an Ossie file |
| `src/increment_metrics/_ossie_import.py` (new) | `import` block and Ossie document to raw declarations |
| `src/increment_metrics/_export_error.py` (new) | The base class of both export errors |
| `src/increment_metrics/ossie.py` (new) | `export_ossie` |
| `src/increment_metrics/malloy.py` | `MalloyExportError` takes its shape from the shared base |
| `src/increment_metrics/loader.py` | Merge imported declarations; `imported_files` |
| `examples/shop/shop.ossie.yaml`, `examples/shop/imported.metrics.yaml` (new) | The shop as a dbt-style Ossie model, and a file that imports it |
| `tests/test_ossie.py` (new) | Import and export tables |
| `conformance/_ossie_shop.py` (new) | Runs an exported model in `ost` |

## Review focus

1. A field whose name differs from its column, and whose name is also another column: sums must read the field's column. Task 1.
2. The same amount summed twice with different filters in one ratio: the filter must stay on its own operand. Task 2.
3. A metric regenerated under a new name: the error names it and lists close matches. Task 1.
4. An Ossie file that uses YAML anchors, which PyYAML-based generators emit: it loads. Task 1.
5. An Ossie file inside a loaded Increment directory: never read as native definitions. Task 5.

---

### Task 1: Import sums and counts, with entities and populations

**Files:** create `_document.py`, `_ossie_spec.py`, `_ossie_sql.py`, `_ossie_import.py`, both shop example files, `tests/test_ossie.py`; modify `loader.py`, `__init__.py`, `tach.toml`, `pyproject.toml` (extra, version `0.1.0a2`, `sqlglot` in the dev group), both `uv.lock` files (the package's and the repository root's, which records this package's version), and the standalone test line in `.github/workflows/ci.yml`.

**Interfaces**

```python
# _document.py
class CatalogError(ValueError): ...  # moved unchanged; re-exported by loader and the package


@dataclass(frozen=True, slots=True)
class Document:
    path: Path
    data: object
    marks: Mapping[Location, Mark]

    def error(self, location: Location, code: str, detail: str) -> CatalogError: ...


def read_document(path: Path, *, aliases: bool = False) -> Document: ...


# _ossie_sql.py; every sqlglot import is inside a function
@dataclass(frozen=True, slots=True)
class FieldRef:
    dataset: str | None
    name: str
    quoted: bool
    physical: bool  # written as source.column


@dataclass(frozen=True, slots=True)
class Condition:
    field: FieldRef
    op: Literal["eq", "ne", "lt", "le", "gt", "ge", "in"]
    value: FilterValue
    literal: Literal["boolean", "string", "number", "date"]


@dataclass(frozen=True, slots=True)
class Aggregate:
    kind: Literal["sum", "count_field", "count_rows"]
    field: FieldRef | None
    conditions: tuple[Condition, ...] = ()
    names_table: bool = True  # False when only a FILTER mentions a dataset


@dataclass(frozen=True, slots=True)
class MetricRef:
    dataset: str
    name: str


class UnsupportedExpression(ValueError): ...  # str(exc) says what is unsupported


def parse_metric(sql: str) -> Expression: ...  # Aggregate | MetricRef | number | negation | binary
def parse_field(sql: str) -> str | None: ...  # the column, or None when computed
def parse_table(sql: str) -> str | None: ...  # dotted name without quotes, or None for a query


# _ossie_spec.py
VERSION = "0.3.0.dev0"
CATALOG_TYPES: Mapping[str, ValueType]  # Ossie datatype to catalog type


def name_key(name: str, *, quoted: bool = False) -> str: ...  # upper case unless quoted


# _ossie_import.py
class Declarations(NamedTuple):
    sources: dict[str, object]
    filters: dict[str, object]
    measures: dict[str, object]
    metrics: dict[str, object]


def resolve_import(block: object, declared_in: Document) -> Declarations: ...


# loader.py
def imported_files(path: str | Path) -> tuple[Path, ...]: ...
```

`imported_files` returns resolved paths, empty without `import`. It reads only the metrics file, so it works without sqlglot and when the Ossie file is missing.

`Condition` parsing and formulas arrive in Task 2; until then they raise `UnsupportedExpression`.

The three document shapes the reader must accept beyond the spec's examples:

```yaml
datasets:
- name: orders
  source: {kind: table, identifier: [shop_db, main, orders]}   # or 'shop_db.main.orders', or '"shop_db"."main"."orders"'
  fields:
  - name: amount
    expression: {nonportable_dialects: [{dialect: ANSI_SQL, expression: net_amount}]}
metrics:
- name: shipped_revenue
  expression: {sql: SUM(orders.amount)}
  nonportable_extensions: [{vendor_name: DBT, data: {agg_time_dimension: shipped_at}}]
```

- [ ] **Step 1: write the example files.** `shop.ossie.yaml` follows the converter's real output: `version: 0.3.0.dev0`, quoted sources such as `'"orders"'`, a `customer` field over `customer_id`, `is_time: true` on `placed_at`, no `datatype`, and model-level metrics. Entities are `{customer: customer}`, as in the spec. It defines datasets `orders`, `customers` and `buyers`. Metrics: `revenue`, `refunds`, `order_count` as `SUM(1)`, `web_revenue`, `store_refunds`, `average_order_value`, `net_revenue`, `web_revenue_per_order`, `revenue_less_store_refunds`. `imported.metrics.yaml` imports them and declares the shop's two populations, four population metrics and `scaled_net_revenue`, plus a native `channels` source.
- [ ] **Step 2: write the failing tests.** A `write(tmp_path, metric_sql, **settings)` helper builds a two-dataset model whose `amount` field reads the `net_amount` column, then calls `load()`.

```python
@pytest.mark.parametrize(
    ("sql", "measure"),
    [
        ("SUM(orders.amount)", {"source": "orders", "sum": "net_amount"}),
        ("sum(ORDERS.Amount)", {"source": "orders", "sum": "net_amount"}),
        ("COALESCE(SUM(orders.amount), 0)", {"source": "orders", "sum": "net_amount"}),
        ("COUNT(orders.order_id)", {"source": "orders", "count_rows": True}),
        ("COUNT(DISTINCT orders.order_id)", {"source": "orders", "count_rows": True}),
        (
            "SUM(CASE WHEN orders.order_id IS NOT NULL THEN 1 ELSE 0 END)",
            {"source": "orders", "count_rows": True},
        ),
    ],
)
# also runs once each with a dotted, a quoted and a structured table: table == "shop_db.main.orders"
def test_single_aggregate_becomes_a_measure(tmp_path, sql, measure): ...


def test_dataset_metric_reads_its_source_column(tmp_path):
    ...
    # datasets[].metrics "SUM(source.amount)" -> sum == "amount", not "net_amount"
    # datasets[].metrics "COUNT(*)" -> count_rows, without row_counts


def test_row_key_fills_in_a_missing_primary_key(tmp_path): ...


def test_population_attaches_to_an_imported_measure(tmp_path):
    ...
    # entities + populations + per_unit_mean and conversion load; the measure source has
    # entities == {"customer": "customer_id"}, time == "placed_at", row_key == "order_id"


def test_only_used_metrics_and_needed_fields_are_read(tmp_path):
    ...
    # an unparseable unused metric is ignored; dimensions == {} without a request,
    # and {"region": string} with dimensions: {region: string}


def test_use_map_renames_and_native_measures_share_an_imported_source(tmp_path): ...


@pytest.mark.parametrize(("change", "code"), [...])
def test_import_refusals_name_the_code_and_line(tmp_path, change, code): ...
```

Refusal rows: version `0.1.1` and `0.4.0` → `ossie_unsupported_version`; an unknown key in an Ossie dataset, and a missing or unreadable Ossie file, reported at `import.ossie` → `ossie_invalid_document`; an unknown key inside `import` → the existing `invalid_definition`; missing metric → `ossie_unknown_name`, with the close match in the message; `SUM(orders."amount")` against the unquoted field → `ossie_unknown_name`; `AVG(orders.amount)`, `COUNT(orders.amount)`, `COUNT(DISTINCT orders.customer)` and `COALESCE(SUM(orders.amount), 1)` → `ossie_unsupported_metric`; computed field and `SELECT` source → `ossie_unsupported_source`; no key, and a two-column key even with `row_key` set → `ossie_row_key_required` and `ossie_unsupported_source`; a native measure or source with an imported name, two unquoted metrics that differ only by case, and a metric named `yield` → `ossie_name_conflict`; a used column named `"Order Date"` → `ossie_unsupported_source`. Each asserts that `exc.path` is the file holding the offending name. Each also asserts `exc.code` and `exc.line`. One more row has a missing metric and then an unsupported one: the code and location are the first's, and the message names both.

Add three single tests: a file with a YAML anchor loads; `imported_files` returns the resolved path; and with sqlglot blocked in `sys.modules`, `load()` raises `ossie_extra_missing` naming `increment-metrics[ossie]`.

- [ ] **Step 3: run them and see them fail.** `uv run --project packages/metric-definitions pytest -q packages/metric-definitions/tests/test_ossie.py`. Expected: failures for unknown key `import`.
- [ ] **Step 4: move YAML reading into `_document.py`.** `loader.load` behaves as before. `aliases=True` is used only for the Ossie file. Run `tests/test_definitions.py`; expected: pass unchanged.
- [ ] **Step 5: implement the import.** Model the 0.3 document with private Pydantic classes that forbid unknown keys and keep metadata as `object`. Resolve names by comparing unquoted names in upper case and quoted names exactly. Insert every emitted name through one helper that refuses a duplicate, a Python keyword, or text that is not a valid catalog name or table, at its Ossie line. `Catalog` validation then cannot fail on imported text. In `load`, remove `import`, merge the declarations, refuse a name present on both sides, default the three required sections to empty, then validate `Catalog`.
- [ ] **Step 6: run both test files, on both parser versions.** Repeat the Step 3 command with `--with 'sqlglot==29.*'`. Expected: pass.
- [ ] **Step 7: extend the CI line** to run both test files with `--extra ossie`, then again with `--with 'sqlglot==29.*'`. Run `uv lock --check` in the package and at the root; expected: both current. Commit: `Import Ossie sums and counts into a metric catalog`.

### Task 2: Import filters, formulas and table-less counts

**Files:** modify `_ossie_sql.py`, `_ossie_import.py`, `tests/test_ossie.py`.

**Consumes:** Task 1's types. **Produces:** no new public names. Imported names follow the spec: `<metric>_numerator`, `<metric>_denominator`, `<metric>_1…`, `<measure>_filter`.

- [ ] **Step 1: write the failing tests.** Compare imported filters, measures and formulas as plain data.

```python
WEB = {"source": "orders", "conditions": [{"dimension": "channel", "op": "eq", "value": "web"}]}


@pytest.mark.parametrize(
    "sql",
    [
        "SUM(orders.amount) FILTER (WHERE orders.channel = 'web')",
        "SUM(CASE WHEN orders.channel = 'web' THEN orders.amount END)",
        "SUM(CASE WHEN (orders.channel = 'web') THEN orders.amount ELSE 0 END)",
    ],
)  # and COUNT(CASE WHEN orders.channel = 'web' THEN 1 END) gives the same filter on a count
def test_equivalent_conditions_become_one_filter(tmp_path, sql): ...  # filter == WEB


def test_ratio_keeps_each_filter_on_its_own_operand(tmp_path):
    ...
    # (SUM(CASE WHEN orders.channel = 'web' THEN orders.amount END)) / NULLIF(SUM(orders.amount), 0)
    # -> share_numerator filtered, share_denominator unfiltered, formula "/" of the two references


def test_other_formulas_number_distinct_operands(tmp_path):
    ...
    # "-(SUM(orders.amount) - 2 * COUNT(orders.order_id)) + SUM(orders.amount)" -> margin_1, margin_2 only


def test_dataset_metric_reference_expands(tmp_path):
    ...
    # "AGG(orders.revenue) / NULLIF(AGG(orders.order_count), 0)" equals the inline form


def test_row_counts_name_the_table_for_a_ratio(tmp_path):
    ...
    # "(SUM(orders.amount)) / NULLIF(SUM(1), 0)" with row_counts under orders


def test_conditions_infer_only_true_false_and_text(tmp_path):
    ...
    # bare field and "= true" -> boolean; "= 'web'" -> string; "IN ('web','app')" -> string


def test_number_and_date_conditions_use_the_declared_type(tmp_path):
    ...
    # ">= 20" typed by datatype Decimal or Float -> number, and by dimensions integer -> integer;
    # ">= DATE '2026-01-01'" on a Date field -> {"op": "ge", "value": "2026-01-01"}


def test_ansi_expressions_need_the_opt_in(tmp_path):
    ...
    # without dialect: ossie_dialect_required; with it: same catalog as portable sql;
    # portable sql wins when both exist
```

Add an accepted row: `SUM(CASE WHEN orders.is_food THEN 1 ELSE 0 END)` is a filtered `count_rows`. Add refusal rows: `use: [margin, margin_1]` and `use: [share, share_numerator]`, where the second is also a generated operand → `ossie_name_conflict`; `OR`, `COUNT(CASE WHEN orders.channel = 'web' THEN 1 ELSE 0 END)`, a condition on another dataset, `ROUND(...)`, `SUM(orders.amount) - NULLIF(SUM(orders.tax), 0)`, and a filter on a `DateTime`, `Time` or `Opaque` field → `ossie_unsupported_metric`; `>= 20` with no type, and a type that contradicts `datatype` → `ossie_type_required`; `SUM(1)` with no `row_counts`, `(SUM(1)) / NULLIF(SUM(1), 0)`, `COUNT(*) FILTER (WHERE orders.channel = 'web')` with no `row_counts`, one metric under two datasets, and a listed metric with no table-less count → `ossie_row_count_table`; a metric whose `DBT` extension has `agg_time_dimension` different from `time` → `ossie_time_conflict`.

- [ ] **Step 2: run and see them fail** with `ossie_unsupported_metric`, using Task 1's command.
- [ ] **Step 3: implement.** Turn an expression into aggregates first, then name them, then build the formula text with explicit parentheses for the existing formula parser. `x / NULLIF(y, 0)` becomes `x / y`.
- [ ] **Step 4: load the shop example.** Add `test_shop_import_matches_the_handwritten_shop`: for each metric in `metrics.yaml` that does not use a joined dimension, replace every operand with its source, column and conditions, and compare with the same metric in `imported.metrics.yaml`. Name this helper `arithmetic(catalog, metric)`; Task 3 reuses it.
- [ ] **Step 5: run `tests/test_ossie.py` on both parser versions.** Expected: pass. Commit: `Import Ossie filters, ratios and row counts`.

### Task 3: Export formula metrics to Ossie

**Files:** create `src/increment_metrics/ossie.py`; modify `_ossie_spec.py` (add `RESERVED: frozenset[str]`), `tests/test_ossie.py`, `tach.toml`.

**Produces**

```python
class OssieExportError(
    ExportError
):  # the base in _export_error.py, shared with MalloyExportError; target is "ossie"
    ...


def export_ossie(catalog: Catalog, *, name: str, metrics: Sequence[str]) -> str: ...
```

Codes: `ossie.invalid_selection`, `ossie.unknown_metric`, `ossie.unsupported_metric`, `ossie.name_collision`.

- [ ] **Step 1: write the failing tests.**

```python
def test_export_round_trips_the_shop_arithmetic(tmp_path):
    ...
    # export the five formula metrics, import with entities, time and channel: string,
    # compare arithmetic(...) for each metric; repeat with a number filter, a date filter
    # and the text "O'Brien", importing those without dimensions


def test_exported_document_keeps_its_shape():
    ...
    # each source is a dotted string; placed_at has is_time true and no datatype


@pytest.mark.parametrize(("change", "code"), [...])
def test_export_refuses_what_ossie_cannot_carry(change, code): ...
```

Refusal rows: a mean and a conversion, a filter on `channel_details.marketing_group`, a timestamp filter, and a constant formula → `ossie.unsupported_metric`; a dimension named `source`, a measure and dimension that differ only by case, and a dimension named `case` → `ossie.name_collision`; an empty selection → `ossie.invalid_selection`. Also assert the error survives `pickle` and `deepcopy`.

- [ ] **Step 2: run and see them fail** with a missing module.
- [ ] **Step 3: implement.** Build plain dictionaries and write them with `yaml.dump(..., Dumper=_Dumper, sort_keys=False)`, where `_Dumper` is a `SafeDumper` that also quotes strings that other YAML versions read as another type. Escape a quote in a string literal by doubling it. Write dates as `DATE '2026-01-01'`. Reserved words are the keyword tokens in Ossie's `core-spec/grammar/OssieExpression.g4` that `nonReservedWord` does not list; keep them in `_ossie_spec.RESERVED`. Take the version, types and name comparison from the same module. Do not import sqlglot.
- [ ] **Step 4: run `tests/test_ossie.py`.** Expected: pass. Commit: `Export metric catalogs to Ossie`.

### Task 4: Check values in Ossie, Malloy and Terrine

**Files:** create `conformance/_ossie_shop.py`; modify `conformance/test_three_consumers.py`, `conformance/versions.json`, `conformance/README.md`, `README.md`, `.github/workflows/shared-metric-conformance.yml`.

**Consumes:** `export_ossie`, `imported.metrics.yaml`.

- [ ] **Step 1: write the failing tests.** Give `_native` and `_malloy` a fixture-directory argument. The imported variant is a temporary directory with the shop's SQL, expected values and report, the Ossie file, and `imported.metrics.yaml` saved as `metrics.yaml`.

```python
def test_imported_shop_gives_the_known_answers(tmp_path, expected):
    ...
    # Malloy: fact, eligible and buyer totals, by_customer, only_c equal expected.json
    # Terrine: net_revenue, average_order_value, purchase_conversion per customer equal expected.json


def test_exported_shop_gives_the_known_answers_in_ossie(tmp_path, expected):
    ...
    # totals: average_order_value 40, net_revenue 105, web_revenue_per_order 80/3
    # store filter changed to a value with no rows: revenue_less_store_refunds == 120
    # after deleting all orders: average_order_value is None, net_revenue == 0
    # Ossie's validate.py exits 0 for the exported file
```

The report groups by `marketing_group`, a joined dimension the import does not carry, so the imported variant's report groups by `channel` instead, declared with `dimensions: {channel: string}`. Assert revenue 80 for `web` and 40 for `store`. Skip nothing else.

- [ ] **Step 2: write `_ossie_shop.py`.** It takes a model path, the SQL path, extra SQL and metric names. It loads the SQL and the model into an `ossie_ost.Session`, the runner behind `.ost` scripts, evaluates the metrics with the session's `executeJson` function, and prints the row as JSON. The runner lowers, expands and executes the query, and also catches a model named like a table's schema. Run it with `uv run --project "$OSSIE_CHECKOUT/ost" python`.
- [ ] **Step 3: pin Ossie.** Add `"ossie": {"commit": "58478883eb6e9e2bd99dacda30a116de0c269cbb"}` to `versions.json`. In the workflow, fetch it as Terrine is fetched, export `OSSIE_CHECKOUT`, and run the core tests with `--extra ossie`.
- [ ] **Step 4: run the job's steps locally** as `conformance/README.md` describes, then `pytest -q conformance/test_three_consumers.py`. Expected: all pass, including the four existing tests. If Terrine differs only on imported data, stop and record it; do not loosen the comparison.
- [ ] **Step 5: write the guide.** In `README.md`, add "Import from Ossie" with the spec's example, the three settings that most often matter (`row_counts`, `dialect`, `dimensions`), and the warning about dbt cumulative and mixed-date metrics. Add "Export to Ossie" and one row to the consumer table. Say `Catalog.model_json_schema()` describes a file without `import`. Use the phrase "imports sums, counts and ratios from Ossie 0.3".
- [ ] **Step 6: commit:** `Verify Ossie import and export against known answers`.

### Task 5: Use imported metrics in Increment experiments (PR B, not opened yet)

**Files:** modify `increment/semantics/shared.py`, `increment/semantics/loader.py`, `pyproject.toml` (`metric-definitions = ["increment-metrics[ossie]>=0.1.0a2,<0.2"]`), `uv.lock`, `tests/semantics/test_shared.py`, `docs/guides/data-model.md`, and `test_three_consumers.py` and `_increment_shop.py` in `packages/metric-definitions/conformance/`.

**Consumes:** `increment_metrics.imported_files(path) -> tuple[Path, ...]`; `CatalogError.code == "ossie_extra_missing"`.

**Produces**, in `shared.py`:

```python
class SharedFiles(NamedTuple):
    document: Path  # what bind_shared passes to md.load
    imported: tuple[Path, ...]


def shared_files(raw: object, path: Path, root: Path) -> SharedFiles: ...
```

Every path is confined to `root`. It replaces `shared_path` in both `_directory_includes` and `bind_shared`, before `md.load`, so directory and single-file loads share one rule.

- [ ] **Step 1: write the failing tests** in `test_shared.py`. An `imported_files_fixture` puts `shop.ossie.yaml` beside a metrics file that imports `aov`, with native bindings for `aov_numerator` and `aov_denominator`.

```python
def test_imported_ratio_binds_like_the_handwritten_ratio(...): ...
    # load(directory).metric("aov") equals the native metric from the hand-written file

def test_ossie_file_outside_the_directory_is_refused(...): ...
    # load(directory) and load(file): definition.shared.include; the route says to copy the file in
def test_missing_ossie_parser_refuses_with_an_install_route(...): ...
    # sqlglot blocked: definition.shared.include, route contains "increment[metric-definitions]"

@pytest.mark.integration
def test_offline_catalog_tracks_used_ossie_metrics(...): ...
    # editing an unused Ossie metric: loads; changing the used filter value: kernel.definitions.catalog_stale
```

- [ ] **Step 2: run and see them fail.** `make test TESTS=tests/semantics/test_shared.py`. The first fails because the Ossie file is read as native definitions.
- [ ] **Step 3: implement.** Give `_refuse_include` a `route` keyword, defaulting to today's text. Use the install route for a missing package and for `ossie_extra_missing`. Convert `CatalogError` and `OSError` from `imported_files` the way `bind_shared` already does, through one shared helper. Reuse the existing refusal codes.
- [ ] **Step 4: run** `make test TESTS=tests/semantics/test_shared.py`, `make test TESTS=tests/test_consumer_standard.py`, `make lint`, `uv run ty check`, `uv run python scripts/render_error_codes.py --check` and, after Step 6, `make test-doc-snippets`. Once on the finished branch, run `INCREMENT_PARITY_MATRIX=full make test TESTS=tests/test_parity_matrix.py::test_runnable_preserves_preflight_refusals`, which refusal changes require. Expected: pass.
- [ ] **Step 5: add Increment to the imported conformance test.** `_increment_shop.py` copies the metrics file and everything `imported_files` returns, and takes its `measures` binding as an argument. The imported variant binds `average_order_value_numerator`, `average_order_value_denominator`, `web_revenue_per_order_numerator` and `web_revenue_per_order_denominator` to `ordered`; the hand-written binding is unchanged. Assert both ratios against `expected.json`.
- [ ] **Step 6: extend the Metrics section of `data-model.md`** with a short import example, the operand names to bind, a note that moving from a hand-written ratio changes its `measures` keys, and one job that generates the Ossie file and copies it in. Commit: `Bind imported Ossie metrics to experiments`.

## Before a PR opens

Run the branch review against the PR's base and resolve its findings. Then a fresh reader follows only the guide and records every fact they enter twice.

- **PR A:** from `README.md`, import one ratio and one per-customer mean, then export the ratio.
- **PR B:** from `README.md` and `data-model.md`, use both in an experiment.
