# Verify shared metric definitions

Run this check when changing how Increment, Terrine, or the Malloy exporter reads the shared YAML, or how metrics are imported from or exported to Ossie. It uses the single [shop fixture](../examples/shop/): three customers, three orders, two operand-specific filters, and an explicit coverage interval. This checks candidate source builds on DuckDB, not compatibility of released packages or other warehouses.

## Run the candidate comparison

From the Increment checkout, set `TERRINE_CHECKOUT` to a Terrine checkout and `OSSIE_CHECKOUT` to an [Ossie](https://github.com/apache/ossie) checkout, each at its commit in `versions.json`. Install the locked dependencies, then install **the same built core wheel** into the Increment and Terrine environments.

```sh
core="$PWD/packages/metric-definitions"
receipt="$core/conformance/versions.json"
test "$(git -C "$TERRINE_CHECKOUT" rev-parse HEAD)" = "$(jq -r '.terrine.commit' "$receipt")"
export OSSIE_CHECKOUT
test "$(git -C "$OSSIE_CHECKOUT" rev-parse HEAD)" = "$(jq -r '.ossie.commit' "$receipt")"
python_version=$(jq -r '.python' "$receipt")
uv sync --locked --python "$python_version" --extra demo
uv sync --project "$TERRINE_CHECKOUT" --locked --python "$python_version" --extra duckdb --extra metric-definitions
uv sync --project "$OSSIE_CHECKOUT/ost" --locked --python "$python_version"
wheel_dir=$(mktemp -d)
SOURCE_DATE_EPOCH=$(jq -r '.core.source_date_epoch' "$receipt") \
  uv build --directory "$core" --wheel --out-dir "$wheel_dir"
sha256sum "$wheel_dir"/*.whl
export INCREMENT_PYTHON="$PWD/.venv/bin/python"
export TERRINE_PYTHON="$TERRINE_CHECKOUT/.venv/bin/python"
uv pip install --no-deps --reinstall-package increment-metrics --python "$INCREMENT_PYTHON" "$wheel_dir"/*.whl
uv pip install --no-deps --reinstall-package increment-metrics --python "$TERRINE_PYTHON" "$wheel_dir"/*.whl
node_version=$(jq -r '.malloy.node' "$receipt")
npm exec --yes --package="node@$node_version" --package=npm@10.9.4 -- npm ci --prefix "$core/conformance/malloy"
MALLOY_NODE=$(npm exec --yes --package="node@$node_version" -- which node)
export MALLOY_NODE
uv run --project "$core" --locked --python "$python_version" --extra ossie pytest -q "$core/conformance/test_three_consumers.py"
```

Each consumer runs in its own process, as does Ossie's `ost` engine. The suite fails rather than skipping a missing runtime. The Malloy runner checks keys and runs the report on the same read-only database connection. Increment loads the shared file through a `metric_definitions:` block and answers with `Exposures.units()`: one row per customer, with both parts of each ratio and the value of each mean and conversion. Customer C counts as zero because the orders are said to be complete for the whole window.

## What must agree

| Request | Known answer |
|---|---|
| Revenue and order counts at the same customer and window | A: `(60, 2)`; B: `(60, 1)`; C: `(0, 0)` |
| Average order value at the reporting grain | `120 / 3 = 40`, not the average of 30 and 60 |
| Web revenue per all orders | `80 / 3`; the web filter does not restrict the denominator |
| Net revenue and purchase conversion | Net 105; 2 of 3 eligible customers purchased |
| Customer C without orders, with complete coverage | Undefined AOV; not zero |
| Revenue less store refunds when no refund matches the filter | The full revenue, 120; not undefined |

An event exactly at the noon anchor is a separate **unmatched** case. Terrine's `[start, end)` window counts three A orders; Increment counts only what follows the exposure, so two. The windows also end at different times: Terrine's after 24 hours, Increment's with the calendar day. No order lies between the two. When coverage ends before the requested window, Terrine retains all three customers and reports null with `incomplete_coverage`. An Increment experiment refuses `net_revenue`, which is no ratio of two sums; the other two still calculate it.

The shop is also written as an [Ossie model](../examples/shop/shop.ossie.yaml) in the form that Ossie's dbt converter produces. Increment, Terrine and Malloy must give the same answers from the [metrics file that imports it](../examples/shop/imported.metrics.yaml). In the other direction, `ost` must give them from the exported shop, and Ossie's `validate.py` must accept that file.

The three-customer fixture does not validate statistical inference. Increment's own `tests/test_shared_metrics.py` compares shared metrics with the same ones written natively, on 90 customers and with the intervals. Terrine's pinned bridge check runs separately against released Increment `0.1.0a2`.

| Consumer path | Compared in the shop fixture | Refused or kept native |
|---|---|---|
| Increment `incr.warehouse.load` → `Exposures.units()` | Order-value and web-only revenue ratios with their parts, revenue per customer, purchase conversion | Any other formula is refused; arms, days and the plan stay native |
| Terrine `Model.from_metric_definitions` → `Design.build` | Named formulas, ratios, means, conversion, empty and incomplete outcomes | Snapshot and readiness rules stay native |
| Malloy `export_malloy` → handwritten report | Customer grouping, ratios, arithmetic, eligible and buyer conversion | Only groupings defined for every operand; no import of Malloy definitions |
| `export_ossie` → Ossie's `ost` engine and validator | Named formulas over all rows, a filter without matches, no orders at all | Per-unit means and conversions refuse; other Ossie converters are not tested |

## Move an existing definition

| Field or behavior | Where it belongs |
|---|---|
| Table, row identifier, entity columns, event time, typed dimension, simple filter, sum/count, or arithmetic | Shared YAML when the consumer can represent it |
| Eligible denominator for a mean or conversion | Explicit shared roster; the native binding must identify that roster |
| Arms, trigger, plan, method and the days after exposure | Increment's own definitions, with a `metric_definitions:` block for the shared metrics |
| Native source SQL, historical dimensions, unit roster bounds, window and snapshot design, readiness | Existing Terrine bindings and Design; use `Model.from_metric_definitions` for portable definitions |
| Increment 0.1 YAML or SDK objects used by Terrine | Keep `Model.from_increment` and Increment 0.1; it does not work with 0.2 |
| Browser/report grouping and custom query layout | Handwritten Malloy report importing generated fields; generation does not overwrite the report |

For AOV, move the formula and its revenue/count operands into the shared file. Keep the experiment's plan and the source of its orders in [Increment's own definitions](../../../examples/realistic_demo/definitions/metrics.yaml); the block there binds the shared revenue and count to the fact `order`. In Terrine, change the model constructor, not the existing `Design` or window. For a Malloy report, export `generated.malloy` beside the [handwritten report](../examples/shop/report.malloy) and import it. Keep other native definitions in place when their semantics don't fit the shared format.

`versions.json` records the tested revisions of Terrine and Ossie, dependency versions and the wheel hash. Increment comes from the checkout, with the versions in its `uv.lock`. CI builds the wheel from the checkout under test and logs its hash; the recorded hash identifies the candidate used for these results. A registry install and a new report against the released artifacts are separate checks.
