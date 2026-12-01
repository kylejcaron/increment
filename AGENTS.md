<!-- BEGIN KATA (managed by `kata init --with-agents`) -->
## kata issue tracker

This project uses [kata](https://github.com/kenn-io/kata) as its shared issue
ledger. Run `kata quickstart` at the start of each session for the full agent
contract. The short version:

- Search before creating: `kata search "<keywords>" --agent`.
- Prefer updating existing issues over duplicates (`kata comment`, `kata label add`, `kata edit`).
- Default to `--agent` for ordinary reads and mutations; use `--json` only when a script needs structured data.
- Close only verified work: `kata close <ref> --done --message "<scope + verification>" --commit <sha>`.
- If work is incomplete, label `needs-review` and comment what remains rather than closing.
- Never `kata delete` or `kata purge` without explicit user authorization.

## kata work.* conventions (agent orchestration)

When working a kata-tracked issue, keep its `work.*` metadata truthful:

- On claim/start: `kata meta set <ref> work.attention ok`; if the work has a
  dedicated branch, stamp it once with `kata meta set <ref> work.branch <branch>`.
- Signal live state: `kata meta set <ref> work.attention stuck|needs-human|ok`
  plus a one-line `work.attention_msg` saying why. Raise `stuck` when you cannot
  proceed, `needs-human` when you want review; clear back to `ok` when unblocked.
- Never stop with the signal stale: close the issue, or leave the attention
  pair reflecting the hand-off.
- Coordinators read `work.*` on issues they delegated; only the working agent
  writes them. `work.*` on closed issues is meaningless.
<!-- END KATA -->

## Terminal orchestration

- In a Rex session, use Rex only; do not invoke Orca CLI, automation, or GUI tools unless the owner explicitly requests Orca. Inherited environment variables and workspace paths are not authorization.
- Reuse existing panes. Do not create windows, tabs, or splits for commands, retries, tests, reviews, or launched processes without an explicit owner request.
- One session owner controls terminal layout; every launched process receives the same restrictions and a launcher guard rejecting Orca and terminal-creation commands.
- If existing exited command panes cannot be reused, use captured tool output rather than creating more panes. Do not close panes, clear scrollback, or send input to an active command without permission.

# Contributor guidelines

Increment turns experiment data into decisions. Six public builder routes load
data (`from_frame(shape="summary")`, `from_frame(shape="panel")`,
`from_switchback_frame`, `from_definitions`, `from_unit_day_artifact`,
`from_moments`), each returning an experiment and its reader; `run(experiment,
reader)` executes them; one evidence layer answers typed requests; estimators
compute from data; readouts assemble results. A new method should touch an
estimator, the evidence request it needs, the parity matrix and a guide — not
every loader.

## Layers

| Layer | Owns | Must not |
|---|---|---|
| `increment/semantics/` | Pydantic declarations of experiments, metrics, designs, plans | import Ibis or SQLGlot (`loader.py` may import SQLGlot lazily to validate SQL) |
| `increment/query/` | Warehouse relations, SQL builders, Ibis sessions, artifacts | hold statistical logic |
| `increment/frame.py`, `increment/_frame_*.py` | Narwhals dataframe loaders and reducers | import Ibis or `increment.query` |
| Evidence layer: `increment/_evidence_types.py` (leaf request/result types), `increment/_source_types.py` (declarations and provider protocol), `increment/_evidence_refusals.py` (declaration validation), and acquisition in `increment/readouts/_evidence.py` plus `increment/_evidence_loaders.py` (when present) | Typed evidence requests, loader capability declarations, refusals, digests | compute estimates |
| `increment/estimation/` | Estimators and inference on data values | call a source, construct a query, or branch on loader kind |
| `increment/readouts/` (except `readouts/_evidence.py` and the lower `increment/_evidence_loaders.py` acquisition layer), `increment/breakout/`, `increment/_day_axis.py` | Assemble results from evidence | call source methods or probe a source with `isinstance`/`getattr`/`hasattr` |
| `increment/power/` | Sample size, power and MDE solvers | access a warehouse |
| `calibration/` | Certification campaigns | be collected by a bare `pytest` |

- Statistics code receives data (rows, moments, fitted evidence), never a source object. Evidence acquisition lives only in `increment/readouts/_evidence.py` and `increment/_evidence_loaders.py` when present. The public builders and `run` (`builders.py`, `_run.py`), the `workflows`, `query`, `artifacts` and `dashboard` functions, `cate.py::estimate_cate`, and the named estimation facades validate and delegate; they do not introduce a second acquisition path. Custom sources MUST declare `EvidenceCapabilities` or implement the public `EvidenceProvider` before reads. The boundary is enforced by `tests/test_evidence_boundary.py`.
- Each built-in loader declares what it can answer once through `evidence`; legacy plain attributes are private or derived from that declaration. Refusals are validated against declaration data before any read. `tests/test_evidence_capabilities.py` pins the declaration contract. One hazard, one code, on every constructor. Raise the registered `RefusalSpec`; `tests/test_refusal_uniqueness.py::test_each_evidence_hazard_has_one_code_on_every_constructor` enforces the public-constructor contract; never add a per-loader variant of an existing hazard.
- `tach check` enforces module dependencies; add one only where the table allows.
- Any Ibis SQL backend is supported; DuckDB, PostgreSQL, Snowflake and BigQuery
  are verified by the execution suites under `integration/warehouse_execution/`.
  A branch on the backend name sits beside a portable Ibis default on the same
  path. A refusal on backend name alone is allowed only where a guarantee
  cannot be established on an unverified backend (today: in-warehouse artifact
  digests). `tests/test_backend_portability.py` pins which dialects translate
  the analysis SQL.

## Planning a feature

Put a scope table just below the plan's goal, before architecture or tasks.
If the plan already has a scope table, extend it rather than adding a second one.

| What would an analyst try? | What works today? | What will this plan do? | Why, or how will we check? |
|---|---|---|---|
| Name the feature combination and data source | Cite the capability matrix, guide or test | Add, change, keep, defer, or leave open | Name the check, reason for deferral, or decision needed |

Cover the requested path and nearby combinations an analyst would reasonably
expect, not every permutation. For a switchback schedule, distinguish a new
time split from comparing more than two versions; check dataframe and warehouse
support separately. Give existing behavior its own row when it must keep
working. Link deferred work to an existing issue if there is one. A row makes
a decision visible; it does not authorize extra work.

## Making a change

- Find the owner first: estimators in `estimation/`, loaders in `frame.py`,
  `query/` and `sources.py`, assembly in `readouts/`. Editing all three usually
  means a value is being threaded through layers; pass a typed object instead
  of adding parameters.
- A new method or design states the evidence it requests and classifies its
  interaction with CUPED, ratio metrics, clustering, sequential inference,
  winsorization, breakouts and multiplicity as supported, source-limited,
  construction-limited, not-expressible, unfinished or unsound (mathematically
  invalid, with its derivation) — the parity matrix's vocabulary
  (`tests/parity_harness/matrix.py`). The matrix and the recorded
  consumer contracts are the capability record;
  `docs/reference/capabilities-by-entry-point.md` and
  `docs/guides/compatibility.md` are rendered from them
  (`scripts/render_capability_table.py`, `scripts/render_compatibility.py`),
  never edited by hand.
- Under sequential inference a transform, threshold or coefficient is admissible
  only when it is fixed before each observation arrives or an established
  construction accounts for its estimation.
- From 1.0.0, clean cutovers apply only to private code. Changes to promised
  public contracts require a deprecation warning and a removal release in the
  next major version; record both in release notes.
- Removing a capability removes it everywhere it is produced, planned,
  validated, serialized or documented, in one change.

## Public API, outputs and refusals

- Public inputs describe experiments, metrics and decisions; they do not expose
  proof obligations or tuning knobs. Derive defaults; keep assumptions and the
  strength of guarantees explicit.
- An unsupported request refuses before data is read with a `CodedError`
  carrying a stable package-wide code and immutable structured context, and
  names a route forward when one exists. Refusals survive pickle and deepcopy.
  Exception: when Ibis cannot translate a query for an unverified backend,
  `increment/_compile_gaps.py` raises `query.backend.operation_unsupported`
  where that query is reached, which may be after earlier reads.
- Every requested cell is a result or an unavailable row that keeps its
  identity and exact reason. `assigned` and `triggered` populations and
  multiplicity status stay distinct through filtering. Priors never change
  sampling inference.
- User-facing strings — refusal templates, reprs, warnings, README, guides —
  are written for an analyst who has not read the guides; internal vocabulary
  stays internal; a term is allowed only where a guide defines it. Every promised
  namespace has a section with one user task per name in `tests/public_exports.txt`
  (and public parameter spellings in `tests/public_parameters.txt` where that
  inventory exists); `tests/test_consumer_standard.py` enforces the inventories and the
  vocabulary check. A term a guide defines for users is listed with that
  guide in `tests/consumer_jargon.txt`; existing occurrences are counted per
  file in `tests/consumer_jargon_baseline.txt`, and those counts may fall but
  never grow. A change to a promised export is an API cutover recorded in
  release notes; documentation imports only names in that manifest.
- Dashboards and rendered reports show values, labels and short statuses.
  A number cell holds only the number and its interval; the column heading,
  or the row label when rows differ, names the unit once. Source, inventory
  and version identifiers, digests and raw timestamps appear only in the
  provenance disclosure; method and adjustment explanations appear only in
  the methods disclosure or a guide. Instants render as `YYYY-MM-DD HH:MM UTC`.
  `tests/test_dashboard_interaction_tables.py` and
  `tests/js/dashboard_interaction_discovery.test.mjs` enforce this on rendered
  interaction output; extend them when adding a rendered view.

## Numbers

- Planning and runtime, or dataframe and query, derive the same quantity
  independently; an equivalence test at matched inputs pins them.
- Small probabilities use survival or log-tail functions; never recover a tail
  as `1 - alpha`.
- Aggregates use centered, mergeable moments with overflow-safe cross terms and
  are tested at large offsets, neighboring floats, reordered input and merged
  partitions. Outside a realistic range, refuse with a code.
- An unavailable number travels as a numeric null with its exact reason through
  schemas, serialization and fixtures.
- Portable or hashed formats define collection order, tuple encoding, aliases,
  duplicates and runtime-only values.
- Read-only SQL is parsed in the executing dialect and rejected when safety
  cannot be established.
- A change that can move a published number cites the pinned baseline
  (`tests/fixtures/parity_baseline.json`) and the contract it verifies.

## Tests

- A test exists to fail when the code is wrong. Assert contracts: codes,
  tolerances, invariants, parity. Never wording, private wiring or exact bits
  where a tolerance defines the contract.
- Test each behavior once, on plain data or one constructor. Cross-constructor
  equality is the parity matrix's job (`tests/test_parity_matrix.py`); add a
  scenario to `tests/parity_harness/cases.py` only for a shape the matrix axes
  cannot express.
- Markers: unmarked tests are unit tests (no DuckDB, processes or sockets;
  `tests/_unit_boundary.py` enforces this); `integration` marks component,
  query, UI and subprocess boundaries; `slow` marks expensive work;
  `parameter_recovery` and `numerical_certification` mark scientific checks and
  are always also `slow`; `exhaustive` marks complete cross-source grids outside
  the every-PR covering subset, is always also `slow`, and runs in its own gate
  (`make test-exhaustive`); `examples` marks notebooks. A `parametrize` past
  twelve items becomes boundary cases plus a Hypothesis property or carries
  `@pytest.mark.grid("<reason>")`.
- Tests are independent under xdist; modules that touch a shared path use
  `pytest.mark.xdist_group("<name>")`. Unit tests never use the network or a
  live warehouse; live checks live under `integration/warehouse_execution/`.
- A new test is shown failing first (a one-line break in the code under test or
  a detached worktree at the base, never `git stash`). Expected values come
  from the specification, not from running the implementation.
- Commands: `make test TESTS=<nodeid>` while editing; before committing,
  `make lint`, `uv run ty check` and the test modules the change touches
  (`make test TESTS=<paths>`). CI is the gate: every PR runs the fast tier,
  and the slow tier once the `ready-to-merge` label is added; `ci-ok` fails
  until a slow tier the change needs has passed, so add the label when the
  fast tier is green. Work kept local with no CI runs
  `make test-affected BASE=<base-sha>` and the same with `TIER=slow` once on
  its integrated head, never in each parallel worktree. `make check` (full
  fast and slow tiers) runs at most once per pushed head, never again on an
  unchanged tree. Collected-item growth needs a `tests: +N items — reason`
  line in the PR body; removing or weakening tests needs the
  `test-reduction-approved` label. Mutation evidence comes from
  `scripts/mutation_campaign.py`, nightly or on demand, never per push.
- The affected selection misses two checks. When imports reachable from
  warehouse compilation change, regenerate the record with
  `scripts/trace_compile_dependencies.py` and run
  `tests/test_warehouse_compile_registry.py::test_recorded_compile_dependencies_are_current`;
  when README or docs change, run `make test-doc-snippets`.
- A change to refusals, scopes or breakout selection runs
  `tests/test_parity_matrix.py::test_runnable_preserves_preflight_refusals`
  in the full scope (`INCREMENT_PARITY_MATRIX=full make test TESTS=<that node ID>`):
  `runnable()` and `run()` report the same code and context. Run it once per
  integrated head (before pushing, or on the integration branch of local-only
  work), not in each parallel worktree. CI runs that scope on a PR only when
  the change reaches the exhaustive gate's paths
  (`scripts/certification_ci_changes.py`), and nightly. A new or changed
  hazard regenerates `tests/parity_harness/preflight_hazards.json` with
  `scripts/record_preflight_hazards.py`.
- Tests never pass `examples/definitions` to a builder: builders write a
  catalog file beside the definitions and `tests/conftest.py` then fails the
  session. Use the `example_definitions` fixture.
- A new module gets an entry in both `tach.toml` and `tests/layer_map.toml`.
- Experiment canonical JSON and hashes are pinned: an executor signature change
  must leave `analysis_context["operation_parameters"]` unchanged; compare a
  builder's `experiment.to_json()` before and after.
- A failure under contention is rerun alone before it is called a flake
  (`uv run --no-sync python -m scripts.test_slots -- make test TESTS=<nodeid>`);
  never widen a tolerance, timeout or threshold to pass. When Hypothesis finds
  a failure, add its shrunk case as an `@example` before changing code; never
  lower `max_examples`.

## Documentation

- Generated pages are regenerated, never edited: the capability page and the
  compatibility reference. `nox -s docs` builds the site;
  `scripts/check_doc_references.py --check` verifies references.
- Guides explain what a result means and what was assumed. Limitations record
  only what is inherent to a source, a construction or statistical validity;
  missing implementation goes in the issue tracker.
- Comments and docstrings stay short and evergreen: keep derivations and
  assumptions, drop narration (`make audit-verbosity`). `make fmt` formats;
  `make lint` runs ruff, tach, pydoclint and vulture.

## Working with others

- Work in a worktree on a branch. Record its absolute path, base commit and
  verification commands in the issue ledger; use absolute paths in every
  command. Do not overwrite another writer's dirty work; one writer per shared
  schema or wire format.
- A relative path resolves against the session's directory, which may be a
  different worktree; edit and run commands with absolute paths only.
- Planning and report directories such as `.superpowers/` are gitignored;
  never force-add them.
- If the pre-push hook passes but git exits 141, push the identical head again
  with `--no-verify` and confirm it with `git ls-remote`.
- Avoid stacking pull requests that edit the same files (`tach.toml`,
  `docs/api.md`, shared test helpers); each merge forces a rebase and a fresh
  CI run of the next one.
- Every PR gets a human diff read. Statistical, numerical and wire-format
  changes get domain review; security-sensitive boundaries get a security
  review. Review tooling and handoff mechanics are in `CONTRIBUTING.md`.
- Commit messages, code and documentation describe the change in product
  terms.
