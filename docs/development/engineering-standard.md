# Engineering standard

**1. Purpose.** Open source first. Priority: valid statistics with published evidence; refusing instead of guessing; small, fast, readable. A later vendor product needs four seams now: a small promised API, a version stamp in every saved file, one provenance record per run, structured errors; not certified arithmetic, per-site codes, old-format readers or content digests.

**2. Tiers.**

| Tier | Covers | Sufficient evidence |
|---|---|---|
| 1 Validity | Every number a decision reads | Reference and simulation study (rule 5) |
| 2 Contract | Inputs, errors, saved files, default frame, promised names | One table row per behaviour |
| 3 Ordinary | Everything else | It works |

**3. Operating range.**

| Quantity | Range |
|---|---|
| Declared alpha | 1e-6 to 0.5 |
| Smallest tail after sidedness, multiplicity and looks | at least 1e-10 |
| Units per arm | 2 to 1e9; finite-sample binomial routes to 1e8 |
| Degrees of freedom | at least 1 |
| Arm mean and sd | \|mean\| ≤ 1e30; sd 0 or 1e-30 to 1e30; \|mean\|/sd ≤ 1e12 |
| Metrics, arms, looks | 10,000; 100; 10,000 (planning 256) |

Outside it nothing is computed, under one code, `out_of_range`, naming field, value and bound: a refusal when the value is declared, an unavailable row when found in data. P-values below 1e-15 carry no accuracy claim. Code, tests and findings concerning only values outside the range are deleted or closed.

**4. Numbers.** Inside the range, results agree to 1e-9 relative with a third-party tool or the same formula at 50 digits; iterative solvers to 1e-6; planned power within 0.02 of simulated runtime power. Arithmetic is float64 with SciPy: moments centred on a shared pivot and merged by addition, never raw sums of squares; tails from `sf`, `isf`, `logsf`, never `1 - alpha`. Exact integers are for counts and finite-sample enumeration. `Fraction`, `Decimal` and interval arithmetic live only in reference generators.

**5. Supported or experimental.**

- A textbook method (Welch t, delta method for ratios and relative lift, two-proportion intervals, regression adjustment, Benjamini-Hochberg) is supported once its numbers match an independent implementation (R, SciPy or statsmodels) on a few frozen cases at 1e-9. The tables in `tests/` are those cases.
- A construction with no outside reference (the package's own sequential boundaries, the exact risk-ratio set, mixed-covariate CUPED, switchback inference) is labelled experimental until one simulation check of its error rate has been run and published.
- Known small-sample limits are documented in the method's guide. Simulation runs on demand with `python -m validation <topic>`, and its figures are the ones the docs print; the bare command prints saved numbers beside other tools' and gates nothing.

**6. Defaults.** The default is the usual convention of the field wherever its simulation study passes. A stricter guarantee is a named option (`finite_sample`, `exact`) documented with its measured cost in width, power or seconds.

**7. Errors.** `IncrementError` has six public subclasses: `InvalidArgument`, `InvalidDefinition`, `InvalidData`, `Unsupported`, `OutOfRange`, `StaleArtifact`. At most 50 stable codes, one per hazard on every entry point. A refusal carries `code`, `field`, `value`, `allowed`, `route` (the call that works) and `reason` (a short token); wording is unpromised. A broken internal invariant raises `InternalError`: no code, no catalogue entry, no test.

**8. Identity.** A result is identified by specification hash, data snapshot identifier and package version, in one provenance record. Results are compared by tolerance; computed floats are never hashed. One digest stays because a guarantee depends on it: the sequential registration-and-data-prefix digest, over typed inputs.

**9. Persistence.** Before 1.0 a release reads only the format it writes; any other file raises `StaleArtifact` naming the release to pin or the call to re-run. From 1.0: semantic versioning; files and in-flight sequential checkpoints written by 1.x open in every later 1.x.

**10. Public surface.** Promised: `analyze` and what it takes, the result types, the three planning solvers and the error classes, about 30 names. The rest is experimental. `to_frame()` returns at most 12 columns; the rest is `to_frame(detail="full")`.

**11. Felt properties.** On a laptop: `analyze` on 1,000,000 rows and 10 metrics, and any planning call, 2 seconds; any documented example 10 seconds; a rendered report 2 MB. A documented call over budget is a defect of the same standing as a wrong number.

**12. Tests.** Tier 1: one fast table per method against its frozen reference; simulation studies run on demand. Tier 2: one row per code, saved file and entry point. Tier 3: rows through public calls where a realistic regression would reach a user. Never test private structure, wording, exact bits or `InternalError`. Fast lane two minutes; removing a test needs one line on what it missed.
