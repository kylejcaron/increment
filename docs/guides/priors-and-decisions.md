# Priors and Bayesian decisions

A sampling result describes the observed effect and its uncertainty without
a prior. A posterior combines a prior with a working model for the data.
Use `run(prior=...)` when you want posterior probabilities as well as the
sampling result; it never changes `lift`, its confidence interval,
`p_value()` or `stat_sig()`.

## Run and read a posterior

This complete example declares a skeptical prior directly on relative lift:
mean zero and standard deviation 10%. Revenue is measured per user, and an
increase is favorable.

```python
import polars as pl
import increment
from increment.estimators import Normal, RelativeLiftPrior

df = pl.DataFrame(
    {
        "user_id": [f"u{i}" for i in range(40)],
        "variant": ["control"] * 20 + ["treatment"] * 20,
        "revenue": [8.0, 12.0] * 10 + [10.0, 14.0] * 10,
    }
)
experiment, reader = increment.from_frame(
    df,
    shape="summary",
    unit="user_id",
    group="variant",
    control="control",
    metrics=[increment.MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
)
prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))
row = next(iter(increment.run(experiment, reader, prior=prior).readout()))
print(f"sampling lift: {row.require_lift().value:+.1%}")
if row.posterior_available:
    print(f"posterior median: {row.posterior_estimate:+.1%}")
    print(f"posterior interval: [{row.posterior_lb:+.1%}, {row.posterior_ub:+.1%}]")
    print(f"probability of an increase: {row.chance_to_beat():.1%}")
else:
    print(row.posterior_reason_code, row.posterior_reason_context)
```

<!-- output -->
```text
sampling lift: +20.0%
posterior median: +13.2%
posterior interval: [+1.8%, +24.6%]
probability of an increase: 98.8%
```

Control averages 10 and treatment 12, so the sampling lift is +20%.
The skeptical prior pulls the posterior median to +13.2%, with a 98.8%
probability of an increase **under that prior and working model**.
The posterior interval is not another confidence interval, and 98.8% is not
a sampling significance verdict. The published posterior estimate is its
median, which need not equal its mean for an asymmetric mixture.

!!! warning "An available posterior is not a calibration guarantee"
    This uses a Normal working likelihood with estimated uncertainty.
    Skew, sparse events, a noisy baseline and dependence between the estimate
    and its SE can affect posterior calibration. Informative-prior intervals
    need not have 95% repeated-sampling coverage at every fixed true effect.
    See [the approximation and its measured limits](../reference/bayesian-results.md#availability-replay-and-approximation).

## `RelativeLiftPrior`: specify fractional relative lift

`RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))` means a prior on
the relative change itself. `0.10` is 10%, **not** ten percentage points of a
conversion rate, and **not** a Normal prior on log lift.

The wrapper also accepts a zero-centered `StudentTPrior` or a `MixturePrior`.
Student-t `scale` is not its standard deviation; its `k` does not choose an
approximation for the wrapped posterior. Use the
[family declarations and formulas](../reference/bayesian-results.md#relativeliftprior-specify-fractional-relative-lift)
to choose them deliberately.

Neither the relative prior nor its posterior is truncated at -100%, and
losses are not capped at one. Mass below -100% is a limitation of this
approximation for nonnegative outcomes with a positive baseline. Signed
outcomes can have such effects, but the wrapper does not broaden admission
rules.

### What is updated

The likelihood describes the arithmetic treatment/control relative change,
not the mean of logged outcomes. The
[working-model formula](../reference/bayesian-results.md#what-is-updated)
defines its uncertainty and how each prior family is updated.

### Availability, replay and approximation

Check `posterior_available` and `posterior_reason_code` separately from
`sampling_available`. Sampling inference can be usable when the posterior
is unavailable. A failed probability or loss query can likewise leave the
posterior and other queries intact; unavailable is never zero probability.

Saved results replay their retained update, not a second update of the prior.
See [saved-state and query contracts](../reference/bayesian-results.md#availability-replay-and-approximation)
for JSON, frames, exports and trusted pickle.

## Historical evidence: predict the next true effect

Use comparable past experiments to learn a prior for the next experiment's
true effect. Pass each experiment's original estimate and its sampling
standard error, not an estimate already adjusted by another prior.

```python
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior

history = [
    ExperimentEffect("north", estimate=-0.03, standard_error=0.018),
    ExperimentEffect("south", estimate=0.04, standard_error=0.035),
    ExperimentEffect("west", estimate=0.105, standard_error=0.08),
]
prior = fit_treatment_effect_prior(history, prior_scale=0.12)
before = prior.summarize(threshold=0.025)
after = prior.update(ExperimentEffect("east", 0.07, 0.025), threshold=0.025)
```

With effects expressed as fractional lift, the model puts about 39% probability
on a true lift above 2.5% before seeing `east`, and 93% after. Both results also
report a 90% credible interval by default. `update` leaves the prior unchanged;
it does not change an Increment readout, its confidence interval, or its decision.

Choose `prior_scale` before looking at outcomes. It describes the plausible
size of the average effect and of the variation between experiments, in the
same units as the estimates. There is no minimum beyond one experiment and no
holdout requirement. With little history, check how much the answer changes
under other plausible scales.

The default assumes true effects are Normally distributed around a common
average. If unusually large gains or losses are more plausible in your
setting, compare with `effect_distribution="student_t"`:

```python
heavy_tailed_prior = fit_treatment_effect_prior(
    history, prior_scale=0.12, effect_distribution="student_t"
)
heavy_tailed_after = heavy_tailed_prior.update(
    ExperimentEffect("east", 0.07, 0.025), threshold=0.025
)
```

This changes the distribution of true effects, not how the model uses
sampling errors. The Student-t has four fixed degrees of freedom; the
historical data do not have to tell the model how heavy the tails are.

Include losses and inconclusive results, not just wins. Use independent studies
with the same metric, effect units, and arm direction, drawn from a setting where
you expect effects to vary in the same way. The API rejects repeated experiment
IDs, but it cannot verify comparability, shared data, or how the history was
selected. See the [model and comparability checklist](../reference/bayesian-results.md#historical-evidence-predict-the-next-true-effect).

See [reuse saved experiments](reuse-experiment-history.md) to build the history from original sampling estimates.

### Check a frozen prior on later experiments

Use this optional workflow if you want evidence that a learned Normal prior
predicts later experiment results better than a benchmark you declared in
advance. It is not a prerequisite for fitting or updating the Normal or
Student-t priors above.

1. Register independent, comparable training and validation cohorts with
   `Cohort` and `History`, and name the eventual target. Use `PriorHeader`
   to declare a zero-centered `Baseline`, the direction of improvement,
   and the threshold that defines a win.
2. Before the validation experiments start, call `fit_prior(header, training_runs)`.
   Save the returned `identity` with the original declarations and run receipts.
   A `PinnedRun` uses the manifest hash and availability time recorded in your
   archive, not a hash and timestamp reconstructed now from an unverified run.
3. When the validation results are available, and before the target starts,
   call `evaluate_prior` with the frozen candidate, the validation receipts,
   the saved `expected_identity`, and `evaluated_at`.
4. If `qualified` is true, save the evaluation's `identity`. Use it as
   `expected_identity` in `update_prior`, along with the registered target's
   final unadjusted run receipt and `updated_at`. Otherwise use
   `retained_baseline` and read `failures`; results that do not qualify do
   not become zero probabilities.

This check currently supports native fixed-horizon, two-arm differences
in means with independent equal-probability assignment, 400 units total
(at least 160 in either arm), no prior-adjusted results, and a recorded
pre-enrollment basis for independent, equal-variance Normal outcomes.
It checks receipt consistency and time order, not whether the archive or
scientific assumptions are trustworthy.

The check uses at least five training experiments and at least 30 validation
experiments. These are evaluation floors, not sufficient sample sizes.
The exact 90% confidence interval for coverage of the 90% **noisy-readout**
interval must lie inside 85–95%. The one-sided 95% bootstrap lower bound
for the mean paired log-score gain over the benchmark must also be positive.
Even with ideal observed coverage, the coverage check cannot pass with fewer
than 110 validation experiments. At 110, 100 covered readouts give an exact
90% confidence interval of approximately 85.07–94.98%. Neither this check nor
its sample sizes are required to fit a historical prior.

To describe the already observed training cohort without claiming future
calibration, call `frozen.historical_win_counts()` before or after evaluation.
`probabilities[k]` is the model-based probability that exactly `k` training
experiments truly cleared the threshold. Its weighted sum over `k` is the
expected number of historical wins. This is neither the count of statistically
significant results nor the chance a new experiment wins. A missing fit gives
`None`, not zero wins. The reported Monte Carlo error describes simulation
precision, not uncertainty about how many experiments truly won.

### Student-t spread and transformed historical models

For a Student-t with $\nu>2$, SD is `scale` times $\sqrt{\nu/(\nu-2)}$;
its available family is centered at zero. A historical nonzero center must
not be discarded. A Normal prediction on $\log(1+r)$ is not the same as
a relative Normal with identical parameters. Use the
[spread and transformation formulas](../reference/bayesian-results.md#student-t-spread-and-transformed-historical-models).

## Use a learned prior in the regular report

`update` answers one question at a time. To get the same answer in the
regular report, export the fitted model as the prior of one metric and declare
it before this experiment's outcomes are available. `run` then updates the
learned prior once with the metric's own measured lift and reports the
posterior on that metric's row, beside its unchanged estimate and confidence
interval. This example does it for both kinds of fitted model, using the same
past estimates as above and a new experiment, `east`:

```python
import polars as pl
import increment
from increment.historical_prior import ExperimentEffect, fit_treatment_effect_prior

history = [
    ExperimentEffect("north", estimate=-0.03, standard_error=0.018),
    ExperimentEffect("south", estimate=0.04, standard_error=0.035),
    ExperimentEffect("west", estimate=0.105, standard_error=0.08),
]
outcomes = pl.DataFrame(
    {
        "user_id": [f"u{i}" for i in range(400)],
        "variant": ["control"] * 200 + ["treatment"] * 200,
        "revenue": [8.0, 12.0] * 100 + [8.7, 12.7] * 100,
    }
)
design = increment.Randomized(
    control_group="control", allocation={"control": 0.5, "treatment": 0.5}
)
for family in ("normal", "student_t"):
    fit = fit_treatment_effect_prior(history, prior_scale=0.12, effect_distribution=family)
    prior = fit.as_relative_lift_prior(
        experiment_id="east", metric="revenue", treatment="treatment", control="control"
    )
    experiment, reader = increment.from_frame(
        outcomes,
        shape="summary",
        unit="user_id",
        group="variant",
        experiment_id="east",
        design=design,
        metrics=[increment.MetricSpec(name="revenue", preferred_direction="increase", prior=prior)],
    )
    with reader:
        row = next(iter(increment.run(experiment, reader).readout()))
    print(f"{family}: {row.posterior_model}, sampling lift {row.require_lift().value:+.1%}")
    print(
        f"  posterior median {row.posterior_estimate:+.1%}, "
        f"{row.posterior_level:.0%} interval [{row.posterior_lb:+.1%}, {row.posterior_ub:+.1%}]"
    )
    print(f"  probability above +5%: {row.prob_beyond(0.05):.1%}")
    used = row.posterior_historical_state
    alone = fit.update(
        ExperimentEffect("east", used.likelihood_point, used.likelihood_se),
        threshold=0.05,
        level=row.posterior_level,
    )
    print(
        f"  standalone update: [{alone.interval[0]:+.1%}, {alone.interval[1]:+.1%}], "
        f"{alone.probability_above:.1%}"
    )
```

<!-- output -->
```text
normal: historical_relative, sampling lift +7.0%
  posterior median +6.4%, 95% interval [+2.3%, +10.4%]
  probability above +5%: 75.0%
  standalone update: [+2.3%, +10.4%], 75.0%
student_t: historical_relative, sampling lift +7.0%
  posterior median +6.4%, 95% interval [+2.4%, +10.5%]
  probability above +5%: 75.1%
  standalone update: [+2.4%, +10.5%], 75.1%
```

The measured lift is +7.0%. The learned prior pulls the posterior median
toward the history's center, to +6.4%. `posterior_model` is
`"historical_relative"` for both fits: the answer used the past estimates and
this experiment's measurement. `posterior_historical_state` records the
measurement the report used, the fractional lift and its standard error, so
`update` with that measurement runs the same calculation and gives the same
interval and probability. That manual path still works for any question,
including with Student-t effects and in other effect units, and leaves the report
unchanged. Reading the row's probabilities again reuses
the posterior the report built; the Student-t model takes a few seconds to
build for each metric.

In experiment definitions, put the same value on the metric's plan entry.
`prior.model_dump(mode="json")` produces it:

```yaml
plan:
  primary:
    metric: revenue
    prior:
      type: relative_lift
      distribution:
        type: historical
        version: 1
        effect_distribution: student_t   # or normal
        prior_scale: 0.12
        target: {experiment_id: east, metric: revenue, treatment: treatment, control: control}
        history:
          - {experiment_id: north, estimate: -0.03, standard_error: 0.018}
          - {experiment_id: south, estimate: 0.04, standard_error: 0.035}
          - {experiment_id: west, estimate: 0.105, standard_error: 0.08}
```

The declaration freezes the history by value. Refitting on newer experiments
does not change it; export and declare the new fit instead. Things to know:

- **`prior_scale` is not the learned spread.** It sets how large the average
  effect and the variation between experiments could plausibly be before
  seeing the history. The fit learns both from the past estimates, so the
  exported prior does not have a standard deviation of 12%.
- **Student-t effects are not a `StudentTPrior`.** With
  `effect_distribution="student_t"`, past and new true effects vary around a
  learned center with heavier tails, and the new experiment's measurement
  also updates how far it may sit from that center.
  `RelativeLiftPrior(distribution=StudentTPrior(...))` is a fixed prior you
  choose, centered at zero, that learns nothing from history.
- **You choose the history.** Nothing is filtered or weighted automatically.
  Include losses and inconclusive results, and use the same metric and arm
  direction, as described above.
- **The new experiment cannot be in its own history.** If its ID is one of the
  past experiments, the run refuses with
  `historical_prior.duplicate_experiment` before reading any data.
- **The declaration names one experiment, metric and pair of arms.** The run
  checks them against the experiment's ID, the metric and its declared
  two-arm allocation before reading data. Frames and moments need
  `experiment_id=` and a `design` with an `allocation`. A mismatch refuses with
  a `plan.learned_prior.*` code that names the field to fix. Breakouts,
  daily and as-of views and triggered results refuse with
  `plan.learned_prior.scope`: the history describes the whole-window effect
  on all assigned units. Read the overall view, or pass `prior=None` for that
  run.
- **Missing outcomes keep the ordinary result.** The learned prior describes
  the effect on every assigned unit. If a metric's data leave out some
  assigned units, or cannot show that every assigned unit is included, the
  row keeps its estimate and confidence interval, `posterior_available` is
  `False`, and `posterior_reason_code` says why:
  `readout.learned_prior.coverage_incomplete` when some outcomes are missing,
  `readout.learned_prior.coverage_unknown` when the data cannot show it (for
  example portable moments without assigned-unit counts). A conversion too
  sparse for the large-sample interval reports
  `readout.learned_prior.exact_conversion`.
- **A call-time prior still overrides it for one run.** `run(prior=...)` with
  an ordinary prior replaces every metric's prior, and `run(prior=None)`
  clears them. A learned prior cannot be passed to `run` for every metric; it
  belongs to one metric.

The [reference](../reference/bayesian-results.md#learned-priors-in-the-report)
gives the declaration format, the saved result and which data sources and
methods support it.

## Existing unwrapped priors: `Normal`, `StudentTPrior`, `MixturePrior`

Unwrapped priors keep their existing route-specific meanings: on randomized
relative-lift routes they describe **log lift**; supported absolute-native
routes use their own units. Adding `RelativeLiftPrior` selects a different
model, not an alias or automatic migration.

The legacy Student-t uses a finite Normal-mixture approximation; the wrapped
Student-t integrates its continuous density. See
[legacy construction and support](../reference/bayesian-results.md#existing-unwrapped-priors-normal-studenttprior-mixtureprior)
before reusing an old declaration.

### Binary metrics and path coverage

`conversion_inference="auto"` selects its sampling procedure from the event
counts, independently of the prior. A sparse exact-binomial sampling result
can survive while its approximate posterior is unavailable. Explicit
`conversion_inference="finite_sample"` with a prior is refused.
See [binary availability](../reference/bayesian-results.md#binary-metrics-and-path-coverage).

## `prob_favorable`, `p_value`, and `stat_sig`

| Question | Read |
|---|---|
| Does the row meet its sampling test? | `stat_sig()` |
| What is its sampling p-value? | `p_value()` |
| What is the posterior probability of positive lift? | `chance_to_beat()` |
| What is the posterior probability on the favorable side of zero? | `chance_to_beat_favorable()` |

`prob_favorable()` uses the favorable side of the row's declared null, which
can differ from zero. Favorability comes from `preferred_direction`, never
the test `alternative`. A neutral metric has no favorable side; those
favorable-probability accessors return `None`.

A failed sampling cell gives `stat_sig() is None`, not a non-rejection.
Posterior accessors never infer a posterior from a p-value or interval.
Read [exact probability and decision rules](../reference/bayesian-results.md#prob_favorable-p_value-and-stat_sig)
for absolute margins, sequential refusals and query thresholds.

## Mutual exclusions: prior vs sequential inference, prior vs cluster

Priors do not combine with sequential inference or declared clusters:
requests refuse before estimation with `sequential.route.unsupported` or
`arm.adjustment.cluster_prior`. Switchback contrasts do not accept priors
either. The relative wrapper does not add observational or encouragement
support. Some unwrapped Normal routes differ; consult the
[prior support rules](../reference/bayesian-results.md#supported-prior-routes),
not the distribution's name.

## Per-metric priors

Use `MetricSpec(prior=...)` or a YAML `ExperimentMetric` binding for a default.
Call-time `run(prior=...)` overrides every metric for that run only;
`run(prior=None)` clears their priors, while omission inherits them.
A later run that omits the argument uses the declaration again.
Exact [encoding and override rules](../reference/bayesian-results.md#per-metric-priors)
also cover saved moment exports and multiplicity.
