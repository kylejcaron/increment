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
   and the threshold that defines a win. Build each cohort's roster with
   `archive.replication_set(...)`. Each phase reads the run on record at its
   deadline: pinned at or before the deadline and not removed by then. The
   program report's cutoff is strict instead: it reads runs pinned before it.
   A roster stays as registered: an experiment excluded or left without a run
   by the deadline leaves its phase incomplete rather than dropping out.
2. Before the validation experiments start, call `archive.fit_prior(store, header)`.
   Save the returned `identity` with the original declarations.
   When records are kept outside an archive, call `fit_prior(header, receipts)`
   with `PinnedRun` values containing each run, its expected manifest, and availability time.
3. When the validation results are available, and before the target starts,
   call `archive.evaluate_prior(store, frozen, expected_identity=...,
   evaluated_at=...)`.
4. If `qualified` is true, save the evaluation's `identity`. Use it as
   `expected_identity` in `archive.update_prior(store, evaluation, ...)`,
   along with `updated_at`. Otherwise use `retained_baseline` and read
   `failures`; results that do not qualify do not become zero probabilities.

This check currently supports native fixed-horizon, two-arm differences
in means with independent equal-probability assignment, 400 units total
(at least 160 in either arm), no prior-adjusted results, and a recorded
pre-enrollment basis for independent, equal-variance Normal outcomes.
The learned prior uses each experiment's unadjusted decision estimate. A run
whose decision method is CUPED, or any other adjusted method, is not used, even
though its estimate targets the same effect, because the checked sampling design
was reviewed for the unadjusted estimate. An unadjusted sensitivity cell does not
help: it is a sensitivity estimate, not the decision. To use the experiment,
declare the metric unadjusted and rerun it with the unadjusted decision method.
The reason for the exclusion names the run's estimator and cell role.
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
