# Reference values for "do effects differ between segments", from metafor 4.8: Cochran's Q,
# the DerSimonian-Laird spread, the Hartung-Knapp pooled effect, I^2 and the Higgins-Thompson
# ends of I^2. Run from the repository's folder: Rscript validation/references/segments.R

library(jsonlite)
library(metafor)

set.seed(20261229)

# Each case: one estimate and its standard error per segment, rounded so the JSON holds them
# exactly. `tau` is the spread the estimates are drawn with; 0 gives segments that hardly differ.
make_inputs <- function(segments, tau) {
  errors <- round(runif(segments, 0.05, 0.2), 4)
  effects <- round(rnorm(segments, 0.1, sqrt(tau^2 + errors^2)), 4)
  list(diffs = effects, errors = errors)
}

cases <- list(
  list(name = "three segments", segments = 3, tau = 0.4),
  list(name = "five segments", segments = 5, tau = 0.4),
  list(name = "twelve segments", segments = 12, tau = 0.4),
  list(name = "twenty-four segments", segments = 24, tau = 0.4),
  list(name = "five segments that hardly differ", segments = 5, tau = 0)
)

run_case <- function(case) {
  inputs <- make_inputs(case$segments, case$tau)
  fit <- rma(yi = inputs$diffs, vi = inputs$errors^2, method = "DL")
  hartung <- rma(yi = inputs$diffs, vi = inputs$errors^2, method = "DL", test = "knha")
  ends <- confint(fit, type = "HT")$random["I^2(%)", c("ci.lb", "ci.ub")] / 100
  # Equal-effect case: Q must fall under K - 1 so the spread and I^2 floors are exercised.
  if (case$tau == 0) stopifnot(fit$QE < case$segments - 1)

  expected <- list(
    q = fit$QE,
    spread = sqrt(fit$tau2),
    pooled = hartung$beta[[1]],
    pooled_lower = hartung$ci.lb,
    pooled_upper = hartung$ci.ub
  )
  # The package shows no point I^2 below five segments; its ends are shown from three on.
  if (case$segments >= 5) {
    expected$i2 <- fit$I2 / 100
  } else {
    message(sprintf("%s: I^2 left out, the package shows none; metafor gives %.17g",
                    case$name, fit$I2 / 100))
  }
  expected$i2_lower <- unname(ends[["ci.lb"]])
  expected$i2_upper <- unname(ends[["ci.ub"]])
  list(name = case$name, inputs = inputs, expected = expected)
}

output <- list(
  tool = sprintf("R %s, metafor %s", getRversion(), packageVersion("metafor")),
  generator = "validation/references/segments.R",
  cases = lapply(cases, run_case)
)
writeLines(toJSON(output, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           "tests/references/segments.json")
