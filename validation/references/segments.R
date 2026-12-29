# Reference values for "do effects differ between segments", from metafor 4.8: Cochran's Q,
# the DerSimonian-Laird spread, the Hartung-Knapp pooled effect and the Higgins-Thompson ends
# of I^2. Run from the repository's folder: Rscript validation/references/segments.R

library(jsonlite)
library(metafor)

set.seed(20261229)

# Each case: one estimate and its standard error per segment, rounded so the JSON holds them exactly.
make_inputs <- function(segments) {
  errors <- round(runif(segments, 0.05, 0.2), 4)
  effects <- round(rnorm(segments, 0.1, sqrt(0.4^2 + errors^2)), 4)
  list(diffs = effects, errors = errors)
}

case_names <- c("three segments", "five segments", "twelve segments", "twenty-four segments")
segment_counts <- c(3, 5, 12, 24)

cases <- Map(function(name, segments) {
  inputs <- make_inputs(segments)
  fit <- rma(yi = inputs$diffs, vi = inputs$errors^2, method = "DL")
  hartung <- rma(yi = inputs$diffs, vi = inputs$errors^2, method = "DL", test = "knha")
  # metafor floors no end of I^2 at zero, the package does; the inputs keep every end above it.
  ends <- confint(fit, type = "HT")$random["I^2(%)", c("ci.lb", "ci.ub")] / 100
  stopifnot(all(ends > 0))

  # I^2 from Q, as the method note defines it; metafor's own I^2 is a different ratio.
  q <- fit$QE
  i2 <- max(0, (q - (segments - 1)) / q)
  expected <- list(
    q = q,
    spread = sqrt(fit$tau2),
    pooled = hartung$beta[[1]],
    pooled_lower = hartung$ci.lb,
    pooled_upper = hartung$ci.ub
  )
  # The package shows no I^2 below five segments; its ends are shown from three on.
  if (segments >= 5) {
    expected$i2 <- i2
  } else {
    message(sprintf("%s: I^2 left out, the package shows none; from Q it is %.17g", name, i2))
  }
  expected$i2_lower <- unname(ends[["ci.lb"]])
  expected$i2_upper <- unname(ends[["ci.ub"]])
  list(name = name, inputs = inputs, expected = expected)
}, case_names, segment_counts)

output <- list(
  tool = sprintf("R %s, metafor %s", getRversion(), packageVersion("metafor")),
  generator = "validation/references/segments.R",
  cases = unname(cases)
)
writeLines(toJSON(output, digits = NA, auto_unbox = TRUE, pretty = TRUE), "tests/references/segments.json")
