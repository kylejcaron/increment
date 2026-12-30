# Frozen numbers of a percentile and its interval. R's pbinom gives the ranks, R's
# quantile the percentile; the width and the lift follow docs/development/methods/quantile.md.
# Run from the repository's folder: Rscript validation/references/percentiles.R

source("validation/references/_write.R")

set.seed(23)

# R's type 7 rule, the linear rule that NumPy's quantile uses by default (quantile.md 3.1).
percentile <- function(y, q) unname(quantile(y, q, type = 7))

# The ranks, from 1, that the quantile lies between, with t = level / 2 in each tail (quantile.md
# 3.2). X counts the units below the quantile: Binomial(n, q). A is the largest rank with
# P(X <= A - 1) at most t; B the smallest with P(X >= B) at most t. R's inverse, qbinom, is one
# rank off at an exact tie, so the ranks that keep to t are counted.
ranks <- function(n, q, level) {
  t <- level / 2
  # The note's "at most" is exact (quantile.md 3.2). pbinom evaluates an incomplete beta, and at
  # the median of six units it returns 1/64 one ulp high, so a relative 1e-12 absorbs its rounding.
  limit <- t * (1 + 1e-12)
  a <- sum(pbinom(0:(n - 1), n, q) <= limit)
  b <- n + 1 - sum(pbinom(0:(n - 1), n, q, lower.tail = FALSE) <= limit)
  stopifnot(a >= 1, b <= n)
  c(a, b)
}

# One arm: its percentile, the ranks at the level, the ends of the bracket and half its log width.
bracket <- function(y, q, level) {
  y <- sort(y)
  found <- ranks(length(y), q, level)
  inside <- y[found[1]:found[2]]
  stopifnot(!anyDuplicated(inside)) # the width below takes distinct values in the bracket
  list(
    point = percentile(y, q),
    low_rank = found[1],
    high_rank = found[2],
    half = (log(y[found[2]]) - log(y[found[1]])) / 2
  )
}

# Two arms: the lift and its ends on the log scale, with the width of both arms (quantile.md 3.4,
# 4.1): half widths combine as a hypotenuse, and the z of the two-sided level scales them to an SE.
compare <- function(control, treatment, level) {
  z <- qnorm(1 - level / 2)
  se <- sqrt(control$half^2 + treatment$half^2) / z
  log_ratio <- log(treatment$point / control$point)
  list(
    se = se,
    lift = expm1(log_ratio),
    lift_lower = expm1(log_ratio - z * se),
    lift_upper = expm1(log_ratio + z * se)
  )
}

cases <- list()
add <- function(name, control, treatment, q, level) {
  cases[[length(cases) + 1]] <<- list(
    name = name, control = control, treatment = treatment, q = q, level = level
  )
}

add("medians of 41 and 52 units",
    round(exp(rnorm(41, 3.0, 0.5)), 3), round(exp(rnorm(52, 3.1, 0.5)), 3), 0.5, 0.05)
add("90th percentiles of 60 and 70 units",
    round(exp(rnorm(60, 3.0, 0.5)), 3), round(exp(rnorm(70, 3.2, 0.5)), 3), 0.9, 0.05)
add("95th percentiles of 120 and 130 units",
    round(exp(rnorm(120, 3.0, 0.5)), 3), round(exp(rnorm(130, 3.1, 0.5)), 3), 0.95, 0.05)
# Six units in control, and alpha 1/32: the tail of each side is exactly one binomial step.
add("a control of six units with its tail on a step",
    round(exp(rnorm(6, 3.0, 0.5)), 3), round(exp(rnorm(40, 3.1, 0.5)), 3), 0.5, 1 / 32)

out_cases <- lapply(cases, function(one) {
  control <- bracket(one$control, one$q, one$level)
  treatment <- bracket(one$treatment, one$q, one$level)
  lift <- compare(control, treatment, one$level)
  list(
    name = one$name,
    inputs = list(
      control = one$control, treatment = one$treatment, quantile = one$q, level = one$level
    ),
    expected = list(
      control_low_rank = control$low_rank,
      control_high_rank = control$high_rank,
      treatment_low_rank = treatment$low_rank,
      treatment_high_rank = treatment$high_rank,
      control_percentile = control$point,
      treatment_percentile = treatment$point,
      se = lift$se,
      lift = lift$lift,
      lift_lower = lift$lift_lower,
      lift_upper = lift$lift_upper
    )
  )
})

write_cases("percentiles", "pbinom and quantile from stats", out_cases)
