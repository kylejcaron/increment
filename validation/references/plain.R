# Frozen numbers of the plain comparison of two arms: R's t.test for the difference, and the
# formulas of docs/development/methods/plain.md for the lift, with qt and pt.
# Run from the repository's folder: Rscript validation/references/plain.R

library(jsonlite)

set.seed(19)
level <- 0.05

# The lift's log ratio with its Welch df on delta-method errors (plain.md 4.1 steps 1 to 6).
lift_row <- function(control, treatment, side) {
  nc <- length(control)
  nt <- length(treatment)
  log_c <- sqrt(var(control) / nc) / mean(control)
  log_t <- sqrt(var(treatment) / nt) / mean(treatment)
  log_ratio <- log(mean(treatment) / mean(control))
  se <- sqrt(log_c^2 + log_t^2)
  biggest <- max(log_c, log_t)
  a <- log_t / biggest
  b <- log_c / biggest
  df <- (a^2 + b^2)^2 / (a^4 / (nt - 1) + b^4 / (nc - 1))
  tail <- if (side == "two-sided") level / 2 else level
  q <- qt(1 - tail, df)
  z <- log_ratio / se
  p <- switch(side,
    "two-sided" = 2 * pt(-abs(z), df),
    "greater" = pt(-z, df),
    "less" = pt(z, df)
  )
  list(
    df = df,
    point = expm1(log_ratio),
    lower = expm1(log_ratio - q * se),
    upper = expm1(log_ratio + q * se),
    p_value = p,
    tail = tail
  )
}

# The difference from t.test: Welch's interval at the same tail, and its p-value on each side.
diff_row <- function(control, treatment, side, tail) {
  ci <- t.test(treatment, control, var.equal = FALSE, conf.level = 1 - 2 * tail)
  test <- t.test(treatment, control, var.equal = FALSE,
                 alternative = switch(side, "two-sided" = "two.sided", side))
  list(
    point = unname(ci$estimate[1] - ci$estimate[2]),
    df = unname(ci$parameter),
    lower = ci$conf.int[1],
    upper = ci$conf.int[2],
    p_value = test$p.value
  )
}

cases <- list()
add <- function(name, control, treatment) {
  cases[[length(cases) + 1]] <<- list(name = name, control = control, treatment = treatment)
}

add("two arms of 30 and 45 units",
    round(rnorm(30, 5, 2), 2), round(rnorm(45, 5.6, 2.5), 2))
add("treatment below control",
    round(rnorm(60, 10, 3), 2), round(rnorm(70, 9.4, 3), 2))
add("two units in control",
    c(4.2, 5.9), c(5.1, 6.8, 4.7, 6.2, 5.5))
# A fixed cap of 50 on each unit, applied before the comparison.
cap <- 50
add("outcomes capped at 50 beforehand",
    pmin(round(rlnorm(60, 3, 1), 2), cap), pmin(round(rlnorm(70, 3.1, 1), 2), cap))

out_cases <- lapply(cases, function(one) {
  expected <- list()
  mc <- mean(one$control)
  mt <- mean(one$treatment)
  expected$difference <- mt - mc
  expected$lift <- expm1(log(mt / mc))
  expected$difference_df <- diff_row(one$control, one$treatment, "two-sided", level / 2)$df
  expected$lift_df <- lift_row(one$control, one$treatment, "two-sided")$df
  for (side in c("two-sided", "greater", "less")) {
    lift <- lift_row(one$control, one$treatment, side)
    diff <- diff_row(one$control, one$treatment, side, lift$tail)
    expected[[side]] <- list(
      difference_lower = diff$lower,
      difference_upper = diff$upper,
      difference_p_value = diff$p_value,
      lift_lower = lift$lower,
      lift_upper = lift$upper,
      lift_p_value = lift$p_value
    )
  }
  list(
    name = one$name,
    inputs = list(control = one$control, treatment = one$treatment, level = level),
    expected = expected
  )
})

out <- list(
  tool = paste0("R ", getRversion(), ", t.test from stats"),
  generator = "validation/references/plain.R",
  cases = out_cases
)
dir.create("tests/references", recursive = TRUE, showWarnings = FALSE)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "tests/references/plain.json")
