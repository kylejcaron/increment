# Frozen numbers of adjustment by one covariate: the slope from cov and var as
# docs/development/methods/cuped.md section 3.1 gives it, then R's t.test on the outcome minus the
# slope times the covariate.
# Run from the repository's folder: Rscript validation/references/covariate.R

library(jsonlite)

set.seed(21)

# The slope both arms share: each arm weighs by 1 / n, and one with a constant covariate is left out.
slope <- function(y_control, x_control, y_treatment, x_treatment) {
  arms <- list(list(y = y_control, x = x_control), list(y = y_treatment, x = x_treatment))
  arms <- Filter(function(arm) var(arm$x) > 0, arms)
  shared <- sum(sapply(arms, function(arm) cov(arm$y, arm$x) / length(arm$y)))
  shared / sum(sapply(arms, function(arm) var(arm$x) / length(arm$x)))
}

cases <- list()
# An arm whose covariate follows `x`, with its own slope and shift of the outcome.
draw <- function(n, by, shift, x = round(rnorm(n, 10, 2), 2)) {
  list(y = round(3 + shift + by * x + rnorm(n), 2), x = x)
}
add <- function(name, control, treatment, alpha = 0.05) {
  cases[[length(cases) + 1]] <<- list(
    name = name,
    inputs = list(
      control_y = control$y, control_x = control$x,
      treatment_y = treatment$y, treatment_x = treatment$x,
      alpha = alpha
    )
  )
}

add("two arms of 30 and 45 units", draw(30, 0.8, 0), draw(45, 0.8, 0.7))
add("arms of 20 and 90 units with slopes of their own", draw(20, -0.5, 0), draw(90, 1.5, 0.4))
add("covariate constant in control", draw(25, 0, 8, x = rep(10, 25)), draw(40, 0.8, 0.5))
add("three units in control", draw(3, 0.8, 0), draw(8, 0.8, 1))
add("alpha of one in a million", draw(40, 0.8, 0), draw(50, 0.8, 1.2), alpha = 1e-6)

out_cases <- lapply(cases, function(one) {
  given <- one$inputs
  theta <- slope(given$control_y, given$control_x, given$treatment_y, given$treatment_x)
  test <- t.test(
    given$treatment_y - theta * given$treatment_x,
    given$control_y - theta * given$control_x,
    var.equal = FALSE, conf.level = 1 - given$alpha
  )
  one$expected <- list(
    difference = unname(test$estimate[1] - test$estimate[2]),
    lower = test$conf.int[1],
    upper = test$conf.int[2],
    df = unname(test$parameter)
  )
  one
})

out <- list(
  tool = paste0("R ", getRversion(), ", cov, var and t.test from stats"),
  generator = "validation/references/covariate.R",
  cases = out_cases
)
dir.create("tests/references", recursive = TRUE, showWarnings = FALSE)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "tests/references/covariate.json"
)
