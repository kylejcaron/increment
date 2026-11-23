#!/usr/bin/env Rscript
# Regenerate with Rscript --vanilla tests/oracles/generate/gen_replication_oracle.R.
suppressPackageStartupMessages(library(metafor))
library(jsonlite)

cases <- list(
  list(id = "unequal_precision", y = c(.02, .08, -.01), se = c(.01, .025, .04)),
  list(id = "tied_effects", y = c(.03, .03, .03), se = c(.01, .025, .04)),
  list(id = "two_experiments", y = c(-.02, .04), se = c(.015, .03))
)

result <- function(case) {
  y <- case$y
  v <- case$se^2
  k <- length(y)
  common <- rma.uni(yi = y, vi = v, method = "EE", test = "z")
  pm <- rma.uni(yi = y, vi = v, method = "PM", control = list(tol = 1e-13))
  q <- function(t) {
    w <- 1 / (v + t)
    sum(w * (y - weighted.mean(y, w))^2)
  }
  if (pm$tau2 > 0) stopifnot(abs(q(pm$tau2) - (k - 1)) < 1e-9)
  empirical_se <- sd(y) / sqrt(k)
  interval_scale <- max(empirical_se, sqrt(sum(v)) / k)
  list(
    id = case$id, y = y, se = case$se,
    common = list(
      point = unname(coef(common)), se = common$se,
      lower = common$ci.lb, upper = common$ci.ub,
      weights = (1 / v) / sum(1 / v)
    ),
    exchangeable = list(
      point = mean(y), se = empirical_se, interval_scale = interval_scale,
      lower = mean(y) - qt(.975, k - 1) * interval_scale,
      upper = mean(y) + qt(.975, k - 1) * interval_scale,
      omissions = if (k == 2) list(NULL, NULL) else vapply(seq_len(k), function(i) mean(y[-i]), 0)
    ),
    q = common$QE, tau2 = pm$tau2, pm_point = unname(coef(pm))
  )
}

writeLines(toJSON(list(
  r = R.version.string, metafor = as.character(packageVersion("metafor")),
  cases = lapply(cases, result)
), auto_unbox = TRUE, pretty = TRUE, digits = 17, null = "null"))
