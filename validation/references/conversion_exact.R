# The exact test of two conversion rates: the two-sided p-value of no effect for every table of
# 30 control users and 30 treatment users, by R's exact2x2 (uncondExact2x2, difference, score,
# central). nPgrid = 1000 is how many common rates the tool tries, against its default of 100.
# Run from the repository's folder: Rscript validation/references/conversion_exact.R
source("validation/references/_write.R")
suppressMessages(library(exact2x2))

n <- 30
m <- 30
levels <- c(0.01, 0.05, 0.1)
rates_tried <- 1000

# Rows are the conversions in control, 0 to n; columns those in treatment, 0 to m.
p_values <- matrix(NA_real_, n + 1, m + 1)
for (x in 0:n) {
  for (y in 0:m) {
    p_values[x + 1, y + 1] <- uncondExact2x2(
      x, n, y, m, parmtype = "difference", method = "score",
      control = ucControl(nPgrid = rates_tried)
    )$p.value
  }
}

# A p-value this close to a level would make the package and the tool disagree by rounding alone,
# so the design is refused instead.
for (level in levels) {
  near <- which(abs(p_values / level - 1) <= 0.01)
  if (length(near) > 0) {
    stop(sprintf("%d table(s) have a p-value within 1%% of %g", length(near), level))
  }
}

cases <- list(
  list(
    name = "every table of 30 against 30",
    inputs = list(n_control = n, n_treatment = m, levels = levels, rates_tried = rates_tried),
    expected = list(p_values = p_values)
  )
)
write_cases(
  "conversion_exact",
  paste0("exact2x2 ", packageVersion("exact2x2"), ", uncondExact2x2 (difference, score, central)"),
  cases
)
