# Benjamini and Hochberg's selection, as R's p.adjust(method = "BH") gives it: a p-value is
# selected at q when its adjusted value is at most q. Run from the repository's folder:
#   Rscript validation/references/selection.R
library(jsonlite)

inputs <- list(
  fifteen = c(0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0201, 0.0298, 0.0344, 0.0459,
              0.2, 0.2, 0.4262, 0.6528, 0.759, 1),
  two = c(0.02, 0.04),
  ties = c(0.004, 0.03, 0.03, 0.03, 0.6, 0.6),
  nine = c(0.0035, 0.012, 0.047, 0.048, 0.2, 0.31, 0.5, 0.5, 0.9)
)
qs <- c(0.01, 0.05, 0.1)

cases <- list()
for (name in names(inputs)) {
  p <- inputs[[name]]
  adjusted <- p.adjust(p, method = "BH")
  for (q in qs) {
    # The package compares p with a cut of its own; an adjusted value this close to q
    # would make the two disagree by rounding alone, so the case is refused instead.
    gap <- min(abs(adjusted - q))
    if (gap <= 1e-6) stop(sprintf("%s at q = %g: an adjusted value is %g from q", name, q, gap))
    cases[[length(cases) + 1]] <- list(
      name = sprintf("%s p-values, q = %g", name, q),
      inputs = list(p_values = p, q = q),
      expected = list(selected = as.list(adjusted <= q))
    )
  }
}

out <- list(
  tool = sprintf("R %s, p.adjust BH", paste(R.version$major, R.version$minor, sep = ".")),
  generator = "validation/references/selection.R",
  cases = cases
)
dir.create("tests/references", showWarnings = FALSE, recursive = TRUE)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           "tests/references/selection.json")
