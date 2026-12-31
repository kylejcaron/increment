# What the generators here share: writing their cases, each vector on one line at full precision.
library(jsonlite)

write_cases <- function(name, tool, cases) {
  out <- list(
    tool = paste0("R ", getRversion(), ", ", tool),
    generator = paste0("validation/references/", name, ".R"),
    cases = cases
  )
  writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
             paste0("tests/references/", name, ".json"))
}
