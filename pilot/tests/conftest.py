"""One thread per process, set before NumPy or Polars loads: pytest-xdist supplies the parallelism."""

import os

for limit in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
):
    os.environ.setdefault(limit, "1")
