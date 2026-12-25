"""The synthetic-data harness: one replication end to end."""

from increment.simulate import Scenario, run_end_to_end

result = run_end_to_end(
    Scenario(n_units=2000, n_days=7, true_lift={"revenue": 0.05}), replications=1
)
print(type(result).__name__)
