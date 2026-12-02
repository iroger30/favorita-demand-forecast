# Fairness report

Produced at the end of every sprint and before every release. Gate 2 depends on it.

## Error parity
MASE and RMSLE by store type, cluster and city, each reported as a gap against the best group
with a bootstrap 95% confidence interval. Release blocked if the store-type gap exceeds 0.15.

## Allocation parity
Simulated fill rate of the recommended order by store group.

## Calibration parity
Share of actuals inside the 80% interval, within each group. Target 75 to 85%.

## Sample sizes
Report n for every group. Small stores contribute fewer observations and will look worse by
sampling noise alone, so no gap is read without its interval.
