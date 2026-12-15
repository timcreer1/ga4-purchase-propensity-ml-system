# Model Monitoring Strategy

## 1. Monitoring objectives

Monitor changes in feature distributions, predicted probabilities,
data quality and model performance without automatically modifying
the frozen model.

## 2. Reference populations

- Numerical and categorical features: training partition.
- Prediction distribution: calibration partition.
- Fixed probability benchmark: calibration purchase prevalence.
- Historical monitoring population: chronological test partition.

The calibration prediction distribution is a fitted-set reference,
not an independent performance benchmark.

## 3. Monitoring checks

| Signal | Warning or review condition |
|---|---|
| Feature PSI | Warning >= 0.10; alert >= 0.25 |
| Prediction PSI | Warning >= 0.10; alert >= 0.25 |
| Missingness | Absolute change >= 5 percentage points |
| Unseen categories | At least 1% of incoming observations |
| Data quality | Any configured integrity violation |
| Average precision lift | Below 2 times observed prevalence |
| Brier skill | Below zero against the fixed calibration prevalence forecast |
| Calibration gap | Absolute difference >= 0.5 percentage points |
| Extreme item quantity | Greater than 1,000 |

These thresholds are configurable operational heuristics, not
statistically validated alert boundaries.

## 4. Outcome availability

Performance metrics are calculated only after the 30-minute prediction
horizon has completed.

Two monitoring snapshots are generated:

1. At the end of each monitoring window.
2. After all prediction horizons within that window have completed.

Performance assessment requires at least 1,000 mature sessions and
20 positive outcomes.

Incomplete final monitoring windows are explicitly identified.

## 5. Review and retraining policy

1. Investigate data quality and instrumentation problems first.
2. Assess whether feature drift corresponds to performance degradation.
3. Review calibration separately from ranking performance.
4. Investigate repeated degradation across successive mature windows.
5. Compare the existing model against alternative models using new
   chronological training, tuning, calibration and evaluation periods.
6. Promote a new model only after independent evaluation and
   operational regression testing.

Feature drift alone does not establish that retraining is necessary.

The Logistic Regression benchmark and removal of temporal features
are candidates for investigation in a future model version.
The existing holdout must not be reused as an independent test
after making model changes based on its results.

## 6. Known data quality issue

The calibration partition contains an extreme observed item quantity
of 10,000,012.

The affected feature was excluded from model inputs but retained
for monitoring and investigation. Source values were not modified.

## 7. Limitations

This monitoring implementation uses historical replay rather than
live customer traffic.

Outcome availability is assumed at the end of the prediction horizon.
Actual delivery delays and production label ingestion latency are unknown.

Monitoring thresholds are illustrative and have not been validated
against live operational requirements.

The model is not automatically retrained or replaced.

Local API latency benchmarks are measured using sequential requests,
not concurrent production load.
