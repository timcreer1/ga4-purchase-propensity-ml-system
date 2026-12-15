# GA4 Purchase Propensity ML System — v1.0.0

## Initial portfolio release

An end-to-end machine learning system for point-in-time
ecommerce purchase propensity prediction.

### Data and modelling

- 4.30 million GA4 events.
- 229,239 eligible prediction sessions.
- 36 point-in-time model features.
- 14 candidate model configurations.
- Separate chronological training, tuning, calibration and test periods.
- Frozen LightGBM model with sigmoid calibration.

### Independent evaluation

- 43,997 held-out sessions.
- Average precision: 0.06552.
- ROC-AUC: 0.76924.
- Precision@100: 17%.
- Lift@100: 13.14x.
- Recall@5%: 30.40%.
- Calibrated Brier score: 0.012439.

### ML engineering

- Versioned inference artifact.
- SHA-256 artifact integrity validation.
- Pydantic feature validation.
- Batch inference and FastAPI endpoints.
- TreeSHAP local and global explanations.
- Non-root Docker deployment.
- 108 automated tests.
- Ubuntu and macOS CI.
- Docker deployment smoke tests.

### Monitoring

- Historical replay of 43,997 sessions.
- Numerical and categorical feature drift.
- Prediction distribution drift.
- Data quality monitoring.
- Delayed outcome evaluation.
- Explicit model review and retraining criteria.

### Interactive application

- Executive overview and architecture.
- Synthetic session predictions.
- Batch CSV scoring.
- Independent model evaluation.
- Historical monitoring and drift heatmaps.

### Limitations

This release is a historical proof of concept rather than
a validated live commercial prediction system.

No automatic retraining is performed. Logistic Regression
outperformed LightGBM on the final holdout, but the selected
model remains frozen to preserve evaluation independence.

Predictions measure purchase propensity, not causal uplift.
