# Model Card — Purchase Propensity v1.0.0

## 1. Model information

| Component | Specification |
|---|---|
| Model name | lightgbm_moderate_balanced |
| Model version | 1.0.0 |
| Algorithm | LightGBM binary classification |
| Class weighting | Balanced |
| Calibration | Sigmoid |
| Numerical features | 29 |
| Categorical features | 7 |
| Random state | 42 |
| Selection metric | Average precision |

## 2. Intended use

Estimate the probability of a same-session purchase within
30 minutes of the fifth observed session event.

Potential applications include customer prioritisation,
purchase propensity analysis and ML system demonstrations.

Predictions do not estimate the causal effect of targeting
or incentivising customers.

## 3. Training data

The model uses the public, obfuscated Google Analytics 4
ecommerce dataset covering November 2020 to January 2021.

| Partition | Sessions | Positive outcomes |
|---|---:|---:|
| Training | 127,428 | 2,946 |
| Tuning | 36,412 | 254 |
| Calibration | 21,402 | 192 |
| Test | 43,997 | 569 |

All partitions are chronological.

Session identifiers, purchase outcomes and future event
information are excluded from model inputs.

## 4. Feature engineering

Feature groups include:

- Session engagement.
- Event activity.
- Funnel progression and timing.
- Item activity.
- Customer session history indicators.
- Temporal context.
- Device and browser information.
- Geographic context.
- Acquisition source and medium.

LightGBM handles numerical missingness directly.
Categorical features use constant imputation and one-hot
encoding with a minimum category frequency of 20.
Previously unseen categories are supported.

Twelve candidate features were excluded following
feature quality, sparsity and redundancy assessment.

## 5. Model parameters

| Parameter | Value |
|---|---:|
| n_estimators | 250 |
| learning_rate | 0.05 |
| num_leaves | 31 |
| max_depth | 6 |
| min_child_samples | 250 |
| subsample | 0.8 |
| subsample_freq | 1 |
| colsample_bytree | 0.8 |
| reg_alpha | 1.0 |
| reg_lambda | 10.0 |

The configuration was selected from 14 model candidates
using tuning average precision.

## 6. Independent test performance

| Metric | Result |
|---|---:|
| Average precision | 0.06552 |
| ROC-AUC | 0.76924 |
| Brier score | 0.012439 |
| Log loss | 0.062320 |
| Test prevalence | 1.2933% |
| Mean calibrated prediction | 0.9754% |
| Precision@100 | 17.00% |
| Recall@100 | 2.99% |
| Lift@100 | 13.14x |
| Precision@5% | 7.86% |
| Recall@5% | 30.40% |
| Lift@5% | 6.08x |

Logistic Regression achieved higher final test average
precision and ROC-AUC. LightGBM remains frozen because
model selection preceded independent test evaluation.

## 7. Calibration

Sigmoid calibration reduced the held-out Brier score
from 0.189597 to 0.012439 while preserving ranking.

The calibrated model still underestimated the overall
observed purchase rate during the test period.

## 8. Explainability

Exact TreeSHAP contributions are calculated using LightGBM.
Encoded categorical contributions are aggregated into
their corresponding original features.

Local and global explanations describe the uncalibrated
model in raw log-odds units, not direct probability changes.

## 9. Monitoring

Historical monitoring covers 43,997 test sessions.

| Window starting | Sessions | Purchases | Feature drift alerts |
|---|---:|---:|---:|
| 17 January 2021 | 21,409 | 285 | 7 |
| 24 January 2021 | 20,500 | 271 | 9 |
| 31 January 2021 | 2,088 | 13 | 12 |

All three windows triggered feature drift review.

The first two complete windows retained positive Brier
skill relative to the fixed calibration prevalence forecast.

The final window covers only one Sunday and contains
insufficient positive outcomes for performance assessment.

Calendar-related drift in this window should be interpreted
with caution.

## 10. Deployment

The frozen artifact contains the fitted preprocessing pipeline,
LightGBM classifier and sigmoid calibrator.

Inference is supported through:

- Batch prediction.
- FastAPI.
- Docker.
- Streamlit.

Artifact checksums and core dependency versions are validated.

## 11. Limitations and responsible use

- Historical data from a single ecommerce store.
- Generalisation to current populations remains unverified.
- Event delivery and label ingestion delays are simulated.
- No formal fairness assessment has been performed.
- Geographic and device features may encode population differences.
- Predictions should not autonomously determine eligibility,
  pricing or access to services.
- Propensity is not treatment uplift.
- No live production monitoring or automatic retraining.

## 12. Future development

- Evaluate Logistic Regression as a challenger model.
- Investigate removal or redesign of temporal features.
- Assess calibration under changing purchase prevalence.
- Collect new chronological evaluation data.
- Implement actual event and outcome delivery monitoring.
- Assess subgroup performance and concurrent serving capacity.

The existing test partition must not be reused as a fresh
independent holdout after test-informed model changes.
