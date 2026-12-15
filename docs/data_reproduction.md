# Data and Model Reproduction

## 1. Credential-free inference

The packaged inference artifact, synthetic examples and aggregate
results support inference without Google Cloud credentials.

See the [deployment guide](deployment.md).

## 2. Reproduce the training data

Full model redevelopment requires a user-owned Google Cloud
project with BigQuery access and table creation permissions.

Public source:

    bigquery-public-data.ga4_obfuscated_sample_ecommerce.events_*

Source period: 1 November 2020 to 31 January 2021 inclusive.

Recreate the flattened events_base table using the event
preparation SQL from the original project:

https://github.com/timcreer1/GA4_Funnel_Intelligence_Decision_Support

## 3. Configure BigQuery

Create the source and destination datasets in the US location.

Update config/data_config.json and the explicit project and
dataset references throughout the SQL files and synthetic
leakage test generator.

Authenticate locally:

```bash
gcloud auth application-default login
```

Never commit credentials.

Review query processing estimates and billing settings before
executing BigQuery queries.

## 4. Execute feature engineering

Execute the numbered SQL files in order:

1. Source audit.
2. Prediction landmark analysis.
3. Temporal split validation.
4. Session cohort creation.
5. Cohort validation.
6. Point-in-time feature creation.
7. Feature integrity validation.
8. Source feature reconciliation.
9. Development feature profiling.

## 5. Validate temporal leakage protection

```bash
python -m scripts.build_leakage_test
```

Execute the generated SQL mutation test in BigQuery.

The assertions verify that synthetic future event mutations
can change purchase labels without changing scoring-time features.

## 6. Export development data

```bash
python -m scripts.export_model_data
python -m scripts.export_model_data --execute
```

The development extraction excludes the test partition.

## 7. Train and calibrate

Use a separate working copy to avoid overwriting the distributed
version 1.0.0 model artifact.

```bash
python -m pip install -r requirements.txt -r requirements-runtime.txt

python -m scripts.train_baseline_models
python -m scripts.tune_models
python -m scripts.calibrate_model
```

Model fitting, selection and calibration must precede test extraction.

Byte-identical model reproduction across hardware and library
environments is not guaranteed.

## 8. Evaluate the holdout

```bash
python -m scripts.export_holdout_data
python -m scripts.export_holdout_data --execute
python -m scripts.evaluate_holdout
```

The historical test partition has already been evaluated
for version 1.0.0. It is not a fresh holdout for subsequent
test-informed model development.

## 9. Reproduce monitoring

```bash
python -m scripts.batch_predict \
    --input data/processed/test_features.parquet \
    --output outputs/predictions/test_batch_predictions.parquet

python -m scripts.monitor_model
```

Reproduce the local API latency benchmark separately before
regenerating the complete demonstration results.

```bash
python -m scripts.export_demo_results
```

## 10. Data distribution

Raw events, session-level datasets, outcome labels and
individual historical predictions are not intended for distribution.

The repository distributes synthetic examples, aggregate results
and the frozen inference artifact.

The original dataset remains subject to its applicable source terms.
