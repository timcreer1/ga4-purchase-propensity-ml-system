#------------------------------------------------------------------------------
# Imports and configuration
#------------------------------------------------------------------------------
from pathlib import Path
import json

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from lightgbm import LGBMClassifier

from src.model_features import (
    MODEL_FEATURES, MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES
)

PROJECT_DIR = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (PROJECT_DIR / "config/model_config.json").read_text()
)

RANDOM_STATE = CONFIG["random_state"]


#------------------------------------------------------------------------------
# Construct model-specific preprocessing
#------------------------------------------------------------------------------
def build_preprocessor(model_type, feature_cols=None):

    cols = MODEL_FEATURES if feature_cols is None else list(feature_cols)

    if not cols or not set(cols).issubset(MODEL_FEATURES):
        raise ValueError("Invalid model feature selection")

    numeric_cols = [
        col for col in cols if col in MODEL_NUMERIC_FEATURES
    ]

    categorical_cols = [
        col for col in cols if col in MODEL_CATEGORICAL_FEATURES
    ]

    # Logistic regression requires numerical imputation and scaling
    if model_type == "logistic_regression":

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True
            )),
            ("scaler", StandardScaler())
        ])

    # LightGBM handles numerical missingness directly
    elif model_type == "lightgbm":

        numeric_pipeline = "passthrough"

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="(not set)"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=CONFIG["categorical_min_frequency"],
            sparse_output=True
        ))
    ])

    transformers = []

    if numeric_cols:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0
    )


#------------------------------------------------------------------------------
# Build logistic regression or LightGBM pipelines
#------------------------------------------------------------------------------
def build_model(model_type, class_weight=None,
                feature_cols=None, params=None):

    preprocessor = build_preprocessor(
        model_type, feature_cols
    )

    model_params = CONFIG[model_type].copy()

    if params:
        model_params.update(params)

    model_params.update({
        "class_weight": class_weight,
        "random_state": RANDOM_STATE
    })

    if model_type == "logistic_regression":

        classifier = LogisticRegression(**model_params)

    elif model_type == "lightgbm":

        classifier = LGBMClassifier(**model_params)

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
