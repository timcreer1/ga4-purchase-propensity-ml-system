#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

from src.model_features import MODEL_FEATURE_GROUPS
from src.model_data import prepare_model_inputs


#------------------------------------------------------------------------------
# Calculate exact TreeSHAP contributions using LightGBM
#------------------------------------------------------------------------------
def explain_predictions(artifact, df):

    X = prepare_model_inputs(df, artifact["feature_columns"])

    model = artifact["base_model"]

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed = preprocessor.transform(X)

    encoded_names = preprocessor.get_feature_names_out()

    contributions = classifier.predict(
        transformed, pred_contrib=True
    )

    if hasattr(contributions, "toarray"):
        contributions = contributions.toarray()

    contributions = np.asarray(contributions)

    values = contributions[:, :-1]
    base_values = contributions[:, -1]

    raw_margin = classifier.predict(
        transformed, raw_score=True
    )

    # Confirm SHAP additivity in raw log-odds space
    np.testing.assert_allclose(
        base_values + values.sum(axis=1),
        raw_margin,
        rtol=1e-6,
        atol=1e-6
    )

    encoded_df = pd.DataFrame(
        values,
        columns=encoded_names,
        index=df.index
    )

    # Combine one-hot contributions into original features
    feature_df = pd.DataFrame(
        0.0,
        index=df.index,
        columns=artifact["feature_columns"]
    )

    ordered_features = sorted(
        artifact["feature_columns"],
        key=len,
        reverse=True
    )

    for encoded in encoded_names:

        name = encoded.split("__", 1)[-1]

        matches = [
            col for col in ordered_features
            if name == col or name.startswith(f"{col}_")
        ]

        if not matches:
            raise ValueError(f"Unmapped encoded feature: {encoded}")

        feature_df[matches[0]] += encoded_df[encoded]

    np.testing.assert_allclose(
        base_values + feature_df.sum(axis=1),
        raw_margin,
        rtol=1e-6,
        atol=1e-6
    )

    return feature_df, base_values


#------------------------------------------------------------------------------
# Summarise feature and feature-group importance
#------------------------------------------------------------------------------
def summarise_shap(feature_df):

    importance = pd.DataFrame({
        "feature": feature_df.columns,
        "mean_abs_shap": feature_df.abs().mean().to_numpy(),
        "mean_shap": feature_df.mean().to_numpy()
    }).sort_values("mean_abs_shap", ascending=False)

    group_rows = []

    for group, cols in MODEL_FEATURE_GROUPS.items():

        group_values = feature_df[cols].sum(axis=1)

        group_rows.append({
            "feature_group": group,
            "n_features": len(cols),
            "mean_abs_group_shap": group_values.abs().mean()
        })

    group_importance = pd.DataFrame(group_rows).sort_values(
        "mean_abs_group_shap", ascending=False
    )

    return importance, group_importance
