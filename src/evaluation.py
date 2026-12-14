#------------------------------------------------------------------------------
# Imports
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


#------------------------------------------------------------------------------
# Calculate classification and probability metrics
#------------------------------------------------------------------------------
def calculate_metrics(y_true, y_prob, model_name, split):

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) == 0 or len(y_true) != len(y_prob):
        raise ValueError("Invalid prediction dimensions")

    if not np.isfinite(y_prob).all():
        raise ValueError("Non-finite predictions")

    if ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError("Predictions outside probability range")

    has_both_classes = len(np.unique(y_true)) == 2

    return {
        "model": model_name,
        "split": split,
        "n_sessions": len(y_true),
        "n_positives": int(y_true.sum()),
        "prevalence": y_true.mean(),
        "mean_prediction": y_prob.mean(),
        "average_precision": (
            average_precision_score(y_true, y_prob)
            if has_both_classes else np.nan
        ),
        "roc_auc": (
            roc_auc_score(y_true, y_prob)
            if has_both_classes else np.nan
        ),
        "brier_score": brier_score_loss(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1])
    }


#------------------------------------------------------------------------------
# Calculate ranking metrics at operational review cutoffs
#------------------------------------------------------------------------------
def calculate_ranking_metrics(y_true, y_prob, model_name, split,
                              top_fractions=(0.01, 0.02, 0.05),
                              top_counts=(100, 250)):

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    n = len(y_true)

    if n == 0 or n != len(y_prob):
        raise ValueError("Invalid prediction dimensions")

    prevalence = y_true.mean()
    positives = y_true.sum()

    # Stable ranking preserves the input order for equal predictions
    order = np.argsort(-y_prob, kind="stable")
    ranked_y = y_true[order]
    ranked_prob = y_prob[order]

    cutoffs = [
        (f"top_{frac * 100:g}pct", int(np.ceil(n * frac)))
        for frac in top_fractions
    ]

    cutoffs += [
        (f"top_{k}", k) for k in top_counts
    ]

    rows = []

    for label, k in cutoffs:

        k = min(max(k, 1), n)

        # Constant predictions have no meaningful ranking
        if np.all(y_prob == y_prob[0]):

            captured = np.nan
            precision = np.nan
            recall = np.nan
            lift = np.nan

        else:

            captured = int(ranked_y[:k].sum())
            precision = captured / k

            recall = (
                captured / positives if positives else np.nan
            )

            lift = (
                precision / prevalence if prevalence else np.nan
            )

        rows.append({
            "model": model_name,
            "split": split,
            "cutoff": label,
            "k": k,
            "positives_captured": captured,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "lift_at_k": lift,
            "score_at_cutoff": ranked_prob[k - 1]
        })

    return pd.DataFrame(rows)
