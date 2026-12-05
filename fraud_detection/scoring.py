"""Model scoring shared by the FastAPI service and the Streamlit local-fallback path.

Keeping risk banding, score scaling and reasons here means the API and the UI
can never disagree about what a probability means.
"""

import json
import os

import pandas as pd

from fraud_detection.features import engineer_features, fraud_reasons

SCORE_CAP = 0.20  # fraud_probability / 0.20, capped at 100%
METRICS_PATH = os.path.join("reports", "metrics.json")


def prepare_model(model):
    """Tune a freshly loaded model for low-latency, single-request inference.

    The forest was trained with n_jobs=-1; keeping that at predict time spins up a
    thread pool on every call, which dominates latency for 1-row requests.
    """
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    return model


def risk_level(score):
    if score < 10:
        return "LOW RISK"
    if score < 25:
        return "MEDIUM RISK"
    return "HIGH RISK"


def score_batch(model, columns, rows):
    """Score a list of dicts with step/type/amount/sender_balance/receiver_balance."""
    if not rows:
        return []

    features = [
        engineer_features(
            r["step"], r["type"], r["amount"], r["sender_balance"], r["receiver_balance"]
        )
        for r in rows
    ]
    X = pd.DataFrame(features).reindex(columns=columns, fill_value=0)
    probabilities = model.predict_proba(X)[:, 1]

    results = []
    for row, feats, prob in zip(rows, features, probabilities):
        prob = float(prob)
        score = min(prob / SCORE_CAP, 1.0) * 100
        results.append(
            {
                "fraud_probability": prob,
                "risk_score": round(score, 2),
                "risk_level": risk_level(score),
                "reasons": fraud_reasons(
                    row["type"],
                    feats["amount_to_balance_ratio"],
                    feats["sender_drained"],
                    feats["dest_was_zero"],
                ),
                "features": {k: float(v) for k, v in feats.items()},
            }
        )
    return results


def score_one(model, columns, row):
    return score_batch(model, columns, [row])[0]


def model_info(model, columns):
    """Model metadata for the UI: type, feature importances, and saved eval metrics."""
    importances = {}
    if hasattr(model, "feature_importances_"):
        importances = {
            col: float(imp) for col, imp in zip(columns, model.feature_importances_)
        }

    metrics, best_model, threshold = None, None, None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            report = json.load(f)
        best_model = report.get("best_model")
        threshold = report.get("decision_threshold")
        metrics = {
            "random_forest": report.get("random_forest"),
            "xgboost": report.get("xgboost"),
        }

    return {
        "model_type": type(model).__name__,
        "best_model": best_model,
        "decision_threshold": threshold,
        "feature_importances": importances,
        "metrics": metrics,
    }
