"""Unified AI prediction engine facade.

The facade coordinates framework-backed 1X2, goals/BTTS and corner candidates.
Frameworks are optional; absent packages degrade gracefully to no candidate rather
than disabling the existing production prediction engine.
"""
from framework_ml_engine import (
    train_framework_candidates,
    predict_framework_candidates,
    train_framework_market_candidates,
    predict_framework_market_candidates,
    train_framework_corner_candidates,
    predict_framework_corner_candidates,
    framework_model_diagnostics,
)


def train_ai_prediction_engine(outcome_records, corner_records=None,
                               minimum_outcome_samples=200,
                               minimum_corner_samples=150):
    """Train all supported framework candidate groups from prior-date records."""
    return {
        "outcomes": train_framework_candidates(
            outcome_records, minimum_samples=minimum_outcome_samples
        ),
        "goals_btts": train_framework_market_candidates(
            outcome_records, minimum_samples=minimum_outcome_samples
        ),
        "corners": train_framework_corner_candidates(
            corner_records or [], minimum_samples=minimum_corner_samples
        ),
    }


def predict_ai_prediction_engine(model_bundle, features):
    """Return candidate probabilities by market family without production promotion."""
    bundle = model_bundle or {}
    return {
        "1x2": predict_framework_candidates(bundle.get("outcomes"), features),
        "goals_btts": predict_framework_market_candidates(bundle.get("goals_btts"), features),
        "corners": predict_framework_corner_candidates(bundle.get("corners"), features),
        "production_promoted": False,
    }
