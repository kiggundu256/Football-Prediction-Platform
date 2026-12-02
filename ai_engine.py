"""Framework-backed football outcome model ensemble.

The established local softmax model remains a safety-net component. When installed,
scikit-learn, XGBoost and LightGBM contribute independent multiclass probability
forecasts; PyTorch adds an optional CPU neural model. Missing optional backends
never prevent the desktop application from starting.
"""
from __future__ import annotations

import json
import time
from collections import Counter

from machine_learning import CLASSES, FEATURE_NAMES, train_outcome_model, predict_outcome


def _numeric(value):
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return number if number == number and abs(number) != float("inf") else float("nan")


def _prepare_rows(rows, minimum_samples):
    parsed, labels = [], []
    for raw_features, home_goals, away_goals in rows or []:
        try:
            features = json.loads(raw_features) if isinstance(raw_features, str) else raw_features
            if not isinstance(features, dict) or home_goals is None or away_goals is None:
                continue
            label = 0 if int(home_goals) > int(away_goals) else (2 if int(home_goals) < int(away_goals) else 1)
            parsed.append(features)
            labels.append(label)
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
    counts = Counter(labels)
    if len(parsed) < int(minimum_samples) or any(counts[index] < 10 for index in range(3)):
        return None, None, None
    active_names = [
        name for name in FEATURE_NAMES
        if any(not (_numeric(item.get(name)) != _numeric(item.get(name))) for item in parsed)
    ]
    if len(active_names) < 4:
        return None, None, None
    try:
        import numpy as np
    except Exception:
        return None, None, None
    matrix = np.asarray([[_numeric(item.get(name)) for name in active_names] for item in parsed], dtype=float)
    target = np.asarray(labels, dtype=int)
    return matrix, target, active_names


def train_ai_engine(rows, minimum_samples=200, max_estimators=160, include_torch=True):
    """Train available framework models plus the proven local softmax fallback."""
    started = time.perf_counter()
    matrix, target, feature_names = _prepare_rows(rows, minimum_samples)
    if matrix is None:
        return None

    fallback = train_outcome_model(
        rows, minimum_samples=minimum_samples, epochs=100, feature_names=feature_names
    )
    models = []
    backend_status = {
        "scikit_learn": {"status": "unavailable"},
        "xgboost": {"status": "unavailable"},
        "lightgbm": {"status": "unavailable"},
        "pytorch": {"status": "not_requested" if not include_torch else "unavailable"},
    }

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        estimator = HistGradientBoostingClassifier(
            max_iter=max(20, int(max_estimators)),
            learning_rate=0.045,
            max_leaf_nodes=15,
            l2_regularization=1.5,
            random_state=42,
        )
        estimator.fit(matrix, target)
        models.append({"name": "scikit_learn_hist_gradient_boosting", "estimator": estimator})
        backend_status["scikit_learn"] = {"status": "active", "model": "HistGradientBoostingClassifier"}
    except Exception as exc:
        backend_status["scikit_learn"] = {"status": "failed", "error": str(exc)[:240]}

    try:
        from xgboost import XGBClassifier
        estimator = XGBClassifier(
            objective="multi:softprob", num_class=3, eval_metric="mlogloss",
            n_estimators=max(20, int(max_estimators)), max_depth=4,
            learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
            min_child_weight=5, reg_lambda=2.0, tree_method="hist",
            n_jobs=2, random_state=42, verbosity=0,
        )
        estimator.fit(matrix, target)
        models.append({"name": "xgboost", "estimator": estimator})
        backend_status["xgboost"] = {"status": "active", "model": "XGBClassifier"}
    except Exception as exc:
        backend_status["xgboost"] = {"status": "failed", "error": str(exc)[:240]}

    try:
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(
            objective="multiclass", num_class=3,
            n_estimators=max(20, int(max_estimators)), learning_rate=0.04,
            num_leaves=15, max_depth=5, min_child_samples=15,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            n_jobs=2, random_state=42, verbosity=-1,
        )
        estimator.fit(matrix, target)
        models.append({"name": "lightgbm", "estimator": estimator})
        backend_status["lightgbm"] = {"status": "active", "model": "LGBMClassifier"}
    except Exception as exc:
        backend_status["lightgbm"] = {"status": "failed", "error": str(exc)[:240]}

    if include_torch:
        try:
            import numpy as np
            import torch
            from torch import nn
            torch.set_num_threads(2)
            medians = np.nanmedian(matrix, axis=0)
            medians = np.where(np.isfinite(medians), medians, 0.0)
            filled = np.where(np.isfinite(matrix), matrix, medians)
            means = filled.mean(axis=0)
            scales = filled.std(axis=0)
            scales = np.where(scales < 1e-6, 1.0, scales)
            normalized = (filled - means) / scales
            torch.manual_seed(42)
            network = nn.Sequential(
                nn.Linear(normalized.shape[1], 64), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3),
            )
            optimizer = torch.optim.Adam(network.parameters(), lr=0.002, weight_decay=0.001)
            loss_fn = nn.CrossEntropyLoss()
            x_tensor = torch.tensor(normalized, dtype=torch.float32)
            y_tensor = torch.tensor(target, dtype=torch.long)
            network.train()
            batch_size = 128
            for _ in range(40):
                order = torch.randperm(len(x_tensor))
                for start in range(0, len(x_tensor), batch_size):
                    batch = order[start:start + batch_size]
                    optimizer.zero_grad()
                    loss = loss_fn(network(x_tensor[batch]), y_tensor[batch])
                    loss.backward()
                    optimizer.step()
            network.eval()
            models.append({
                "name": "pytorch_mlp", "estimator": network,
                "medians": medians, "means": means, "scales": scales,
            })
            backend_status["pytorch"] = {"status": "active", "model": "CPU multilayer perceptron"}
        except Exception as exc:
            backend_status["pytorch"] = {"status": "failed", "error": str(exc)[:240]}

    active = [name for name, state in backend_status.items() if state.get("status") == "active"]
    if not models and fallback is None:
        return None
    return {
        "engine": "framework_ensemble_v1",
        "feature_names": feature_names,
        "models": models,
        "fallback_model": fallback,
        "samples": len(target),
        "class_counts": {CLASSES[index]: int((target == index).sum()) for index in range(3)},
        "backend_status": {
            "active_backends": active,
            "backends": backend_status,
            "fallback_active": fallback is not None,
            "ensemble_components": [item["name"] for item in models] + (["legacy_local_softmax"] if fallback else []),
            "training_seconds": round(time.perf_counter() - started, 3),
        },
    }


def predict_ai_engine(model, features):
    """Average probability distributions from the available trained components."""
    if not model:
        return None
    try:
        import numpy as np
    except Exception:
        return predict_outcome(model.get("fallback_model"), features)
    names = model.get("feature_names") or FEATURE_NAMES
    row = np.asarray([[_numeric((features or {}).get(name)) for name in names]], dtype=float)
    predictions = []
    for item in model.get("models", []):
        try:
            if item["name"] == "pytorch_mlp":
                import torch
                medians = item["medians"]
                filled = np.where(np.isfinite(row), row, medians)
                normalized = (filled - item["means"]) / item["scales"]
                with torch.no_grad():
                    probabilities = torch.softmax(
                        item["estimator"](torch.tensor(normalized, dtype=torch.float32)), dim=1
                    ).cpu().numpy()[0]
                classes = (0, 1, 2)
            else:
                estimator = item["estimator"]
                probabilities = estimator.predict_proba(row)[0]
                classes = estimator.classes_
            mapped = [0.0, 0.0, 0.0]
            for index, label in enumerate(classes):
                if int(label) in (0, 1, 2):
                    mapped[int(label)] = max(0.0, float(probabilities[index]))
            total = sum(mapped)
            if total > 0:
                predictions.append([value / total for value in mapped])
        except Exception:
            continue
    fallback = predict_outcome(model.get("fallback_model"), features)
    if fallback:
        predictions.append([float(fallback[name]) for name in CLASSES])
    if not predictions:
        return None
    average = [sum(row[index] for row in predictions) / len(predictions) for index in range(3)]
    total = sum(average)
    if total <= 0:
        return None
    return {name: average[index] / total for index, name in enumerate(CLASSES)}
