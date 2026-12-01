"""Optional framework-backed football outcome candidates.

These models are trained on the same pre-match feature records as the local model.
They are exposed as experimental candidates only; they do not alter production
probabilities until a later leakage-safe walk-forward audit explicitly promotes them.
"""
import json

from machine_learning import FEATURE_NAMES
CLASS_NAMES = ("home_win", "draw", "away_win")


def _records_to_matrix(records):
    from math import isfinite
    matrix, labels = [], []
    for raw_features, home_goals, away_goals in records:
        if home_goals is None or away_goals is None:
            continue
        try:
            features = json.loads(raw_features) if isinstance(raw_features, str) else raw_features
            row = []
            for name in FEATURE_NAMES:
                value = (features or {}).get(name)
                try:
                    number = float(value)
                    row.append(number if isfinite(number) else None)
                except (TypeError, ValueError, OverflowError):
                    row.append(None)
            label = 0 if int(home_goals) > int(away_goals) else (
                2 if int(home_goals) < int(away_goals) else 1
            )
        except (TypeError, ValueError, KeyError):
            continue
        matrix.append(row)
        labels.append(label)
    return matrix, labels


def train_framework_candidates(records, minimum_samples=200):
    """Fit available scikit-learn/XGBoost/LightGBM/CatBoost classifiers.

    Missing optional packages are reported, not treated as fatal. A model is
    retained only when all three outcomes have sufficient training examples.
    """
    matrix, labels = _records_to_matrix(records)
    counts = [labels.count(index) for index in range(3)]
    if len(matrix) < int(minimum_samples) or min(counts, default=0) < 10:
        return {"models": {}, "samples": len(matrix), "class_counts": counts,
                "unavailable": ["insufficient_training_data"]}

    try:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
    except Exception:
        return {"models": {}, "samples": len(matrix), "class_counts": counts,
                "unavailable": ["scikit-learn"]}

    candidates = {
        "sklearn_extra_trees": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            ExtraTreesClassifier(n_estimators=180, max_depth=12, min_samples_leaf=4,
                                 max_features=0.85, class_weight="balanced",
                                 n_jobs=2, random_state=42),
        ),
        "sklearn_random_forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=180, max_depth=12, min_samples_leaf=5,
                                   max_features=0.85, class_weight="balanced",
                                   n_jobs=2, random_state=42),
        ),
        "sklearn_hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            HistGradientBoostingClassifier(max_iter=220, learning_rate=0.045,
                                           max_leaf_nodes=15, l2_regularization=2.0,
                                           random_state=42),
        ),
    }
    unavailable = []
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            XGBClassifier(n_estimators=180, max_depth=4, learning_rate=0.035,
                          subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                          objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                          n_jobs=2, random_state=42),
        )
    except Exception:
        unavailable.append("xgboost")
    try:
        from lightgbm import LGBMClassifier
        candidates["lightgbm"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            LGBMClassifier(n_estimators=180, learning_rate=0.035, num_leaves=15,
                           max_depth=-1, class_weight="balanced", verbosity=-1,
                           n_jobs=2, random_state=42),
        )
    except Exception:
        unavailable.append("lightgbm")
    try:
        from catboost import CatBoostClassifier
        candidates["catboost"] = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            CatBoostClassifier(iterations=180, depth=5, learning_rate=0.04,
                               loss_function="MultiClass", verbose=False,
                               allow_writing_files=False, random_seed=42,
                               thread_count=2),
        )
    except Exception:
        unavailable.append("catboost")

    fitted = {}
    for name, estimator in candidates.items():
        try:
            estimator.fit(matrix, labels)
            fitted[name] = estimator
        except Exception:
            unavailable.append(name + ":fit_failed")
    return {"models": fitted, "samples": len(matrix), "class_counts": counts,
            "unavailable": unavailable}


def predict_framework_candidates(bundle, features):
    """Return mean probabilities across available framework candidates."""
    if not bundle or not bundle.get("models"):
        return None
    row = []
    for name in FEATURE_NAMES:
        value = (features or {}).get(name)
        try:
            row.append(float(value) if value is not None else None)
        except (TypeError, ValueError, OverflowError):
            row.append(None)
    probabilities = []
    for estimator in bundle["models"].values():
        try:
            raw = estimator.predict_proba([row])[0]
            classes = estimator[-1].classes_ if hasattr(estimator, "__getitem__") else estimator.classes_
            aligned = [0.0, 0.0, 0.0]
            for class_id, probability in zip(classes, raw):
                aligned[int(class_id)] = float(probability)
            total = sum(aligned)
            if total > 0:
                probabilities.append([value / total for value in aligned])
        except Exception:
            continue
    if not probabilities:
        return None
    averaged = [sum(row[index] for row in probabilities) / len(probabilities)
                for index in range(3)]
    return {name: averaged[index] for index, name in enumerate(CLASS_NAMES)}


BINARY_TARGETS = {
    "over_1_5": lambda home, away: int(home + away >= 2),
    "over_2_5": lambda home, away: int(home + away >= 3),
    "over_3_5": lambda home, away: int(home + away >= 4),
    "btts_yes": lambda home, away: int(home > 0 and away > 0),
}


def train_framework_market_candidates(records, minimum_samples=200):
    """Train independent framework classifiers for goals and BTTS markets."""
    parsed_features, scorelines = [], []
    for raw_features, home_goals, away_goals in records:
        try:
            home, away = int(home_goals), int(away_goals)
            if home < 0 or away < 0:
                continue
            features = json.loads(raw_features) if isinstance(raw_features, str) else raw_features
            row = []
            for name in FEATURE_NAMES:
                value = (features or {}).get(name)
                try:
                    number = float(value)
                    row.append(number if __import__("math").isfinite(number) else None)
                except (TypeError, ValueError, OverflowError):
                    row.append(None)
            parsed_features.append(row)
            scorelines.append((home, away))
        except (TypeError, ValueError, KeyError):
            continue
    if len(parsed_features) < int(minimum_samples):
        return {"models": {}, "samples": len(parsed_features),
                "unavailable": ["insufficient_training_data"]}

    try:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    except Exception:
        return {"models": {}, "samples": len(parsed_features),
                "unavailable": ["scikit-learn"]}

    def candidates_for(target):
        models = {
            "sklearn_extra_trees": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                ExtraTreesClassifier(n_estimators=160, max_depth=12, min_samples_leaf=4,
                                     max_features=0.85, class_weight="balanced",
                                     n_jobs=2, random_state=43),
            ),
            "sklearn_hist_gradient_boosting": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05,
                                               max_leaf_nodes=15, l2_regularization=2.0,
                                               random_state=43),
            ),
        }
        try:
            from xgboost import XGBClassifier
            models["xgboost"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                XGBClassifier(n_estimators=160, max_depth=4, learning_rate=0.04,
                              subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                              eval_metric="logloss", n_jobs=2, random_state=43),
            )
        except Exception:
            pass
        try:
            from lightgbm import LGBMClassifier
            models["lightgbm"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                LGBMClassifier(n_estimators=160, learning_rate=0.04, num_leaves=15,
                               class_weight="balanced", verbosity=-1, n_jobs=2,
                               random_state=43),
            )
        except Exception:
            pass
        try:
            from catboost import CatBoostClassifier
            models["catboost"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                CatBoostClassifier(iterations=160, depth=5, learning_rate=0.045,
                                   loss_function="Logloss", verbose=False,
                                   allow_writing_files=False, random_seed=43,
                                   thread_count=2),
            )
        except Exception:
            pass
        return models

    fitted, unavailable = {}, []
    for target, labeler in BINARY_TARGETS.items():
        labels = [labeler(home, away) for home, away in scorelines]
        positives = sum(labels)
        if positives < 10 or len(labels) - positives < 10:
            unavailable.append(target + ":insufficient_class_coverage")
            continue
        target_models = {}
        for name, estimator in candidates_for(target).items():
            try:
                estimator.fit(parsed_features, labels)
                target_models[name] = estimator
            except Exception:
                unavailable.append(target + ":" + name + ":fit_failed")
        fitted[target] = target_models
    return {"models": fitted, "samples": len(parsed_features), "unavailable": unavailable}


def predict_framework_market_candidates(bundle, features):
    """Return averaged event probabilities for independent goal/BTTS candidates."""
    if not bundle or not bundle.get("models"):
        return {}
    row = []
    for name in FEATURE_NAMES:
        value = (features or {}).get(name)
        try:
            row.append(float(value) if value is not None else None)
        except (TypeError, ValueError, OverflowError):
            row.append(None)
    output = {}
    for target, models in bundle["models"].items():
        probabilities = []
        for estimator in models.values():
            try:
                raw = estimator.predict_proba([row])[0]
                classes = estimator[-1].classes_
                probability = next((float(p) for cls, p in zip(classes, raw) if int(cls) == 1), 0.0)
                probabilities.append(max(0.0, min(1.0, probability)))
            except Exception:
                continue
        if probabilities:
            output[target] = sum(probabilities) / len(probabilities)
    return output


CORNER_MARKET_TARGETS = {
    "total_corners_over_7_5": lambda home, away: int(home + away > 7.5),
    "total_corners_over_8_5": lambda home, away: int(home + away > 8.5),
    "total_corners_over_9_5": lambda home, away: int(home + away > 9.5),
    "total_corners_over_10_5": lambda home, away: int(home + away > 10.5),
    "home_corners_over_3_5": lambda home, away: int(home > 3.5),
    "home_corners_over_4_5": lambda home, away: int(home > 4.5),
    "home_corners_over_5_5": lambda home, away: int(home > 5.5),
    "away_corners_over_3_5": lambda home, away: int(away > 3.5),
    "away_corners_over_4_5": lambda home, away: int(away > 4.5),
    "away_corners_over_5_5": lambda home, away: int(away > 5.5),
}


def train_framework_corner_candidates(records, minimum_samples=150):
    """Train independent corner-market classifiers from observed historical corners."""
    from math import isfinite
    matrix, corner_counts = [], []
    for record in records:
        if len(record) < 5 or record[3] is None or record[4] is None:
            continue
        try:
            features = json.loads(record[0]) if isinstance(record[0], str) else record[0]
            home, away = float(record[3]), float(record[4])
            if home < 0 or away < 0:
                continue
            row = []
            for name in FEATURE_NAMES:
                value = (features or {}).get(name)
                try:
                    number = float(value)
                    row.append(number if isfinite(number) else None)
                except (TypeError, ValueError, OverflowError):
                    row.append(None)
            matrix.append(row)
            corner_counts.append((home, away))
        except (TypeError, ValueError, KeyError, OverflowError):
            continue
    if len(matrix) < int(minimum_samples):
        return {"models": {}, "samples": len(matrix),
                "unavailable": ["insufficient_corner_training_data"]}

    try:
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    except Exception:
        return {"models": {}, "samples": len(matrix),
                "unavailable": ["scikit-learn"]}

    fitted, unavailable = {}, []
    for target, labeler in CORNER_MARKET_TARGETS.items():
        labels = [labeler(home, away) for home, away in corner_counts]
        positives = sum(labels)
        if positives < 10 or len(labels) - positives < 10:
            unavailable.append(target + ":insufficient_class_coverage")
            continue
        estimators = {
            "sklearn_extra_trees": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                ExtraTreesClassifier(n_estimators=160, max_depth=12, min_samples_leaf=4,
                                     max_features=0.85, class_weight="balanced",
                                     n_jobs=2, random_state=44),
            ),
            "sklearn_hist_gradient_boosting": make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                HistGradientBoostingClassifier(max_iter=160, learning_rate=0.05,
                                               max_leaf_nodes=15, l2_regularization=2.0,
                                               random_state=44),
            ),
        }
        try:
            from xgboost import XGBClassifier
            estimators["xgboost"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.04,
                              subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                              eval_metric="logloss", n_jobs=2, random_state=44),
            )
        except Exception:
            unavailable.append("xgboost")
        try:
            from lightgbm import LGBMClassifier
            estimators["lightgbm"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                LGBMClassifier(n_estimators=150, learning_rate=0.04, num_leaves=15,
                               class_weight="balanced", verbosity=-1, n_jobs=2,
                               random_state=44),
            )
        except Exception:
            unavailable.append("lightgbm")
        try:
            from catboost import CatBoostClassifier
            estimators["catboost"] = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                CatBoostClassifier(iterations=150, depth=5, learning_rate=0.045,
                                   loss_function="Logloss", verbose=False,
                                   allow_writing_files=False, random_seed=44,
                                   thread_count=2),
            )
        except Exception:
            unavailable.append("catboost")
        target_models = {}
        for name, estimator in estimators.items():
            try:
                estimator.fit(matrix, labels)
                target_models[name] = estimator
            except Exception:
                unavailable.append(target + ":" + name + ":fit_failed")
        fitted[target] = target_models
    return {"models": fitted, "samples": len(matrix), "unavailable": unavailable}


def predict_framework_corner_candidates(bundle, features):
    """Average framework probabilities for total and team-corner markets."""
    if not bundle or not bundle.get("models"):
        return {}
    row = []
    for name in FEATURE_NAMES:
        value = (features or {}).get(name)
        try:
            row.append(float(value) if value is not None else None)
        except (TypeError, ValueError, OverflowError):
            row.append(None)
    output = {}
    for target, models in bundle["models"].items():
        probabilities = []
        for estimator in models.values():
            try:
                raw = estimator.predict_proba([row])[0]
                probability = next(
                    (float(p) for cls, p in zip(estimator[-1].classes_, raw) if int(cls) == 1),
                    0.0,
                )
                probabilities.append(max(0.0, min(1.0, probability)))
            except Exception:
                continue
        if probabilities:
            output[target] = sum(probabilities) / len(probabilities)
    return output



def framework_model_diagnostics(bundle, top_features=6):
    """Summarize trained framework families and supported tree feature importances."""
    if not bundle:
        return {"samples": 0, "models": [], "unavailable": ["not_trained"],
                "feature_importance": {}}
    importance_by_model = {}
    for name, pipeline in bundle.get("models", {}).items():
        try:
            estimator = pipeline[-1]
            importances = getattr(estimator, "feature_importances_", None)
            if importances is None:
                continue
            try:
                feature_names = list(pipeline[0].get_feature_names_out(FEATURE_NAMES))
            except Exception:
                feature_names = list(FEATURE_NAMES)
            if len(feature_names) != len(importances):
                continue
            ranked = sorted(
                zip(feature_names, (float(value) for value in importances)),
                key=lambda item: item[1], reverse=True,
            )[:max(1, int(top_features))]
            importance_by_model[name] = [
                {"feature": feature, "importance": importance}
                for feature, importance in ranked
            ]
        except Exception:
            continue
    return {
        "samples": int(bundle.get("samples", 0)),
        "class_counts": list(bundle.get("class_counts", [])),
        "models": sorted(bundle.get("models", {}).keys()),
        "unavailable": list(bundle.get("unavailable", [])),
        "feature_importance": importance_by_model,
    }
