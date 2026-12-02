"""Chronological, leakage-safe backtesting for the existing football model.

Each calendar day's fixtures are forecast using completed matches strictly before
that day. Results from the same day are added only after all forecasts for that
day have been generated. The production prediction formula is not modified.
"""
import json
import sqlite3
from collections import defaultdict
from math import log, sqrt

from model_ensemble import predict_ensemble
from corners_engine import predict_corner_markets
from machine_learning import (BASE_FEATURE_NAMES, FEATURE_NAMES, build_model_features, predict_outcome, train_outcome_model, train_binary_market_model, predict_binary_market, BINARY_MARKET_TARGETS)
from elo_rating import EloRatingSystem
from advanced_metrics import extract_match_team_metrics, build_match_advanced_features, METRIC_KEYS
from ai_engine import train_ai_engine, predict_ai_engine
from recency_weighting import build_recency_weighted_profile
from time import perf_counter


def _team_key(name, country=None):
    import re
    normalized_country = str(country or "").strip().casefold()
    normalized_name = re.sub(r"[^a-z0-9]", "", str(name or "").casefold())
    return (normalized_country, normalized_name) if normalized_name else ""


def _profile(history):
    rows = history[-10:]
    if not rows:
        return None
    scored = [item["scored"] for item in rows]
    conceded = [item["conceded"] for item in rows]
    wins = sum(1 for item in rows if item["scored"] > item["conceded"])
    draws = sum(1 for item in rows if item["scored"] == item["conceded"])
    losses = len(rows) - wins - draws
    return {
        "played": len(rows),
        "scored_avg": sum(scored) / len(rows),
        "conceded_avg": sum(conceded) / len(rows),
        "wins": wins, "draws": draws, "losses": losses,
        "clean_sheets": sum(1 for item in rows if item["conceded"] == 0),
        "failed_to_score": sum(1 for item in rows if item["scored"] == 0),
    }


def _build_backtest_profile(history, strategy="baseline"):
    """Select the team-profile builder for controlled chronological experiments."""
    if strategy == "baseline":
        return _profile(history)
    if strategy == "recency_weighted":
        return build_recency_weighted_profile(history, window=10, half_life_matches=5.0)
    raise ValueError("Unknown profile strategy: %s" % strategy)


def _corner_averages(history):
    observed = [item for item in history if item.get("corners_for") is not None
                and item.get("corners_against") is not None][-3:]
    if len(observed) < 3:
        return None
    return (
        sum(item["corners_for"] for item in observed) / len(observed),
        sum(item["corners_against"] for item in observed) / len(observed),
    )


def _market_add(stats, name, predicted, actual, probability=None, brier_value=None,
                raw_probability=None, baseline_probability=None, baseline_brier_value=None,
                raw_brier_value=None):
    item = stats.setdefault(name, {
        "graded": 0, "correct": 0, "brier_sum": 0.0, "raw_brier_sum": 0.0,
        "baseline_brier_sum": 0.0, "baseline_graded": 0, "event_count": 0,
    })
    item["graded"] += 1
    correct = bool(predicted == actual)
    item["correct"] += int(correct)
    if brier_value is not None:
        item["brier_sum"] += float(brier_value)
        item["raw_brier_sum"] += float(
            brier_value if raw_brier_value is None else raw_brier_value
        )
        if baseline_brier_value is not None:
            item["baseline_brier_sum"] += float(baseline_brier_value)
            item["baseline_graded"] += 1
    elif probability is not None:
        p = max(0.0, min(1.0, float(probability)))
        raw_p = p if raw_probability is None else max(0.0, min(1.0, float(raw_probability)))
        observed = float(bool(actual))
        item["brier_sum"] += (p - observed) ** 2
        item["raw_brier_sum"] += (raw_p - observed) ** 2
        if baseline_probability is not None:
            baseline_p = max(0.0, min(1.0, float(baseline_probability)))
            item["baseline_brier_sum"] += (baseline_p - observed) ** 2
            item["baseline_graded"] += 1
    if ("Over " in name or "Under " in name or name.startswith("BTTS ")
            or name.startswith("Corners ") or name.startswith("Home team corners ")
            or name.startswith("Away team corners ") or name.startswith("Double Chance ")) and isinstance(actual, bool):
        item["event_count"] += int(actual)


def _prequential_calibrate(probability, prior_samples, min_samples=30,
                           prior_strength=30, bin_count=10):
    """Shrink a probability toward outcomes observed in its raw-probability bin.

    Only samples from already completed dates may be supplied by the caller.
    The raw probability acts as a prior, preventing small bins from overreacting.
    """
    raw = max(0.0, min(1.0, float(probability)))
    index = min(bin_count - 1, int(raw * bin_count))
    matching = [
        (float(p), bool(outcome)) for p, outcome in prior_samples
        if min(bin_count - 1, int(max(0.0, min(1.0, float(p))) * bin_count)) == index
    ]
    if len(matching) < int(min_samples):
        return raw
    observed_sum = sum(int(outcome) for _, outcome in matching)
    return (observed_sum + int(prior_strength) * raw) / (len(matching) + int(prior_strength))


def _prequential_calibrate_from_bins(probability, prior_bins, min_samples=30,
                                    prior_strength=30, bin_count=10):
    """O(1) equivalent of _prequential_calibrate using per-bin running totals."""
    raw = max(0.0, min(1.0, float(probability)))
    index = min(bin_count - 1, int(raw * bin_count))
    count, observed_sum = prior_bins[index]
    if count < int(min_samples):
        return raw
    return (observed_sum + int(prior_strength) * raw) / (count + int(prior_strength))


def _finalize_market_stats(stats):
    output = {}
    for name, item in sorted(stats.items()):
        output[name] = {
            "graded": item["graded"],
            "correct": item["correct"],
            "accuracy": item["correct"] / item["graded"] if item["graded"] else None,
            "selection_accuracy": item["correct"] / item["graded"] if item["graded"] else None,
            "observed_event_rate": (
                item["event_count"] / item["graded"]
                if item["event_count"] or ("Over " in name or "Under " in name or name.startswith("BTTS ") or name.startswith("Double Chance "))
                else item["correct"] / item["graded"]
                if name.startswith("Correct score") and item["graded"] else None
            ),
            "brier_score": item["brier_sum"] / item["graded"] if item["graded"] else None,
            "raw_brier_score": item["raw_brier_sum"] / item["graded"] if item["graded"] else None,
            "baseline_brier_score": (
                item["baseline_brier_sum"] / item["graded"]
                if item["baseline_graded"] else None
            ),
            "baseline_improvement": (
                (item["baseline_brier_sum"] - item["brier_sum"]) / item["graded"]
                if item["graded"] and item["baseline_graded"] == item["graded"] else None
            ),
            "sample_size_status": (
                "LOW SAMPLE — do not rely" if item["graded"] < 30 else
                "CAUTION — limited evidence" if item["graded"] < 100 else
                "ADEQUATE SAMPLE"
            ),
        }
    return output


def _wilson_interval(successes, total, z=1.96):
    """Return the two-sided Wilson score interval for a binomial event rate."""
    n = int(total)
    if n <= 0:
        return None, None
    observed = max(0, min(n, int(successes))) / n
    z_squared = float(z) ** 2
    denominator = 1.0 + z_squared / n
    center = (observed + z_squared / (2.0 * n)) / denominator
    margin = (
        float(z) * sqrt(
            (observed * (1.0 - observed) + z_squared / (4.0 * n)) / n
        ) / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _calibration_bins(samples, bin_count=10):
    """Reliability bins; flag overconfidence only beyond sampling uncertainty."""
    bins = [{"lower": i / bin_count, "upper": (i + 1) / bin_count,
             "count": 0, "probability_sum": 0.0, "observed_sum": 0}
            for i in range(bin_count)]
    for probability, observed in samples:
        p = max(0.0, min(1.0, float(probability)))
        index = min(bin_count - 1, int(p * bin_count))
        item = bins[index]
        item["count"] += 1
        item["probability_sum"] += p
        item["observed_sum"] += int(bool(observed))
    output = []
    for item in bins:
        count = item["count"]
        mean_probability = item["probability_sum"] / count if count else None
        observed_rate = item["observed_sum"] / count if count else None
        _, observed_upper_95 = _wilson_interval(item["observed_sum"], count)
        statistically_overconfident = bool(
            count >= 30 and mean_probability is not None
            and observed_upper_95 is not None
            and mean_probability > observed_upper_95
        )
        output.append({
            "range": f"{item['lower']:.1f}-{item['upper']:.1f}",
            "count": count,
            "mean_probability": mean_probability,
            "observed_rate": observed_rate,
            "absolute_gap": abs(mean_probability - observed_rate) if count else None,
            "signed_gap": mean_probability - observed_rate if count else None,
            "observed_rate_upper_95": observed_upper_95,
            "sample_size_status": (
                "LOW SAMPLE — do not rely" if count < 30 else
                "CAUTION — limited evidence" if count < 100 else
                "ADEQUATE SAMPLE"
            ) if count else "NO DATA",
            "overconfident": statistically_overconfident,
            "overconfidence_evidence": (
                "Probability exceeds the 95% Wilson upper bound"
                if statistically_overconfident else
                "No statistically clear overconfidence signal"
                if count >= 30 else "Insufficient sample for an overconfidence test"
            ),
        })
    return output


def _binary_threshold_sweep(samples, thresholds=(0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)):
    """Evaluate draw classification thresholds without changing probability scores."""
    output = []
    for threshold in thresholds:
        tp = fp = fn = tn = 0
        for probability, actual in samples:
            predicted = float(probability) >= float(threshold)
            if predicted and actual:
                tp += 1
            elif predicted:
                fp += 1
            elif actual:
                fn += 1
            else:
                tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        total = tp + fp + fn + tn
        output.append({
            "threshold": float(threshold), "graded": total,
            "predicted_draws": tp + fp, "true_positives": tp,
            "false_positives": fp, "false_negatives": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "classification_accuracy": (tp + tn) / total if total else None,
        })
    return output




def _multiclass_calibration(samples, bin_count=10):
    """Calibration of the most likely 1X2 outcome, not three independent events."""
    return _calibration_bins(samples, bin_count)


def run_historical_backtest(database_path, from_year=2020, minimum_history=5, max_matches=None, profile_strategy="baseline", form_draw_strategy="production"):
    """Run a chronological backtest against completed local historical matches."""
    started_at = perf_counter()
    if profile_strategy not in ("baseline", "recency_weighted"):
        raise ValueError("profile_strategy must be 'baseline' or 'recency_weighted'.")
    if form_draw_strategy not in ("production", "baseline", "goal_anchored"):
        raise ValueError("form_draw_strategy must be 'production', 'baseline' or 'goal_anchored'.")
    if int(minimum_history) < 1:
        raise ValueError("minimum_history must be at least one.")
    db = sqlite3.connect(str(database_path))
    db.row_factory = sqlite3.Row
    try:
        rows = db.execute("""
            SELECT fixture_id, league_id, season, competition, country, match_date,
                   home_team_id, home_team, away_team_id, away_team,
                   home_goals, away_goals, stats_json
            FROM historical_matches
            WHERE match_date >= ? AND status IN ('FT','AET','PEN')
              AND home_goals IS NOT NULL AND away_goals IS NOT NULL
              AND trim(COALESCE(home_team,'')) != ''
              AND trim(COALESCE(away_team,'')) != ''
            ORDER BY match_date ASC, fixture_id ASC
        """, (f"{int(from_year):04d}-01-01",)).fetchall()
    finally:
        db.close()

    histories = defaultdict(list)
    elo = EloRatingSystem()
    elo_evaluated = 0
    elo_brier_sum = elo_log_loss_sum = 0.0
    elo_correct = 0
    league_outcomes = defaultdict(lambda: [0, 0, 0])
    by_competition = defaultdict(lambda: {
        "matches": 0, "model_correct": 0, "model_brier_sum": 0.0,
        "model_log_loss_sum": 0.0, "baseline_brier_sum": 0.0,
        "baseline_log_loss_sum": 0.0,
    })
    market_stats = {}
    model_comparison = {}
    ml_component_names = (
        "AI audit: Production baseline (raw)",
        "AI audit: Core ML (6 features, raw)",
        "AI audit: Core + Elo ML (8 features, raw)",
        "AI audit: Full ML (56 features, raw)",
        "AI audit: Full-feature ML-assisted ensemble (raw)",
        "AI audit: Framework AI ensemble (raw)",
        "AI audit: Live 45/15/20/20 framework-assisted ensemble (raw)",
    )
    ml_audit_stats = {
        name: {"matches": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0}
        for name in ml_component_names
    }
    ml_feature_sets = {
        ml_component_names[1]: BASE_FEATURE_NAMES,
        ml_component_names[2]: BASE_FEATURE_NAMES + ("elo_difference", "elo_expected_home_score"),
        ml_component_names[3]: FEATURE_NAMES,
    }
    ml_models = {}
    framework_ml_model = None
    framework_ml_retrain_count = 0
    ml_training_rows = []
    ml_total_training_examples = 0
    ml_last_training_total = 0
    ml_model = None
    ml_retrain_count = 0
    ml_evaluated = 0
    binary_market_models = {}
    binary_market_stats = {
        target: {"matches": 0, "ml_brier_sum": 0.0, "production_brier_sum": 0.0,
                 "ml_log_loss_sum": 0.0, "production_log_loss_sum": 0.0,
                 "ml_correct": 0, "paired_delta_sum": 0.0, "paired_delta_sq_sum": 0.0}
        for target in BINARY_MARKET_TARGETS
    }
    binary_market_retrain_count = 0
    binary_market_last_training_total = 0
    calibration_samples = defaultdict(list)
    raw_calibration_samples = defaultdict(list)
    # Running raw-probability-bin counts avoid rescanning every prior match.
    # Updates are deferred until the end of each date to preserve leakage control.
    market_calibration_bins = defaultdict(lambda: [[0, 0] for _ in range(10)])
    market_calibration_training_counts = defaultdict(int)
    # One-vs-rest 1X2 calibration; results from a date are withheld until all
    # forecasts for that date have been generated.
    outcome_calibration_bins = {
        name: [[0, 0] for _ in range(10)]
        for name in ("home_win", "draw", "away_win")
    }
    pending_outcome_calibration = defaultdict(list)
    draw_samples = []
    raw_draw_samples = []
    draw_competition = defaultdict(lambda: {"n": 0, "draws": 0, "brier": 0.0, "log_loss": 0.0, "correct": 0})
    draw_periods = defaultdict(lambda: {"n": 0, "draws": 0, "brier": 0.0, "log_loss": 0.0, "correct": 0})
    draw_tp = draw_fp = draw_fn = 0
    draw_brier_sum = draw_log_loss_sum = draw_raw_brier_sum = draw_raw_log_loss_sum = 0.0
    market_event_history = defaultdict(lambda: [0, 0])
    score_baseline_history = defaultdict(lambda: {"matches": 0, "scores": defaultdict(int)})
    score_top1_correct = score_top5_correct = score_graded = 0
    corner_graded = 0
    skipped_insufficient_history = 0
    advanced_feature_coverage = {name: {"home_samples": 0, "away_samples": 0, "both_teams_available": 0} for name in METRIC_KEYS}
    advanced_feature_matches = 0
    evaluated = 0
    brier_sum = log_loss_sum = baseline_brier_sum = baseline_log_loss_sum = 0.0
    daily_groups = defaultdict(list)
    for row in rows:
        daily_groups[row["match_date"]].append(row)

    # Grouping by date ensures a fixture cannot use another result from the same day.
    for match_date in sorted(daily_groups):
        day_rows = daily_groups[match_date]
        if ml_total_training_examples >= 200 and (
            not ml_models or ml_total_training_examples - ml_last_training_total >= 2000
        ):
            candidate_models = {
                name: train_outcome_model(
                    ml_training_rows, minimum_samples=200, epochs=40,
                    feature_names=feature_names,
                )
                for name, feature_names in ml_feature_sets.items()
            }
            if all(candidate_models.values()):
                ml_models = candidate_models
                ml_model = ml_models[ml_component_names[3]]
                ml_last_training_total = ml_total_training_examples
                ml_retrain_count += 1
            # Framework models are trained only on prior-date rows, on the same
            # 4,000-example rolling window as the established ML audit.
            framework_candidate = train_ai_engine(
                ml_training_rows, minimum_samples=200, max_estimators=100,
                include_torch=False,
            )
            if framework_candidate:
                framework_ml_model = framework_candidate
                framework_ml_retrain_count += 1
            if (not binary_market_models or
                    ml_total_training_examples - binary_market_last_training_total >= 2000):
                trained_binary = {}
                for target in BINARY_MARKET_TARGETS:
                    model = train_binary_market_model(
                        ml_training_rows, target, minimum_samples=200, epochs=40,
                        feature_names=FEATURE_NAMES,
                    )
                    if model:
                        trained_binary[target] = model
                # Keep independently trainable targets; a sparse target must not block others.
                binary_market_models.update(trained_binary)
                if trained_binary:
                    binary_market_last_training_total = ml_total_training_examples
                    binary_market_retrain_count += 1
        pending_ml_training_rows = []
        pending_market_calibration = defaultdict(list)
        # All forecasts for this date must use Elo ratings from earlier dates only.
        for row in day_rows:
            home_key, away_key = _team_key(row["home_team"], row["country"]), _team_key(row["away_team"], row["country"])
            if not home_key or not away_key or home_key == away_key:
                skipped_insufficient_history += 1
                continue
            home_history, away_history = histories[home_key], histories[away_key]
            home_profile = _build_backtest_profile(home_history, profile_strategy)
            away_profile = _build_backtest_profile(away_history, profile_strategy)
            if (home_profile is None or away_profile is None
                    or home_profile["played"] < int(minimum_history)
                    or away_profile["played"] < int(minimum_history)):
                skipped_insufficient_history += 1
                continue

            competition_identity = (
                str(row["country"] or "").strip(),
                str(row["league_id"] or "").strip(),
                str(row["competition"] or "Unknown").strip(),
            )
            home_elo = elo.rating(competition_identity, row["home_team"])
            away_elo = elo.rating(competition_identity, row["away_team"])
            try:
                forecast = predict_ensemble(
                    home_profile, away_profile,
                    elo_home_rating=home_elo, elo_away_rating=away_elo,
                    form_draw_strategy=form_draw_strategy,
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                skipped_insufficient_history += 1
                continue

            markets = forecast["markets"]
            advanced_features = build_match_advanced_features(home_history, away_history)
            advanced_feature_matches += 1
            for metric, coverage in advanced_features["coverage"].items():
                item = advanced_feature_coverage[metric]
                item["home_samples"] += int(coverage["home_samples"] > 0)
                item["away_samples"] += int(coverage["away_samples"] > 0)
                item["both_teams_available"] += int(coverage["available_for_both"])
            actual_home, actual_away = int(row["home_goals"]), int(row["away_goals"])
            ml_features = build_model_features(
                home_profile, away_profile, forecast["home_xg"], forecast["away_xg"],
                elo_home_rating=home_elo, elo_away_rating=away_elo,
                advanced_features=advanced_features,
            )
            pending_ml_training_rows.append((json.dumps(ml_features, sort_keys=True), actual_home, actual_away))
            binary_target_events = {
                "over_1_5": (float(markets["over"]["1.5"]), actual_home + actual_away > 1.5),
                "over_2_5": (float(markets["over"]["2.5"]), actual_home + actual_away > 2.5),
                "over_3_5": (float(markets["over"]["3.5"]), actual_home + actual_away > 3.5),
                "btts_yes": (float(markets["btts_yes"]), actual_home > 0 and actual_away > 0),
            }
            for target, (production_probability, actual_event) in binary_target_events.items():
                binary_model = binary_market_models.get(target)
                if not binary_model:
                    continue
                ml_probability = predict_binary_market(binary_model, ml_features)
                if ml_probability is None:
                    continue
                observed = float(bool(actual_event))
                production_probability = max(1e-12, min(1.0 - 1e-12, production_probability))
                ml_probability = max(1e-12, min(1.0 - 1e-12, float(ml_probability)))
                stats = binary_market_stats[target]
                stats["matches"] += 1
                stats["ml_brier_sum"] += (ml_probability - observed) ** 2
                stats["production_brier_sum"] += (production_probability - observed) ** 2
                stats["ml_log_loss_sum"] += -(observed * log(ml_probability) + (1.0 - observed) * log(1.0 - ml_probability))
                stats["production_log_loss_sum"] += -(observed * log(production_probability) + (1.0 - observed) * log(1.0 - production_probability))
                stats["ml_correct"] += int((ml_probability >= 0.5) == bool(actual_event))
                delta = (ml_probability - observed) ** 2 - (production_probability - observed) ** 2
                stats["paired_delta_sum"] += delta
                stats["paired_delta_sq_sum"] += delta * delta
            if ml_models:
                ml_keys = ("home_win", "draw", "away_win")
                goal_probs = forecast["goal_model"]
                form_probs = forecast["form_model"]
                production_probs = {key: 0.75 * float(goal_probs[key]) + 0.25 * float(form_probs[key]) for key in ml_keys}
                core_probabilities = predict_outcome(ml_models[ml_component_names[1]], ml_features)
                elo_probabilities = predict_outcome(ml_models[ml_component_names[2]], ml_features)
                full_probabilities = predict_outcome(ml_models[ml_component_names[3]], ml_features)
                framework_probabilities = (
                    predict_ai_engine(framework_ml_model, ml_features)
                    if framework_ml_model else None
                ) or full_probabilities
                hybrid_probs = {
                    key: 0.60 * float(goal_probs[key]) + 0.20 * float(form_probs[key]) + 0.20 * float(full_probabilities[key])
                    for key in ml_keys
                }
                elo_probs = forecast.get("elo_model") or {}
                framework_live_probs = {
                    key: 0.45 * float(goal_probs[key])
                    + 0.15 * float(form_probs[key])
                    + 0.20 * float(elo_probs.get(key, goal_probs[key]))
                    + 0.20 * float(framework_probabilities[key])
                    for key in ml_keys
                }
                actual_index = 0 if actual_home > actual_away else (2 if actual_home < actual_away else 1)
                actual_vector = [1.0 if index == actual_index else 0.0 for index in range(3)]
                candidate_models = {
                    ml_component_names[0]: production_probs,
                    ml_component_names[1]: core_probabilities,
                    ml_component_names[2]: elo_probabilities,
                    ml_component_names[3]: full_probabilities,
                    ml_component_names[4]: hybrid_probs,
                    ml_component_names[5]: framework_probabilities,
                    ml_component_names[6]: framework_live_probs,
                }
                fixture_brier_scores = {}
                for candidate_name, candidate in candidate_models.items():
                    values = [max(1e-12, float(candidate[key])) for key in ml_keys]
                    total = sum(values)
                    values = [value / total for value in values]
                    predicted = max(range(3), key=lambda index: values[index])
                    brier = sum((values[index] - actual_vector[index]) ** 2 for index in range(3)) / 3.0
                    loss = -log(max(values[actual_index], 1e-15))
                    fixture_brier_scores[candidate_name] = brier
                    stats = ml_audit_stats[candidate_name]
                    stats["matches"] += 1
                    stats["correct"] += int(predicted == actual_index)
                    stats["brier_sum"] += brier
                    stats["log_loss_sum"] += loss
                production_brier = fixture_brier_scores[ml_component_names[0]]
                for candidate_name, candidate_brier in fixture_brier_scores.items():
                    stats = ml_audit_stats[candidate_name]
                    delta = candidate_brier - production_brier
                    stats["paired_delta_sum"] = stats.get("paired_delta_sum", 0.0) + delta
                    stats["paired_delta_sq_sum"] = stats.get("paired_delta_sq_sum", 0.0) + delta * delta
                ml_evaluated += 1
            def record_binary_market(name, raw_probability, actual_event):
                raw_p = max(0.0, min(1.0, float(raw_probability)))
                probability = _prequential_calibrate_from_bins(
                    raw_p, market_calibration_bins[name]
                )
                prior_count, prior_events = market_event_history[name]
                baseline_p = (prior_events + 1.0) / (prior_count + 2.0)
                observed = bool(actual_event)
                _market_add(
                    market_stats, name, probability >= 0.5, observed, probability,
                    raw_probability=raw_p, baseline_probability=baseline_p,
                )
                calibration_samples[name].append((probability, observed))
                raw_calibration_samples[name].append((raw_p, observed))
                pending_market_calibration[name].append((raw_p, observed))
            actual_outcome = 0 if actual_home > actual_away else (2 if actual_home < actual_away else 1)
            outcome_keys = ("home_win", "draw", "away_win")
            raw_probabilities = [float(markets[key]) for key in outcome_keys]
            raw_predicted_outcome = max(range(3), key=lambda index: raw_probabilities[index])
            probabilities = [
                _prequential_calibrate_from_bins(
                    raw_probability, outcome_calibration_bins[key]
                )
                for key, raw_probability in zip(outcome_keys, raw_probabilities)
            ]
            calibrated_total = sum(probabilities)
            probabilities = (
                [value / calibrated_total for value in probabilities]
                if calibrated_total > 0 else list(raw_probabilities)
            )
            calibrated_ensemble = dict(zip(outcome_keys, probabilities))
            draw_probability = max(0.0, min(1.0, float(calibrated_ensemble["draw"])))
            raw_draw_probability = max(0.0, min(1.0, float(markets["draw"])))
            actual_draw = actual_outcome == 1
            predicted_draw = draw_probability >= max(float(calibrated_ensemble["home_win"]), float(calibrated_ensemble["away_win"]))
            draw_brier = (draw_probability - float(actual_draw)) ** 2
            draw_log_loss = -log(max(draw_probability if actual_draw else 1.0 - draw_probability, 1e-15))
            raw_draw_brier = (raw_draw_probability - float(actual_draw)) ** 2
            raw_draw_log_loss = -log(max(raw_draw_probability if actual_draw else 1.0 - raw_draw_probability, 1e-15))
            draw_brier_sum += draw_brier
            draw_log_loss_sum += draw_log_loss
            draw_raw_brier_sum += raw_draw_brier
            draw_raw_log_loss_sum += raw_draw_log_loss
            draw_tp += int(predicted_draw and actual_draw)
            draw_fp += int(predicted_draw and not actual_draw)
            draw_fn += int(not predicted_draw and actual_draw)
            draw_samples.append((draw_probability, actual_draw))
            raw_draw_samples.append((raw_draw_probability, actual_draw))
            comp_key = str(row["country"] or "Unknown") + " | " + str(row["competition"] or "Unknown") + " | " + str(row["season"] or "Unknown")
            draw_group = draw_competition[comp_key]
            draw_group["n"] += 1
            draw_group["draws"] += int(actual_draw)
            draw_group["brier"] += draw_brier
            draw_group["log_loss"] += draw_log_loss
            draw_group["correct"] += int(predicted_draw == actual_draw)
            period_key = str(row["match_date"] or "")[:4] or "Unknown"
            period_group = draw_periods[period_key]
            period_group["n"] += 1
            period_group["draws"] += int(actual_draw)
            period_group["brier"] += draw_brier
            period_group["log_loss"] += draw_log_loss
            period_group["correct"] += int(predicted_draw == actual_draw)
            predicted_outcome = max(range(3), key=lambda index: probabilities[index])
            for key, raw_probability in zip(outcome_keys, raw_probabilities):
                pending_outcome_calibration[key].append(
                    (raw_probability, key == outcome_keys[actual_outcome])
                )
            elo_component = forecast.get("elo_model") or {}
            if elo_component:
                elo_probs = [float(elo_component[key]) for key in outcome_keys]
                elo_prediction = max(range(3), key=lambda index: elo_probs[index])
                elo_brier_sum += sum(
                    (elo_probs[i] - (1.0 if i == actual_outcome else 0.0)) ** 2
                    for i in range(3)
                ) / 3.0
                elo_log_loss_sum += -log(max(elo_probs[actual_outcome], 1e-15))
                elo_correct += int(elo_prediction == actual_outcome)
                elo_evaluated += 1
            component_models = {
                "Goal distribution": forecast.get("goal_model", {}),
                "Recent form": forecast.get("form_model", {}),
                "Elo strength": elo_component,
                "Ensemble": calibrated_ensemble,
            }
            for model_name, component in component_models.items():
                try:
                    component_probs = [float(component[key]) for key in ("home_win", "draw", "away_win")]
                    component_prediction = max(range(3), key=lambda index: component_probs[index])
                    component_brier = sum(
                        (component_probs[i] - (1.0 if i == actual_outcome else 0.0)) ** 2
                        for i in range(3)
                    ) / 3.0
                    component_loss = -log(max(component_probs[actual_outcome], 1e-15))
                    stats = model_comparison.setdefault(model_name, {
                        "matches": 0, "correct": 0, "brier_sum": 0.0, "log_loss_sum": 0.0,
                    })
                    stats["matches"] += 1
                    stats["correct"] += int(component_prediction == actual_outcome)
                    stats["brier_sum"] += component_brier
                    stats["log_loss_sum"] += component_loss
                    calibration_samples[f"{model_name} 1X2"].append(
                        (max(component_probs), component_prediction == actual_outcome)
                    )
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
            actual_vector = [1.0 if index == actual_outcome else 0.0 for index in range(3)]
            model_brier = sum((probabilities[i] - actual_vector[i]) ** 2 for i in range(3)) / 3.0
            model_loss = -log(max(probabilities[actual_outcome], 1e-15))

            league_key = (str(row["country"] or ""), str(row["competition"] or ""))
            prior = league_outcomes[league_key]
            baseline_total = sum(prior)
            baseline_probs = [(prior[i] + 1.0) / (baseline_total + 3.0) for i in range(3)]
            baseline_brier = sum((baseline_probs[i] - actual_vector[i]) ** 2 for i in range(3)) / 3.0
            baseline_loss = -log(max(baseline_probs[actual_outcome], 1e-15))

            group_key = f"{row['country'] or 'Unknown'} | {row['competition'] or 'Unknown'} | {row['season'] or 'Unknown'}"
            group = by_competition[group_key]
            group["matches"] += 1
            group["model_correct"] += int(predicted_outcome == actual_outcome)
            group["model_brier_sum"] += model_brier
            group["model_log_loss_sum"] += model_loss
            group["baseline_brier_sum"] += baseline_brier
            group["baseline_log_loss_sum"] += baseline_loss
            evaluated += 1
            brier_sum += model_brier
            log_loss_sum += model_loss
            baseline_brier_sum += baseline_brier
            baseline_log_loss_sum += baseline_loss
            raw_model_brier = sum(
                (raw_probabilities[i] - actual_vector[i]) ** 2 for i in range(3)
            ) / 3.0
            _market_add(
                market_stats, "1X2", predicted_outcome, actual_outcome,
                brier_value=model_brier, raw_brier_value=raw_model_brier,
                baseline_brier_value=baseline_brier,
            )

            # Grade each Double Chance outcome as its own binary event.
            # Match live inference: derive DC from the pre-DC-calibration
            # 1X2 distribution, which has already received one-vs-rest calibration.
            raw_dc = {
                "Double Chance 1X": probabilities[0] + probabilities[1],
                "Double Chance X2": probabilities[1] + probabilities[2],
                "Double Chance 12": probabilities[0] + probabilities[2],
            }
            actual_dc = {
                "Double Chance 1X": actual_home >= actual_away,
                "Double Chance X2": actual_away >= actual_home,
                "Double Chance 12": actual_home != actual_away,
            }
            for market_name, raw_probability in raw_dc.items():
                record_binary_market(market_name, raw_probability, actual_dc[market_name])
            calibration_samples["1X2 most-likely outcome"].append(
                (max(probabilities), predicted_outcome == actual_outcome)
            )
            raw_calibration_samples["1X2 most-likely outcome"].append(
                (max(raw_probabilities), raw_predicted_outcome == actual_outcome)
            )

            # Correct-score evaluation uses the unchanged Poisson score matrix.
            score_candidates = markets.get("top_scores") or []
            if score_candidates:
                normalized_scores = []
                for candidate in score_candidates:
                    try:
                        sh, sa, sp = candidate
                        normalized_scores.append((int(sh), int(sa), float(sp)))
                    except (TypeError, ValueError):
                        continue
                if normalized_scores:
                    score_graded += 1
                    top_score = max(normalized_scores, key=lambda item: item[2])
                    top1_hit = (top_score[0], top_score[1]) == (actual_home, actual_away)
                    top5_hit = any((sh, sa) == (actual_home, actual_away)
                                   for sh, sa, _ in normalized_scores)
                    score_top1_correct += int(top1_hit)
                    score_top5_correct += int(top5_hit)
                    calibration_samples["Correct score (top 1)"].append((top_score[2], top1_hit))
                    score_league_key = (str(row["country"] or ""), str(row["competition"] or ""))
                    score_history = score_baseline_history[score_league_key]
                    score_key = (top_score[0], top_score[1])
                    baseline_score_probability = (
                        score_history["scores"][score_key] + 1.0
                    ) / (score_history["matches"] + 121.0)
                    _market_add(
                        market_stats, "Correct score (top 1)", top1_hit, True,
                        brier_value=(top_score[2] - float(top1_hit)) ** 2,
                        baseline_brier_value=(baseline_score_probability - float(top1_hit)) ** 2,
                    )

            total_goals = actual_home + actual_away
            for line in (1.5, 2.5, 3.5):
                raw_over = float(markets["over"][str(line)])
                actual_over = total_goals > line
                record_binary_market(f"Over {line}", raw_over, actual_over)
                record_binary_market(f"Under {line}", 1.0 - raw_over, not actual_over)
            btts_probability = float(markets["btts_yes"])
            actual_btts = actual_home > 0 and actual_away > 0
            record_binary_market("BTTS Yes", btts_probability, actual_btts)
            record_binary_market("BTTS No", 1.0 - btts_probability, not actual_btts)

            try:
                corner_data = json.loads(row["stats_json"] or "{}")
            except (TypeError, ValueError):
                corner_data = {}
            home_corners = corner_data.get("home_corners")
            away_corners = corner_data.get("away_corners")
            home_corner_profile = _corner_averages(home_history)
            away_corner_profile = _corner_averages(away_history)
            if (home_corners is not None and away_corners is not None
                    and home_corner_profile and away_corner_profile):
                try:
                    corner_forecast = predict_corner_markets(
                        home_corner_profile[0], home_corner_profile[1],
                        away_corner_profile[0], away_corner_profile[1],
                    )
                    actual_total_corners = float(home_corners) + float(away_corners)
                    for line in (7.5, 8.5, 9.5, 10.5, 11.5):
                        raw_probability = float(corner_forecast["over"][str(float(line))])
                        actual_over = actual_total_corners > line
                        name = f"Corners Over {line}"
                        record_binary_market(name, raw_probability, actual_over)
                        raw_under_probability = 1.0 - raw_probability
                        under_name = f"Corners Under {line}"
                        record_binary_market(under_name, raw_under_probability, not actual_over)
                        corner_graded += 2
                    for prefix, observed, forecast_key in (
                        ("Home team corners", float(home_corners), "home_over"),
                        ("Away team corners", float(away_corners), "away_over"),
                    ):
                        for line in (2.5, 3.5, 4.5, 5.5, 6.5, 7.5):
                            raw_probability = float(corner_forecast[forecast_key][str(float(line))])
                            actual_over = observed > line
                            name = f"{prefix} Over {line}"
                            record_binary_market(name, raw_probability, actual_over)
                            raw_under_probability = 1.0 - raw_probability
                            under_name = f"{prefix} Under {line}"
                            record_binary_market(under_name, raw_under_probability, not actual_over)
                            corner_graded += 2
                except (TypeError, ValueError, KeyError):
                    pass

            if max_matches is not None and evaluated >= int(max_matches):
                break

        # Reveal today's results to Elo only after every same-day forecast.
        # This prevents one fixture's result from affecting another fixture's
        # pre-match rating when multiple fixtures share a calendar date.
        for row in day_rows:
            competition_identity = (
                str(row["country"] or "").strip(),
                str(row["league_id"] or "").strip(),
                str(row["competition"] or "Unknown").strip(),
            )
            elo.update(
                competition_identity,
                row["home_team"], row["away_team"],
                int(row["home_goals"]), int(row["away_goals"]),
            )

        # Reveal this date's market outcomes only after every same-day forecast.
        for market_name, samples in pending_market_calibration.items():
            bins = market_calibration_bins[market_name]
            for probability, outcome in samples:
                raw_probability = max(0.0, min(1.0, float(probability)))
                bin_index = min(9, int(raw_probability * 10))
                bins[bin_index][0] += 1
                bins[bin_index][1] += int(bool(outcome))
            market_calibration_training_counts[market_name] = sum(
                item[0] for item in bins
            )
        for outcome_name, samples in pending_outcome_calibration.items():
            bins = outcome_calibration_bins[outcome_name]
            for probability, outcome in samples:
                bin_index = min(9, int(max(0.0, min(1.0, float(probability))) * 10))
                bins[bin_index][0] += 1
                bins[bin_index][1] += int(bool(outcome))
        pending_outcome_calibration.clear()
        # Advance event-rate baselines from every valid completed fixture, even
        # when the prediction model skipped it for insufficient team history.
        # This remains date-safe: all forecasts for this date are already complete.
        for row in day_rows:
            actual_home, actual_away = int(row["home_goals"]), int(row["away_goals"])

            def add_baseline_event(market_name, outcome):
                market_event_history[market_name][0] += 1
                market_event_history[market_name][1] += int(bool(outcome))

            total_goals = actual_home + actual_away
            for line in (1.5, 2.5, 3.5):
                actual_over = total_goals > line
                add_baseline_event(f"Over {line}", actual_over)
                add_baseline_event(f"Under {line}", not actual_over)
            actual_btts = actual_home > 0 and actual_away > 0
            add_baseline_event("BTTS Yes", actual_btts)
            add_baseline_event("BTTS No", not actual_btts)
            add_baseline_event("Double Chance 1X", actual_home >= actual_away)
            add_baseline_event("Double Chance X2", actual_away >= actual_home)
            add_baseline_event("Double Chance 12", actual_home != actual_away)

            try:
                corner_data = json.loads(row["stats_json"] or "{}")
                home_corners = float(corner_data["home_corners"])
                away_corners = float(corner_data["away_corners"])
            except (TypeError, ValueError, KeyError):
                continue

            total_corners = home_corners + away_corners
            for line in (7.5, 8.5, 9.5, 10.5, 11.5):
                actual_over = total_corners > line
                add_baseline_event(f"Corners Over {line}", actual_over)
                add_baseline_event(f"Corners Under {line}", not actual_over)
            for prefix, observed in (
                ("Home team corners", home_corners),
                ("Away team corners", away_corners),
            ):
                for line in (2.5, 3.5, 4.5, 5.5, 6.5, 7.5):
                    actual_over = observed > line
                    add_baseline_event(f"{prefix} Over {line}", actual_over)
                    add_baseline_event(f"{prefix} Under {line}", not actual_over)

        ml_training_rows.extend(pending_ml_training_rows)
        ml_total_training_examples += len(pending_ml_training_rows)
        if len(ml_training_rows) > 4000:
            ml_training_rows = ml_training_rows[-4000:]

        # Only results from the completed date become available to later dates.
        for row in day_rows:
            league_key = (str(row["country"] or ""), str(row["competition"] or ""))
            actual_home, actual_away = int(row["home_goals"]), int(row["away_goals"])
            actual_outcome = 0 if actual_home > actual_away else (2 if actual_home < actual_away else 1)
            league_outcomes[league_key][actual_outcome] += 1
            score_history = score_baseline_history[league_key]
            score_history["matches"] += 1
            score_history["scores"][(actual_home, actual_away)] += 1

        for row in day_rows:
            home_key, away_key = _team_key(row["home_team"], row["country"]), _team_key(row["away_team"], row["country"])
            if not home_key or not away_key or home_key == away_key:
                continue
            match_metrics = extract_match_team_metrics(
                row["stats_json"], row["home_team_id"], row["away_team_id"]
            )
            hc = match_metrics["home"].get("corners")
            ac = match_metrics["away"].get("corners")
            histories[home_key].append({
                "scored": int(row["home_goals"]), "conceded": int(row["away_goals"]),
                "corners_for": hc, "corners_against": ac,
                "advanced_for": match_metrics["home"],
                "advanced_against": match_metrics["away"],
            })
            histories[away_key].append({
                "scored": int(row["away_goals"]), "conceded": int(row["home_goals"]),
                "corners_for": ac, "corners_against": hc,
                "advanced_for": match_metrics["away"],
                "advanced_against": match_metrics["home"],
            })
        if max_matches is not None and evaluated >= int(max_matches):
            break

    if not evaluated:
        return {
            "from_year": int(from_year), "minimum_history": int(minimum_history),
            "profile_strategy": profile_strategy, "form_draw_strategy": form_draw_strategy,
            "execution_seconds": round(perf_counter() - started_at, 3),
            "source_completed_matches": len(rows), "evaluated_matches": 0,
            "skipped_insufficient_history": skipped_insufficient_history,
            "message": "No matches had enough prior team history to evaluate.",
            "by_market": {}, "by_competition_season": [], "by_model": [],
            "calibration_by_market": {}, "correct_score": {"graded": 0, "top1_accuracy": None, "top5_coverage": None},
        }

    groups = []
    for name, item in sorted(by_competition.items()):
        n = item["matches"]
        model_brier = item["model_brier_sum"] / n
        baseline_brier = item["baseline_brier_sum"] / n
        model_loss = item["model_log_loss_sum"] / n
        baseline_loss = item["baseline_log_loss_sum"] / n
        brier_better = model_brier < baseline_brier
        loss_better = model_loss < baseline_loss
        assessment = (
            "Beats baseline" if brier_better and loss_better else
            "Needs attention" if not brier_better and not loss_better else
            "Mixed results"
        )
        groups.append({
            "competition_season": name, "matches": n,
            "accuracy": item["model_correct"] / n,
            "brier_score": model_brier,
            "log_loss": model_loss,
            "baseline_brier_score": baseline_brier,
            "baseline_log_loss": baseline_loss,
            "assessment": assessment,
        })

    # Aggregate across seasons to distinguish persistent competition weaknesses
    # from a single poor campaign. Only seasons with >=100 matches count as
    # evidence for the repeated-season assessment.
    competition_totals = defaultdict(lambda: {
        "seasons": 0, "matches": 0, "seasons_beating": 0,
        "seasons_needing_attention": 0, "model_brier_sum": 0.0,
        "baseline_brier_sum": 0.0, "model_log_loss_sum": 0.0,
        "baseline_log_loss_sum": 0.0,
    })
    for item in groups:
        parts = item["competition_season"].split(" | ")
        competition_name = " | ".join(parts[:2]) if len(parts) >= 3 else item["competition_season"]
        total = competition_totals[competition_name]
        total["seasons"] += 1
        total["matches"] += item["matches"]
        total["model_brier_sum"] += item["brier_score"] * item["matches"]
        total["baseline_brier_sum"] += item["baseline_brier_score"] * item["matches"]
        total["model_log_loss_sum"] += item["log_loss"] * item["matches"]
        total["baseline_log_loss_sum"] += item["baseline_log_loss"] * item["matches"]
        if item["matches"] >= 100 and item["assessment"] == "Beats baseline":
            total["seasons_beating"] += 1
        elif item["matches"] >= 100 and item["assessment"] == "Needs attention":
            total["seasons_needing_attention"] += 1
    competition_diagnostics = []
    for name, item in sorted(competition_totals.items()):
        n = item["matches"]
        model_brier = item["model_brier_sum"] / n
        baseline_brier = item["baseline_brier_sum"] / n
        model_loss = item["model_log_loss_sum"] / n
        baseline_loss = item["baseline_log_loss_sum"] / n
        eligible = item["seasons_beating"] + item["seasons_needing_attention"]
        persistent_weakness = (
            eligible >= 2 and item["seasons_needing_attention"] >= 2
            and model_brier > baseline_brier and model_loss > baseline_loss
        )
        competition_diagnostics.append({
            "competition": name, "seasons": item["seasons"], "matches": n,
            "eligible_seasons": eligible,
            "seasons_beating_baseline": item["seasons_beating"],
            "seasons_needing_attention": item["seasons_needing_attention"],
            "model_brier": model_brier, "baseline_brier": baseline_brier,
            "model_log_loss": model_loss, "baseline_log_loss": baseline_loss,
            "assessment": (
                "Persistent underperformance" if persistent_weakness else
                "Generally beats baseline" if eligible >= 2 and item["seasons_beating"] >= 2 else
                "Mixed / insufficient evidence"
            ),
        })

    source_latest_match_date = max((str(row["match_date"]) for row in rows), default=None)
    live_calibration_profile = {
        "version": 1, "from_year": int(from_year),
        "minimum_history": int(minimum_history),
        "source_completed_matches": len(rows),
        "source_latest_match_date": source_latest_match_date,
        "markets": {
            name: {"bins": bins, "training_samples": sum(item[0] for item in bins)}
            for name, bins in sorted(market_calibration_bins.items())
        },
        "reliability": {
            name: _calibration_bins(samples)
            for name, samples in sorted(calibration_samples.items())
        },
        "outcome_1x2": {
            name: {"bins": bins, "training_samples": sum(item[0] for item in bins)}
            for name, bins in outcome_calibration_bins.items()
        },
    }

    ml_audit_match_counts = {name: item["matches"] for name, item in ml_audit_stats.items()}
    if ml_evaluated and (
        set(ml_audit_match_counts) != set(ml_component_names)
        or set(ml_audit_match_counts.values()) != {ml_evaluated}
    ):
        raise RuntimeError(
            "AI walk-forward comparison integrity failure: model rows do not share one identical fixture cohort."
        )

    return {
        "from_year": int(from_year), "minimum_history": int(minimum_history),
        "profile_strategy": profile_strategy, "form_draw_strategy": form_draw_strategy,
        "execution_seconds": round(perf_counter() - started_at, 3),
        "source_completed_matches": len(rows),
        "source_latest_match_date": source_latest_match_date,
        "live_calibration_profile": live_calibration_profile,
        "competition_diagnostics": competition_diagnostics,
        "evaluated_matches": evaluated,
        "advanced_metrics_features": {
            "evaluated_matches": advanced_feature_matches,
            "by_metric": advanced_feature_coverage,
            "window": 10,
            "missing_values": "Preserved as unavailable; never imputed as zero",
            "leakage_control": "Only completed matches from earlier calendar dates enter rolling histories",
        },
        "skipped_insufficient_history": skipped_insufficient_history,
        "accuracy_1x2": market_stats["1X2"]["correct"] / market_stats["1X2"]["graded"],
        "draw_audit": {
            "graded": len(draw_samples),
            "actual_draws": sum(int(actual) for _, actual in draw_samples),
            "observed_draw_rate": sum(int(actual) for _, actual in draw_samples) / len(draw_samples) if draw_samples else None,
            "mean_predicted_draw_probability": sum(p for p, _ in draw_samples) / len(draw_samples) if draw_samples else None,
            "prediction_accuracy": (draw_tp + (len(draw_samples) - draw_tp - draw_fp - draw_fn)) / len(draw_samples) if draw_samples else None,
            "precision": draw_tp / (draw_tp + draw_fp) if draw_tp + draw_fp else None,
            "recall": draw_tp / (draw_tp + draw_fn) if draw_tp + draw_fn else None,
            "f1_score": (2.0 * draw_tp / (2.0 * draw_tp + draw_fp + draw_fn) if (2 * draw_tp + draw_fp + draw_fn) else 0.0),
            "true_positives": draw_tp, "false_positives": draw_fp, "false_negatives": draw_fn,
            "brier_score": draw_brier_sum / len(draw_samples) if draw_samples else None,
            "log_loss": draw_log_loss_sum / len(draw_samples) if draw_samples else None,
            "raw_brier_score": draw_raw_brier_sum / len(raw_draw_samples) if raw_draw_samples else None,
            "raw_log_loss": draw_raw_log_loss_sum / len(raw_draw_samples) if raw_draw_samples else None,
            "calibration": _calibration_bins(draw_samples),
            "raw_calibration": _calibration_bins(raw_draw_samples),
            "threshold_sweep": _binary_threshold_sweep(draw_samples),
            "raw_threshold_sweep": _binary_threshold_sweep(raw_draw_samples),
            "by_competition_season": [{"competition_season": name, "matches": item["n"], "actual_draw_rate": item["draws"] / item["n"], "prediction_accuracy": item["correct"] / item["n"], "brier_score": item["brier"] / item["n"], "log_loss": item["log_loss"] / item["n"]} for name, item in sorted(draw_competition.items())],
            "by_year": [{"year": name, "matches": item["n"], "actual_draw_rate": item["draws"] / item["n"], "prediction_accuracy": item["correct"] / item["n"], "brier_score": item["brier"] / item["n"], "log_loss": item["log_loss"] / item["n"]} for name, item in sorted(draw_periods.items())],
            "classification_threshold": "Draw predicted when calibrated draw probability is at least as high as both calibrated home-win and away-win probabilities.",
            "leakage_control": "Calibrated probabilities use only prior calendar days; same-day results are withheld until all forecasts for that day are complete.",
        },
        "brier_score_1x2": brier_sum / evaluated,
        "log_loss_1x2": log_loss_sum / evaluated,
        "baseline_brier_score_1x2": baseline_brier_sum / evaluated,
        "baseline_log_loss_1x2": baseline_log_loss_sum / evaluated,
        "corner_market_predictions": corner_graded,
        "correct_score": {
            "graded": score_graded,
            "top1_correct": score_top1_correct,
            "top5_correct": score_top5_correct,
            "top1_accuracy": score_top1_correct / score_graded if score_graded else None,
            "top5_coverage": score_top5_correct / score_graded if score_graded else None,
        },
        "calibration_by_market": {
            name: _calibration_bins(samples) for name, samples in sorted(calibration_samples.items())
        },
        "raw_calibration_by_market": {
            name: _calibration_bins(samples) for name, samples in sorted(raw_calibration_samples.items())
        },
        "market_calibration": {
            "markets": "1X2, Double Chance 1X/X2/12, goals, BTTS and all corner totals/team markets",
            "method": "Separate prequential raw-probability-bin calibration for binary markets, including Double Chance, plus one-vs-rest 1X2 class calibration.",
            "minimum_prior_samples": 30,
            "prior_strength": 30,
            "training_samples_by_market": dict(sorted(market_calibration_training_counts.items())),
            "baseline": "Smoothed historical event rate for the same market using all valid completed matches from earlier dates, including fixtures skipped by the prediction model; 1X2 uses prior competition outcome rates; correct-score top-1 uses add-one-smoothed prior competition score frequencies over an 11x11 score grid.",
            "sample_warnings": "Below 30 observations: low sample; 30–99: caution; 100+: adequate. Overconfidence flags require at least 30 observations and the mean predicted probability to exceed the observed-rate 95% Wilson upper confidence bound.",
            "leakage_control": "Same-day outcomes enter calibration and baseline history only after every forecast for that date is complete.",
            "one_x_two_method": "Calibrate home, draw and away probabilities independently against prior one-vs-rest outcomes, then renormalize to 100%.",
            "one_x_two_training_samples_by_outcome": {
                name: sum(item[0] for item in bins)
                for name, bins in outcome_calibration_bins.items()
            },
        },
        "corner_calibration": {
            "method": "Prequential calibration retained within the generalized market calibration layer.",
            "minimum_prior_samples": 30,
            "prior_strength": 30,
            "training_samples_by_market": {
                name: count for name, count in market_calibration_training_counts.items()
                if name.startswith("Corners ") or name.startswith("Home team corners ")
                or name.startswith("Away team corners ")
            },
            "leakage_control": "Only completed matches from earlier calendar days are used.",
        },
        "elo_walk_forward": {
            "status": "Evaluated" if elo_evaluated else "No eligible matches",
            "matches": elo_evaluated,
            "accuracy": elo_correct / elo_evaluated if elo_evaluated else None,
            "brier_score": elo_brier_sum / elo_evaluated if elo_evaluated else None,
            "log_loss": elo_log_loss_sum / elo_evaluated if elo_evaluated else None,
            "initial_rating": 1500,
            "home_advantage_points": 65,
            "k_factor": 24,
            "leakage_control": "Each date is forecast before any result from that date updates Elo ratings.",
        },
        "by_model": [{
            "model": name,
            "matches": item["matches"],
            "accuracy": item["correct"] / item["matches"] if item["matches"] else None,
            "brier_score": item["brier_sum"] / item["matches"] if item["matches"] else None,
            "log_loss": item["log_loss_sum"] / item["matches"] if item["matches"] else None,
        } for name, item in sorted(model_comparison.items())] + [{
            "model": name,
            "matches": item["matches"],
            "accuracy": item["correct"] / item["matches"] if item["matches"] else None,
            "brier_score": item["brier_sum"] / item["matches"] if item["matches"] else None,
            "log_loss": item["log_loss_sum"] / item["matches"] if item["matches"] else None,
            "brier_delta_vs_production": item.get("paired_delta_sum", 0.0) / item["matches"] if item["matches"] else None,
            "brier_delta_95_ci": (
                [
                    (item["paired_delta_sum"] / item["matches"]) - 1.96 * sqrt(max(0.0, (item["paired_delta_sq_sum"] - item["paired_delta_sum"] ** 2 / item["matches"]) / max(1, item["matches"] - 1)) / item["matches"]),
                    (item["paired_delta_sum"] / item["matches"]) + 1.96 * sqrt(max(0.0, (item["paired_delta_sq_sum"] - item["paired_delta_sum"] ** 2 / item["matches"]) / max(1, item["matches"] - 1)) / item["matches"]),
                ] if item["matches"] > 1 else None
            ),
        } for name, item in sorted(ml_audit_stats.items()) if item["matches"]],
        "binary_market_ml_walk_forward": {
            "status": "Evaluated" if any(item["matches"] for item in binary_market_stats.values()) else "Insufficient prior training history",
            "training_examples_available_at_end": ml_total_training_examples,
            "training_examples_used": min(4000, ml_total_training_examples),
            "retraining_events": binary_market_retrain_count,
            "minimum_training_examples": 200,
            "retraining_policy": "Initial fit after 200 prior-date examples; refit after each additional 2,000 examples; maximum 4,000 most recent examples; 40 epochs. Each target is trained independently and can be unavailable without blocking other targets.",
            "leakage_control": "Models are frozen for each calendar date. That date's labels enter training only after all same-day forecasts are complete.",
            "comparison": "Each binary ML target is compared with the existing production Poisson/form probability on the exact same fixtures. Negative Brier delta means ML improves on production.",
            "markets": {
                target: {
                    "matches": item["matches"],
                    "ml_brier_score": item["ml_brier_sum"] / item["matches"] if item["matches"] else None,
                    "production_brier_score": item["production_brier_sum"] / item["matches"] if item["matches"] else None,
                    "brier_delta_vs_production": item["paired_delta_sum"] / item["matches"] if item["matches"] else None,
                    "brier_delta_95_ci": (
                        [
                            (item["paired_delta_sum"] / item["matches"]) - 1.96 * sqrt(max(0.0, (item["paired_delta_sq_sum"] - item["paired_delta_sum"] ** 2 / item["matches"]) / max(1, item["matches"] - 1)) / item["matches"]),
                            (item["paired_delta_sum"] / item["matches"]) + 1.96 * sqrt(max(0.0, (item["paired_delta_sq_sum"] - item["paired_delta_sum"] ** 2 / item["matches"]) / max(1, item["matches"] - 1)) / item["matches"]),
                        ] if item["matches"] > 1 else None
                    ),
                    "ml_log_loss": item["ml_log_loss_sum"] / item["matches"] if item["matches"] else None,
                    "production_log_loss": item["production_log_loss_sum"] / item["matches"] if item["matches"] else None,
                    "ml_accuracy": item["ml_correct"] / item["matches"] if item["matches"] else None,
                    "sample_size_status": "LOW SAMPLE — do not rely" if item["matches"] < 30 else "CAUTION — limited evidence" if item["matches"] < 100 else "ADEQUATE SAMPLE",
                } for target, item in sorted(binary_market_stats.items())
            },
        },
        "ml_walk_forward": {
            "status": "Evaluated" if ml_evaluated else "Insufficient prior training history",
            "training_examples_available_at_end": ml_total_training_examples,
            "training_examples_used": int(ml_model["samples"]) if ml_model else 0,
            "training_class_counts": ml_model.get("class_counts", {}) if ml_model else {},
            "retraining_events": ml_retrain_count,
            "evaluated_matches": ml_evaluated,
            "common_fixture_count": ml_evaluated,
            "model_match_counts": ml_audit_match_counts,
            "retraining_policy": "Initial fit after 200 prior-date examples; refit after each additional 2,000 examples; maximum 4,000 most recent examples; 40 epochs.",
            "leakage_control": "The model is frozen for each calendar date; that date's labels enter training only after all same-day forecasts are complete.",
            "comparison": "Production baseline, core ML, core-plus-Elo ML, full-feature ML, legacy 60/20/20 ML-assisted blend, framework AI standalone, and the current live 45/15/20/20 Poisson/form/Elo/framework-AI blend are scored on identical ML-active fixtures using raw probabilities.",
            "framework_engine": {
                "status": "Active" if framework_ml_model and framework_ml_model.get("backend_status", {}).get("active_backends") else "Legacy softmax fallback only",
                "active_backends": (framework_ml_model or {}).get("backend_status", {}).get("active_backends", []),
                "components": (framework_ml_model or {}).get("backend_status", {}).get("ensemble_components", []),
                "training_examples_used": (framework_ml_model or {}).get("samples", 0),
                "retraining_events": framework_ml_retrain_count,
                "training_policy": "Prior-date-only training; rolling maximum 4,000 examples; refit alongside the established 2,000-example retraining cadence; PyTorch excluded from the historical audit to keep runtime bounded.",
            },
            "feature_ablation": {
                "core_ml_features": list(BASE_FEATURE_NAMES),
                "elo_ml_features": list(BASE_FEATURE_NAMES + ("elo_difference", "elo_expected_home_score")),
                "full_ml_feature_count": len(FEATURE_NAMES),
                "purpose": "Measure the incremental value of Elo and advanced statistics instead of assuming that more features improve predictions.",
            },
        },
        "by_market": _finalize_market_stats(market_stats),
        "by_competition_season": groups,
        "methodology": (
            "Chronological walk-forward; each match uses only completed matches dated before its match day. "
            "All fixtures on the same calendar day are forecast before any of that day's results are added. "
            "Current Poisson + recent-form weights are unchanged. 1X2 probabilities receive one-vs-rest " 
            "prequential calibration before scoring. The 1X2 benchmark is a smoothed "
            "competition-level outcome-rate baseline using prior results only. Binary goals, BTTS and corner markets use separate "
            "prequential calibrators and smoothed market-specific event-rate baselines. Correct-score top-1 is benchmarked against "
            "prior competition score frequencies with add-one smoothing over an 11x11 score grid. No trained ML, odds, injuries, "
            "lineups, referee or weather inputs are used in the existing-market test. A separate leakage-safe ML walk-forward audit compares the production 75/25 Poisson-form blend, ML alone, and the 60/20/20 ML-assisted blend on identical ML-active fixtures using raw probabilities. Raw and calibrated Brier scores are reported separately."
        ),
    }

def run_profile_weighting_experiment(database_path, from_year=2020,
                                     minimum_history=5, max_matches=None):
    """Compare baseline and recency-weighted profiles on identical date-safe data.

    Both strategies run through the same walk-forward evaluator, calibrators,
    fixtures and scoring rules. A positive Brier/log-loss delta means the
    recency-weighted candidate is better because lower scores are preferred.
    """
    baseline = run_historical_backtest(
        database_path, from_year, minimum_history, max_matches,
        profile_strategy="baseline", form_draw_strategy="production",
    )
    candidate = run_historical_backtest(
        database_path, from_year, minimum_history, max_matches,
        profile_strategy="recency_weighted", form_draw_strategy="production",
    )

    def metric_delta(key):
        base_value = baseline.get(key)
        candidate_value = candidate.get(key)
        if base_value is None or candidate_value is None:
            return None
        return float(base_value) - float(candidate_value)

    baseline_n = int(baseline.get("evaluated_matches") or 0)
    candidate_n = int(candidate.get("evaluated_matches") or 0)
    same_coverage = baseline_n == candidate_n
    brier_gain = metric_delta("brier_score_1x2")
    log_loss_gain = metric_delta("log_loss_1x2")
    accuracy_gain = None
    if baseline.get("accuracy_1x2") is not None and candidate.get("accuracy_1x2") is not None:
        accuracy_gain = float(candidate["accuracy_1x2"]) - float(baseline["accuracy_1x2"])

    # Do not promote on accuracy alone. Require both proper scoring rules to
    # improve on identical evaluation coverage; this is an experiment gate,
    # not a claim of statistical significance.
    improves_both_scores = bool(
        same_coverage and brier_gain is not None and log_loss_gain is not None
        and brier_gain > 0 and log_loss_gain > 0
    )
    return {
        "experiment": "baseline_vs_recency_weighted_team_profiles",
        "from_year": int(from_year),
        "minimum_history": int(minimum_history),
        "same_evaluation_coverage": same_coverage,
        "baseline": {
            "evaluated_matches": baseline_n,
            "accuracy_1x2": baseline.get("accuracy_1x2"),
            "brier_score_1x2": baseline.get("brier_score_1x2"),
            "log_loss_1x2": baseline.get("log_loss_1x2"),
            "by_market": baseline.get("by_market", {}),
        },
        "recency_weighted": {
            "evaluated_matches": candidate_n,
            "accuracy_1x2": candidate.get("accuracy_1x2"),
            "brier_score_1x2": candidate.get("brier_score_1x2"),
            "log_loss_1x2": candidate.get("log_loss_1x2"),
            "by_market": candidate.get("by_market", {}),
        },
        "delta_candidate_minus_baseline": {
            "accuracy_1x2": accuracy_gain,
            "brier_improvement": brier_gain,
            "log_loss_improvement": log_loss_gain,
        },
        "recommendation": (
            "Candidate improves both Brier score and log loss on identical coverage; "
            "review competition and market breakdowns before promotion."
            if improves_both_scores else
            "Do not promote. The candidate has not demonstrated improvement on both "
            "Brier score and log loss with identical evaluation coverage."
        ),
        "promotion_gate_passed": improves_both_scores,
        "methodology": (
            "Two independent chronological walk-forward runs over the same local "
            "completed-match dataset. Same-day outcomes are withheld until every "
            "forecast for that date is generated. Each strategy calibrates only "
            "from its own prior out-of-sample predictions. Production predictions "
            "remain unchanged."
        ),
    }



def run_draw_probability_experiment(database_path, from_year=2020,
                                    minimum_history=5, max_matches=None):
    """Compare the fixed 25% form-draw prior with goal-model-anchored draws.

    This is an isolated formula-audit experiment. It keeps team profiles,
    fixture coverage, calibration, market scoring and leakage controls identical.
    """
    baseline = run_historical_backtest(
        database_path, from_year, minimum_history, max_matches,
        profile_strategy="baseline", form_draw_strategy="baseline",
    )
    candidate = run_historical_backtest(
        database_path, from_year, minimum_history, max_matches,
        profile_strategy="baseline", form_draw_strategy="goal_anchored",
    )

    baseline_n = int(baseline.get("evaluated_matches") or 0)
    candidate_n = int(candidate.get("evaluated_matches") or 0)
    same_coverage = baseline_n == candidate_n

    def gain(key):
        left, right = baseline.get(key), candidate.get(key)
        return float(left) - float(right) if left is not None and right is not None else None

    brier_gain = gain("brier_score_1x2")
    log_loss_gain = gain("log_loss_1x2")
    baseline_draw = baseline.get("draw_audit") or {}
    candidate_draw = candidate.get("draw_audit") or {}

    def draw_gain(key):
        left, right = baseline_draw.get(key), candidate_draw.get(key)
        return float(left) - float(right) if left is not None and right is not None else None

    draw_brier_gain = draw_gain("brier_score")
    draw_log_loss_gain = draw_gain("log_loss")
    raw_draw_brier_gain = draw_gain("raw_brier_score")
    raw_draw_log_loss_gain = draw_gain("raw_log_loss")
    accuracy_change = (
        float(candidate["accuracy_1x2"]) - float(baseline["accuracy_1x2"])
        if baseline.get("accuracy_1x2") is not None and candidate.get("accuracy_1x2") is not None
        else None
    )
    # A draw-formula candidate must improve both the full 1X2 forecast and
    # the draw event itself. Overall scores alone can hide worse draw forecasts.
    passed = bool(
        same_coverage
        and brier_gain is not None and log_loss_gain is not None
        and draw_brier_gain is not None and draw_log_loss_gain is not None
        and raw_draw_brier_gain is not None and raw_draw_log_loss_gain is not None
        and brier_gain > 0 and log_loss_gain > 0
        and draw_brier_gain > 0 and draw_log_loss_gain > 0
        and raw_draw_brier_gain > 0 and raw_draw_log_loss_gain > 0
    )
    return {
        "experiment": "fixed_draw_prior_vs_goal_anchored_draw",
        "from_year": int(from_year),
        "minimum_history": int(minimum_history),
        "same_evaluation_coverage": same_coverage,
        "baseline": {
            "evaluated_matches": baseline_n,
            "accuracy_1x2": baseline.get("accuracy_1x2"),
            "brier_score_1x2": baseline.get("brier_score_1x2"),
            "log_loss_1x2": baseline.get("log_loss_1x2"),
            "by_market": baseline.get("by_market", {}),
            "draw_audit": baseline.get("draw_audit", {}),
            "calibration_by_market": baseline.get("calibration_by_market", {}),
            "by_competition_season": baseline.get("by_competition_season", []),
        },
        "goal_anchored": {
            "evaluated_matches": candidate_n,
            "accuracy_1x2": candidate.get("accuracy_1x2"),
            "brier_score_1x2": candidate.get("brier_score_1x2"),
            "log_loss_1x2": candidate.get("log_loss_1x2"),
            "by_market": candidate.get("by_market", {}),
            "draw_audit": candidate.get("draw_audit", {}),
            "calibration_by_market": candidate.get("calibration_by_market", {}),
            "by_competition_season": candidate.get("by_competition_season", []),
        },
        "delta_candidate_minus_baseline": {
            "accuracy_1x2": accuracy_change,
            "brier_improvement": brier_gain,
            "log_loss_improvement": log_loss_gain,
            "draw_brier_improvement": draw_brier_gain,
            "draw_log_loss_improvement": draw_log_loss_gain,
            "raw_draw_brier_improvement": raw_draw_brier_gain,
            "raw_draw_log_loss_improvement": raw_draw_log_loss_gain,
        },
        "promotion_gate_passed": passed,
        "recommendation": (
            "Candidate improves overall 1X2 plus calibrated and raw draw Brier score and log loss "
            "on identical coverage; review threshold, calibration and competition diagnostics before promotion."
            if passed else
            "Do not promote. The candidate must improve overall 1X2 and both calibrated and raw "
            "draw-specific Brier score and log loss on identical evaluation coverage."
        ),
        "methodology": (
            "The only changed variable is the draw probability used by the recent-form "
            "component: fixed 25% baseline versus the independent-Poisson goal model's "
            "draw probability. Team profiles, home advantage, ensemble weights, fixture "
            "selection, date-safe calibration and scoring remain identical. Promotion requires "
            "improvement in both calibrated and raw draw Brier/log loss as well as overall 1X2 "
            "Brier/log loss. Threshold sweeps are diagnostic only and do not tune or alter the "
            "production decision rule. Production predictions remain unchanged."
        ),
    }
