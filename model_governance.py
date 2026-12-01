"""Out-of-sample model governance for framework candidate promotion.

All comparisons require paired fixture IDs so a candidate cannot win by scoring
an easier or smaller subset. This module never trains models or changes production
weights; it turns a completed chronological audit into a promotion decision.
"""
from math import log, sqrt


def _clamp(value):
    return max(1e-12, min(1.0 - 1e-12, float(value)))


def _multiclass_metrics(records):
    if not records:
        return None
    brier, loss, correct = 0.0, 0.0, 0
    for item in records:
        probs = item["probabilities"]
        actual = int(item["actual"])
        if len(probs) != 3 or actual not in (0, 1, 2):
            continue
        values = [max(0.0, float(value)) for value in probs]
        total = sum(values)
        if total <= 0:
            continue
        values = [value / total for value in values]
        brier += sum((values[index] - int(index == actual)) ** 2 for index in range(3)) / 3.0
        loss -= log(_clamp(values[actual]))
        correct += int(max(range(3), key=lambda index: values[index]) == actual)
    count = len(records)
    return {
        "matches": count,
        "brier_score": brier / count,
        "log_loss": loss / count,
        "accuracy": correct / count,
    }


def _binary_metrics(records):
    if not records:
        return None
    brier, loss, correct = 0.0, 0.0, 0
    for item in records:
        probability = max(0.0, min(1.0, float(item["probability"])))
        actual = int(bool(item["actual"]))
        p = _clamp(probability)
        brier += (probability - actual) ** 2
        loss -= actual * log(p) + (1 - actual) * log(1 - p)
        correct += int((probability >= 0.5) == bool(actual))
    count = len(records)
    return {
        "matches": count,
        "brier_score": brier / count,
        "log_loss": loss / count,
        "accuracy": correct / count,
    }


def compare_paired_candidates(baseline_records, candidate_records, market="1x2",
                              minimum_matches=500, minimum_coverage=0.95,
                              required_relative_improvement=0.005,
                              allow_accuracy_regression=0.01):
    """Compare on identical fixture IDs and issue a conservative promotion decision.

    Record formats:
      1X2: {fixture_id, actual: 0|1|2, probabilities: [home, draw, away]}
      binary: {fixture_id, actual: bool, probability: float}
    """
    baseline = {str(item["fixture_id"]): item for item in baseline_records}
    candidate = {str(item["fixture_id"]): item for item in candidate_records}
    if not baseline:
        return {"eligible": False, "promote": False, "reason": "No baseline records."}
    paired_ids = sorted(set(baseline) & set(candidate))
    coverage = len(paired_ids) / len(baseline)
    if len(paired_ids) < int(minimum_matches):
        return {"eligible": False, "promote": False, "paired_matches": len(paired_ids),
                "coverage": coverage, "reason": "Insufficient paired out-of-sample fixtures."}
    if coverage < float(minimum_coverage):
        return {"eligible": False, "promote": False, "paired_matches": len(paired_ids),
                "coverage": coverage, "reason": "Candidate coverage is below the required threshold."}
    paired_baseline = [baseline[key] for key in paired_ids]
    paired_candidate = [candidate[key] for key in paired_ids]
    scorer = _multiclass_metrics if market == "1x2" else _binary_metrics
    base_metrics = scorer(paired_baseline)
    candidate_metrics = scorer(paired_candidate)
    brier_gain = (base_metrics["brier_score"] - candidate_metrics["brier_score"]) / max(base_metrics["brier_score"], 1e-12)
    loss_gain = (base_metrics["log_loss"] - candidate_metrics["log_loss"]) / max(base_metrics["log_loss"], 1e-12)
    accuracy_delta = candidate_metrics["accuracy"] - base_metrics["accuracy"]
    paired_brier_deltas, paired_loss_deltas = [], []
    for base_item, candidate_item in zip(paired_baseline, paired_candidate):
        if market == "1x2":
            base_values = [max(0.0, float(value)) for value in base_item["probabilities"]]
            candidate_values = [max(0.0, float(value)) for value in candidate_item["probabilities"]]
            base_total, candidate_total = sum(base_values), sum(candidate_values)
            base_values = [value / max(base_total, 1e-12) for value in base_values]
            candidate_values = [value / max(candidate_total, 1e-12) for value in candidate_values]
            actual = int(base_item["actual"])
            base_brier = sum((base_values[i] - int(i == actual)) ** 2 for i in range(3)) / 3.0
            candidate_brier = sum((candidate_values[i] - int(i == actual)) ** 2 for i in range(3)) / 3.0
            base_loss = -log(_clamp(base_values[actual]))
            candidate_loss = -log(_clamp(candidate_values[actual]))
        else:
            actual = int(bool(base_item["actual"]))
            base_probability = max(0.0, min(1.0, float(base_item["probability"])))
            candidate_probability = max(0.0, min(1.0, float(candidate_item["probability"])))
            base_brier = (base_probability - actual) ** 2
            candidate_brier = (candidate_probability - actual) ** 2
            base_p, candidate_p = _clamp(base_probability), _clamp(candidate_probability)
            base_loss = -(actual * log(base_p) + (1 - actual) * log(1 - base_p))
            candidate_loss = -(actual * log(candidate_p) + (1 - actual) * log(1 - candidate_p))
        paired_brier_deltas.append(candidate_brier - base_brier)
        paired_loss_deltas.append(candidate_loss - base_loss)

    def confidence_interval(values):
        count = len(values)
        if count < 2:
            return None
        mean = sum(values) / count
        variance = sum((value - mean) ** 2 for value in values) / (count - 1)
        margin = 1.96 * sqrt(variance / count)
        return [mean - margin, mean + margin]

    brier_delta_ci = confidence_interval(paired_brier_deltas)
    loss_delta_ci = confidence_interval(paired_loss_deltas)
    promote = (
        brier_gain >= float(required_relative_improvement)
        and loss_gain >= float(required_relative_improvement)
        and brier_delta_ci is not None and brier_delta_ci[1] < 0
        and loss_delta_ci is not None and loss_delta_ci[1] < 0
        and accuracy_delta >= -float(allow_accuracy_regression)
    )
    return {
        "eligible": True, "promote": promote, "market": market,
        "paired_matches": len(paired_ids), "coverage": coverage,
        "baseline": base_metrics, "candidate": candidate_metrics,
        "relative_brier_improvement": brier_gain,
        "relative_log_loss_improvement": loss_gain,
        "accuracy_delta": accuracy_delta,
        "paired_brier_delta_95_ci": brier_delta_ci,
        "paired_log_loss_delta_95_ci": loss_delta_ci,
        "reason": (
            "Candidate meets paired out-of-sample promotion criteria."
            if promote else
            "Keep the current champion: candidate did not improve both Brier score and log loss sufficiently."
        ),
    }


def select_framework_champion(candidate_audits, minimum_matches=500):
    """Select the best eligible candidate; otherwise retain the existing champion."""
    eligible = []
    rejected = {}
    for name, audit in (candidate_audits or {}).items():
        if not audit or not audit.get("eligible") or not audit.get("promote"):
            rejected[name] = (audit or {}).get("reason", "No qualifying audit.")
            continue
        if int(audit.get("paired_matches", 0)) < int(minimum_matches):
            rejected[name] = "Insufficient paired audit sample."
            continue
        eligible.append((name, audit))
    if not eligible:
        return {"champion": "existing_production_model", "promoted": False,
                "rejected": rejected, "reason": "No framework candidate met promotion criteria."}
    eligible.sort(key=lambda pair: (
        pair[1]["candidate"]["brier_score"],
        pair[1]["candidate"]["log_loss"],
        -pair[1]["candidate"]["accuracy"],
    ))
    winner, audit = eligible[0]
    return {"champion": winner, "promoted": True,
            "audit": audit, "rejected": rejected,
            "reason": "Selected by paired out-of-sample Brier score, log loss and accuracy."}
