import unittest
from unittest.mock import patch
from historical_backtest import _build_backtest_profile, _binary_threshold_sweep, run_draw_probability_experiment
from model_ensemble import predict_ensemble

class ModelExperimentStrategyTests(unittest.TestCase):
    def setUp(self):
        self.home={"played":8,"scored_avg":1.8,"conceded_avg":0.8,"wins":5,"draws":2,"losses":1}
        self.away={"played":8,"scored_avg":1.1,"conceded_avg":1.2,"wins":3,"draws":2,"losses":3}
    def test_production_draw_strategy_preserves_current_goal_anchored_default(self):
        result=predict_ensemble(self.home,self.away)
        self.assertAlmostEqual(result["form_model"]["draw"],result["goal_model"]["draw"])
    def test_fixed_prior_is_explicit_experiment_only(self):
        result=predict_ensemble(self.home,self.away,form_draw_strategy="baseline")
        self.assertAlmostEqual(result["form_model"]["draw"],0.25)
    def test_goal_anchored_strategy(self):
        result=predict_ensemble(self.home,self.away,form_draw_strategy="goal_anchored")
        self.assertAlmostEqual(result["form_model"]["draw"],result["goal_model"]["draw"])

    def test_draw_threshold_sweep_reports_precision_recall_and_f1(self):
        rows = _binary_threshold_sweep(
            [(0.40, True), (0.35, True), (0.30, False), (0.10, False)],
            thresholds=(0.30, 0.40),
        )
        self.assertEqual(rows[0]["true_positives"], 2)
        self.assertEqual(rows[0]["false_positives"], 1)
        self.assertAlmostEqual(rows[0]["precision"], 2 / 3)
        self.assertEqual(rows[0]["recall"], 1.0)
        self.assertAlmostEqual(rows[0]["f1"], 0.8)

    @patch("historical_backtest.run_historical_backtest")
    def test_draw_experiment_keeps_production_baseline_unpromoted_when_scores_worsen(self, mocked_run):
        baseline = {
            "evaluated_matches": 50, "accuracy_1x2": 0.48,
            "brier_score_1x2": 0.21, "log_loss_1x2": 1.00,
            "draw_audit": {"brier_score": 0.18, "log_loss": 0.55,
                           "raw_brier_score": 0.18, "raw_log_loss": 0.55},
        }
        candidate = {
            "evaluated_matches": 50, "accuracy_1x2": 0.49,
            "brier_score_1x2": 0.20, "log_loss_1x2": 0.99,
            "draw_audit": {"brier_score": 0.19, "log_loss": 0.54,
                           "raw_brier_score": 0.19, "raw_log_loss": 0.56},
        }
        mocked_run.side_effect = [baseline, candidate]
        result = run_draw_probability_experiment("unused.db")
        self.assertFalse(result["promotion_gate_passed"])
        self.assertIn("draw-specific", result["recommendation"])

    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError): predict_ensemble(self.home,self.away,form_draw_strategy="unknown")
    def test_recency_profile_strategy(self):
        history=[{"scored":0,"conceded":2},{"scored":4,"conceded":0}]
        baseline=_build_backtest_profile(history,"baseline")
        weighted=_build_backtest_profile(history,"recency_weighted")
        self.assertEqual(baseline["scored_avg"],2.0)
        self.assertGreater(weighted["scored_avg"],baseline["scored_avg"])

if __name__ == "__main__": unittest.main()
