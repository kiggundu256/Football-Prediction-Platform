import unittest
from historical_backtest import _build_backtest_profile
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
    def test_unknown_strategy_rejected(self):
        with self.assertRaises(ValueError): predict_ensemble(self.home,self.away,form_draw_strategy="unknown")
    def test_recency_profile_strategy(self):
        history=[{"scored":0,"conceded":2},{"scored":4,"conceded":0}]
        baseline=_build_backtest_profile(history,"baseline")
        weighted=_build_backtest_profile(history,"recency_weighted")
        self.assertEqual(baseline["scored_avg"],2.0)
        self.assertGreater(weighted["scored_avg"],baseline["scored_avg"])

if __name__ == "__main__": unittest.main()
