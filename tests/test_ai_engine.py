import json
import unittest

from ai_engine import train_ai_engine, predict_ai_engine


class FrameworkAIEngineTests(unittest.TestCase):
    def make_rows(self, count= 90):
        rows = []
        for index in range(count):
            outcome = index % 3
            features = {
                "home_xg": 0.7 + (1.0 if outcome == 0 else 0.2),
                "away_xg": 0.7 + (1.0 if outcome == 2 else 0.2),
                "home_points_per_game": 2.1 if outcome == 0 else 1.0,
                "away_points_per_game": 2.0 if outcome == 2 else 1.1,
                "home_goal_difference": 0.8 if outcome == 0 else -0.2,
                "away_goal_difference": 0.8 if outcome == 2 else -0.2,
            }
            home_goals, away_goals = ((2, 0) if outcome == 0 else ((1, 1) if outcome == 1 else (0, 2)))
            rows.append((json.dumps(features), home_goals, away_goals))
        return rows

    def test_framework_engine_trains_and_returns_normalized_probabilities(self):
        model = train_ai_engine(self.make_rows( 60 ), minimum_samples=30, max_estimators=10, include_torch=False)
        self.assertIsNotNone(model)
        probabilities = predict_ai_engine(model, {
            "home_xg": 1.8, "away_xg": 0.9,
            "home_points_per_game": 2.2, "away_points_per_game": 1.0,
            "home_goal_difference": 0.9, "away_goal_difference": -0.2,
        })
        self.assertIsNotNone(probabilities)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities.values()))
        self.assertIn("scikit_learn", model["backend_status"]["active_backends"])

    def test_engine_reports_its_available_frameworks(self):
        model = train_ai_engine(self.make_rows(60), minimum_samples=30, max_estimators=10, include_torch=False)
        self.assertEqual(model["backend_status"]["backends"]["xgboost"]["status"], "active")
        self.assertEqual(model["backend_status"]["backends"]["lightgbm"]["status"], "active")
        self.assertIn("xgboost", model["backend_status"]["active_backends"])
        self.assertIn("lightgbm", model["backend_status"]["active_backends"])


if __name__ == "__main__":
    unittest.main()
