import os
import sqlite3
import tempfile
import unittest

from elo_rating import EloRatingSystem, build_pre_match_elo_ratings


class EloRatingTests(unittest.TestCase):
    def test_favourite_has_higher_expected_home_score(self):
        elo = EloRatingSystem()
        elo.update("League", "Strong", "Weak", 3, 0)
        self.assertGreater(
            elo.expected_home_score("League", "Strong", "Weak"),
            0.5,
        )

    def test_draw_moves_ratings_toward_equal_expectation(self):
        elo = EloRatingSystem()
        before = elo.expected_home_score("League", "A", "B")
        elo.update("League", "A", "B", 0, 0)
        after = elo.expected_home_score("League", "A", "B")
        self.assertLess(after, before)

    def test_competitions_are_isolated(self):
        elo = EloRatingSystem()
        elo.update("League A", "Club", "Rival", 4, 0)
        self.assertEqual(elo.rating("League B", "Club"), 1500.0)

    def test_same_competition_name_is_isolated_by_country_and_league_id(self):
        elo = EloRatingSystem()
        portugal = ("Portugal", 94, "Primeira Liga")
        greece = ("Greece", 94, "Primeira Liga")
        elo.update(portugal, "Club", "Rival", 4, 0)
        self.assertNotEqual(elo.rating(portugal, "Club"), 1500.0)
        self.assertEqual(elo.rating(greece, "Club"), 1500.0)


    def test_live_elo_history_filters_country_even_when_league_id_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            database = os.path.join(folder, "history.sqlite")
            db = sqlite3.connect(database)
            db.execute("""
                CREATE TABLE historical_matches (
                    fixture_id INTEGER PRIMARY KEY, league_id INTEGER, country TEXT,
                    competition TEXT, match_date TEXT, status TEXT,
                    home_team TEXT, away_team TEXT, home_goals INTEGER, away_goals INTEGER
                )
            """)
            db.executemany("""
                INSERT INTO historical_matches
                (fixture_id, league_id, country, competition, match_date, status,
                 home_team, away_team, home_goals, away_goals)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                (1, 94, "Portugal", "Primeira Liga", "2025-01-01", "FT", "Club", "Rival", 4, 0),
                (2, 94, "Greece", "Primeira Liga", "2025-01-02", "FT", "Club", "Rival", 0, 4),
            ])
            db.commit()
            db.close()

            ratings = build_pre_match_elo_ratings(
                database, "2025-02-01", ("Portugal", 94, "Primeira Liga"),
                "Club", "Rival", country="Portugal", league_id=94,
            )
            self.assertEqual(ratings["matches_used"], 1)
            self.assertGreater(ratings["home"], 1500.0)

    def test_ratings_are_zero_sum(self):
        elo = EloRatingSystem()
        home, away = elo.update("League", "A", "B", 2, 0)
        self.assertAlmostEqual(home + away, 3000.0)


if __name__ == "__main__":
    unittest.main()
