"""Leakage-safe Elo ratings isolated by stable competition identity."""
from math import sqrt


def _competition_key(competition):
    if isinstance(competition, (tuple, list)):
        return tuple(str(part or "").strip().casefold() for part in competition)
    return str(competition or "Unknown").strip().casefold()


class EloRatingSystem:
    """Sequential Elo ratings; callers update only after a match date is forecast."""

    def __init__(self, initial_rating=1500.0, home_advantage=65.0, k_factor=24.0):
        self.initial_rating = float(initial_rating)
        self.home_advantage = float(home_advantage)
        self.k_factor = float(k_factor)
        self._ratings = {}

    @staticmethod
    def _key(competition, team):
        return (_competition_key(competition), str(team or "").strip().casefold())

    def rating(self, competition, team):
        return self._ratings.get(self._key(competition, team), self.initial_rating)

    def expected_home_score(self, competition, home_team, away_team):
        difference = (self.rating(competition, home_team)
                      + self.home_advantage
                      - self.rating(competition, away_team))
        return 1.0 / (1.0 + 10.0 ** (-difference / 400.0))

    def update(self, competition, home_team, away_team, home_goals, away_goals):
        """Apply one completed result. Goal margin scales K conservatively."""
        home_key = self._key(competition, home_team)
        away_key = self._key(competition, away_team)
        home_rating = self._ratings.get(home_key, self.initial_rating)
        away_rating = self._ratings.get(away_key, self.initial_rating)
        expected = 1.0 / (1.0 + 10.0 ** (-(home_rating + self.home_advantage - away_rating) / 400.0))
        actual = 1.0 if home_goals > away_goals else (0.5 if home_goals == away_goals else 0.0)
        margin = abs(int(home_goals) - int(away_goals))
        margin_multiplier = 1.0 if margin <= 1 else min(1.5, 1.0 + 0.15 * (margin - 1))
        change = self.k_factor * margin_multiplier * (actual - expected)
        self._ratings[home_key] = home_rating + change
        self._ratings[away_key] = away_rating - change
        return self._ratings[home_key], self._ratings[away_key]

    def snapshot(self):
        return dict(self._ratings)


_PREMATCH_ELO_CACHE = {}


def build_pre_match_elo_ratings(database_path, before_date, competition,
                                home_team, away_team, initial_rating=1500.0,
                                country=None, league_id=None):
    """Rebuild Elo strictly before kickoff, isolated by league ID/country/name."""
    import os
    import sqlite3

    if not before_date or len(str(before_date)) < 10:
        return {"home": float(initial_rating), "away": float(initial_rating), "matches_used": 0}

    competition_identity = (
        str(country or "").strip().casefold(),
        str(league_id or "").strip(),
        str(competition or "Unknown").strip().casefold(),
    )
    try:
        db_stamp = (os.path.getmtime(str(database_path)), os.path.getsize(str(database_path)))
    except OSError:
        db_stamp = (None, None)
    cache_key = (str(database_path), db_stamp, str(before_date)[:10],
                 competition_identity, float(initial_rating))
    cached = _PREMATCH_ELO_CACHE.get(cache_key)
    if cached is None:
        system = EloRatingSystem(initial_rating=initial_rating)
        db = sqlite3.connect(str(database_path))
        try:
            if league_id is not None:
                rows = db.execute("""
                    SELECT home_team, away_team, home_goals, away_goals
                    FROM historical_matches
                    WHERE match_date < ? AND league_id = ?
                      AND lower(trim(COALESCE(country,''))) = lower(trim(?))
                      AND status IN ('FT','AET','PEN')
                      AND home_goals IS NOT NULL AND away_goals IS NOT NULL
                      AND trim(COALESCE(home_team,'')) <> ''
                      AND trim(COALESCE(away_team,'')) <> ''
                    ORDER BY match_date ASC, fixture_id ASC
                """, (cache_key[2], int(league_id), str(country or ""))).fetchall()
            elif country:
                rows = db.execute("""
                    SELECT home_team, away_team, home_goals, away_goals
                    FROM historical_matches
                    WHERE match_date < ?
                      AND lower(trim(COALESCE(country,''))) = lower(trim(?))
                      AND lower(trim(COALESCE(competition,''))) = lower(trim(?))
                      AND status IN ('FT','AET','PEN')
                      AND home_goals IS NOT NULL AND away_goals IS NOT NULL
                      AND trim(COALESCE(home_team,'')) <> ''
                      AND trim(COALESCE(away_team,'')) <> ''
                    ORDER BY match_date ASC, fixture_id ASC
                """, (cache_key[2], str(country), str(competition or "Unknown"))).fetchall()
            else:
                # Backward-compatible fallback for older callers without league metadata.
                rows = db.execute("""
                    SELECT home_team, away_team, home_goals, away_goals
                    FROM historical_matches
                    WHERE match_date < ?
                      AND lower(trim(COALESCE(competition,''))) = lower(trim(?))
                      AND status IN ('FT','AET','PEN')
                      AND home_goals IS NOT NULL AND away_goals IS NOT NULL
                      AND trim(COALESCE(home_team,'')) <> ''
                      AND trim(COALESCE(away_team,'')) <> ''
                    ORDER BY match_date ASC, fixture_id ASC
                """, (cache_key[2], str(competition or "Unknown"))).fetchall()
        finally:
            db.close()
        for home, away, hg, ag in rows:
            system.update(competition_identity, home, away, int(hg), int(ag))
        cached = (system.snapshot(), len(rows))
        if len(_PREMATCH_ELO_CACHE) >= 128:
            _PREMATCH_ELO_CACHE.clear()
        _PREMATCH_ELO_CACHE[cache_key] = cached

    snapshot, matches_used = cached
    home_key = EloRatingSystem._key(competition_identity, home_team)
    away_key = EloRatingSystem._key(competition_identity, away_team)
    return {
        "home": snapshot.get(home_key, float(initial_rating)),
        "away": snapshot.get(away_key, float(initial_rating)),
        "matches_used": matches_used,
    }
