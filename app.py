"""Football Prediction Platform desktop app."""
import csv
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import keyring
from api_usage import api_requests_today
from PySide6.QtCore import Qt, QDate, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDateEdit, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox, QSplitter, QTabWidget, QLayout,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget
)
from api_football import (
    ApiFootballError, fetch_fixtures, fetch_recent_team_fixtures,
    fetch_head_to_head_fixtures, fetch_fixture_by_id,
    fetch_fixture_corner_statistics, fetch_fixture_injuries,
    fetch_fixture_lineups, fetch_fixture_player_statistics, fetch_venue_details,
)
from corners_engine import predict_corner_markets
from model_ensemble import predict_ensemble
from elo_rating import build_pre_match_elo_ratings
from machine_learning import build_model_features, build_historical_training_rows
from ai_engine import train_ai_engine, predict_ai_engine
from advanced_metrics import build_pre_match_advanced_features
from fixture_intelligence import summarize_injuries, summarize_lineups
from weather_client import fetch_match_weather
from analysis_explainer import team_profile, build_analysis_explanation
from head_to_head import summarize_head_to_head
from ui_theme import APP_STYLESHEET
from settlement import settle_markets
from performance_metrics import summarize_performance
from historical_backtest import (
    run_historical_backtest, run_profile_weighting_experiment,
    run_draw_probability_experiment,
)
from probability_calibration import apply_live_calibration
from fixture_view import filter_fixtures, competition_options, fixture_status_group
from historical_database import HistoricalDatabase, MAJOR_COMPETITIONS
from csv_historical_importer import (HistoricalCsvImporter, scan_csv_folder, inspect_csv_file, _stable_id, _season_start)
from historical_reconciliation import HistoricalReconciliation
from data_quality import inspect_data_quality
from player_intelligence import PlayerIntelligenceDatabase
from automatic_market_scanner import build_market_candidates, rank_market_categories
from intelligent_scanner import IntelligentScannerWorker
from prediction_tracker import PredictionTracker

APP_NAME = ""
KEYRING_SERVICE = "FootballPredictionPlatform"
FIXTURES = [
    ("Uganda Premier League", "Vipers SC", "KCCA FC", 1.55, 0.95),
    ("Premier League", "Arsenal", "Chelsea", 1.70, 1.15),
    ("CAF Champions League", "Al Ahly", "Mamelodi Sundowns", 1.35, 0.90),
    ("Premier League", "Liverpool", "Manchester City", 1.60, 1.50),
]


def db_path():
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FootballPredictionPlatform"
    base.mkdir(parents=True, exist_ok=True)
    return base / "football_predictions.db"


class Store:
    def __init__(self):
        self.path = str(db_path())
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS prediction_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at_utc TEXT NOT NULL,
                competition TEXT NOT NULL, home_team TEXT NOT NULL, away_team TEXT NOT NULL,
                home_xg REAL NOT NULL, away_xg REAL NOT NULL, markets_json TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 1)""")
            db.execute("""CREATE TABLE IF NOT EXISTS prediction_source_matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_run_id INTEGER NOT NULL,
                team_side TEXT NOT NULL,
                fixture_id INTEGER,
                match_date TEXT NOT NULL,
                competition TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_goals INTEGER,
                away_goals INTEGER,
                team_venue TEXT NOT NULL,
                opponent TEXT NOT NULL,
                team_result TEXT NOT NULL,
                match_json TEXT NOT NULL,
                FOREIGN KEY(prediction_run_id) REFERENCES prediction_runs(id))""")
            db.execute("""CREATE INDEX IF NOT EXISTS idx_source_matches_prediction
                ON prediction_source_matches(prediction_run_id, team_side, match_date)""")
            db.execute("""CREATE TABLE IF NOT EXISTS prediction_head_to_head (
                id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_run_id INTEGER NOT NULL,
                fixture_id INTEGER, match_date TEXT NOT NULL, competition TEXT NOT NULL,
                home_team TEXT NOT NULL, away_team TEXT NOT NULL, home_goals INTEGER,
                away_goals INTEGER, match_json TEXT NOT NULL,
                FOREIGN KEY(prediction_run_id) REFERENCES prediction_runs(id))""")
            db.execute("""CREATE INDEX IF NOT EXISTS idx_h2h_prediction
                ON prediction_head_to_head(prediction_run_id, match_date)""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(prediction_runs)").fetchall()}
            migrations = {
                "fixture_id": "INTEGER",
                "match_date": "TEXT",
                "result_status": "TEXT NOT NULL DEFAULT 'unlinked'",
                "actual_home_goals": "INTEGER",
                "actual_away_goals": "INTEGER",
                "settled_at_utc": "TEXT",
                "outcomes_json": "TEXT",
                "features_json": "TEXT",
            }
            for column, definition in migrations.items():
                if column not in columns:
                    db.execute(f"ALTER TABLE prediction_runs ADD COLUMN {column} {definition}")
            db.execute("""UPDATE prediction_runs SET result_status =
                CASE WHEN is_demo = 1 THEN 'demo' ELSE 'unlinked' END
                WHERE result_status = 'unlinked'""")
            db.execute("""CREATE TABLE IF NOT EXISTS fixture_cache (
                fixture_date TEXT PRIMARY KEY,
                fixtures_json TEXT NOT NULL,
                cached_at_utc TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS provider_data_cache (
                cache_key TEXT PRIMARY KEY,
                data_json TEXT NOT NULL,
                cached_at_utc TEXT NOT NULL
            )""")


    def connect(self):
        return sqlite3.connect(self.path)

    def save(self, fixture, hxg, axg, markets):
        with self.connect() as db:
            db.execute("""INSERT INTO prediction_runs
                (created_at_utc, competition, home_team, away_team, home_xg, away_xg,
                 markets_json, is_demo, result_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'demo')""",
                (datetime.now(timezone.utc).isoformat(), fixture[0], fixture[1], fixture[2],
                 hxg, axg, json.dumps(markets)))

    def save_analysis(self, fixture, home_xg, away_xg, markets, source_matches, h2h_matches=None, features=None):
        """Persist a real fixture analysis and the exact historical matches behind it."""
        with self.connect() as db:
            cursor = db.execute("""INSERT INTO prediction_runs
                (created_at_utc, competition, home_team, away_team, home_xg, away_xg,
                 markets_json, is_demo, fixture_id, match_date, result_status, features_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, 'pending', ?)""",
                (datetime.now(timezone.utc).isoformat(), fixture["competition"],
                 fixture["home_team"], fixture["away_team"], home_xg, away_xg,
                 json.dumps(markets), fixture.get("fixture_id"), fixture.get("match_date"),
                 json.dumps(features or {})))
            prediction_id = cursor.lastrowid
            for entry in source_matches:
                match = entry["match"]
                fixture_data = match.get("fixture") or {}
                league = match.get("league") or {}
                teams = match.get("teams") or {}
                goals = match.get("goals") or {}
                home = teams.get("home") or {}
                away = teams.get("away") or {}
                team_id = entry["team_id"]
                is_home = home.get("id") == team_id
                opponent = (away if is_home else home).get("name", "Unknown")
                hg, ag = goals.get("home"), goals.get("away")
                if hg is None or ag is None:
                    result = "Unknown"
                elif hg == ag:
                    result = "D"
                elif (hg > ag) == is_home:
                    result = "W"
                else:
                    result = "L"
                db.execute("""INSERT INTO prediction_source_matches
                    (prediction_run_id, team_side, fixture_id, match_date, competition,
                     home_team, away_team, home_goals, away_goals, team_venue,
                     opponent, team_result, match_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (prediction_id, entry["team_side"], fixture_data.get("id"),
                     (fixture_data.get("date") or "")[:10],
                     league.get("name", "Unknown"), home.get("name", "Unknown"),
                     away.get("name", "Unknown"), hg, ag,
                     "Home" if is_home else "Away", opponent, result,
                     json.dumps(match)))
            for match in (h2h_matches or []):
                fixture_data = match.get("fixture") or {}
                league = match.get("league") or {}
                teams = match.get("teams") or {}
                goals = match.get("goals") or {}
                home = teams.get("home") or {}
                away = teams.get("away") or {}
                db.execute("""INSERT INTO prediction_head_to_head
                    (prediction_run_id, fixture_id, match_date, competition, home_team,
                     away_team, home_goals, away_goals, match_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (prediction_id, fixture_data.get("id"),
                     (fixture_data.get("date") or "")[:10], league.get("name", "Unknown"),
                     home.get("name", "Unknown"), away.get("name", "Unknown"),
                     goals.get("home"), goals.get("away"), json.dumps(match)))
        return prediction_id

    def h2h_matches(self, prediction_id):
        with self.connect() as db:
            return db.execute("""SELECT fixture_id, match_date, competition, home_team,
                away_team, home_goals, away_goals FROM prediction_head_to_head
                WHERE prediction_run_id = ? ORDER BY match_date DESC, id DESC""",
                (prediction_id,)).fetchall()

    def source_matches(self, prediction_id, team_side=None):
        query = """SELECT team_side, fixture_id, match_date, competition, home_team,
                   away_team, home_goals, away_goals, team_venue, opponent, team_result
                   FROM prediction_source_matches WHERE prediction_run_id = ?"""
        params = [prediction_id]
        if team_side:
            query += " AND team_side = ?"
            params.append(team_side)
        query += " ORDER BY match_date DESC, id DESC"
        with self.connect() as db:
            return db.execute(query, params).fetchall()

    def history(self):
        with self.connect() as db:
            return db.execute("""SELECT created_at_utc, competition, home_team, away_team,
                home_xg, away_xg, result_status, actual_home_goals, actual_away_goals,
                outcomes_json FROM prediction_runs ORDER BY id DESC LIMIT 200""").fetchall()

    def save_fixture_cache(self, fixture_date, fixtures):
        """Save provider fixtures locally, keyed by the requested date."""
        with self.connect() as db:
            db.execute("""INSERT INTO fixture_cache (fixture_date, fixtures_json, cached_at_utc)
                VALUES (?, ?, ?) ON CONFLICT(fixture_date) DO UPDATE SET
                fixtures_json = excluded.fixtures_json, cached_at_utc = excluded.cached_at_utc""",
                (fixture_date, json.dumps(fixtures), datetime.now(timezone.utc).isoformat()))

    def get_fixture_cache(self, fixture_date):
        """Return (fixtures, cached_at_utc), or None when this date is not cached."""
        with self.connect() as db:
            row = db.execute("""SELECT fixtures_json, cached_at_utc FROM fixture_cache
                WHERE fixture_date = ?""", (fixture_date,)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def get_provider_cache(self, cache_key, max_age_seconds=None):
        """Return cached JSON data when it is within the requested freshness window."""
        with self.connect() as db:
            row = db.execute(
                "SELECT data_json, cached_at_utc FROM provider_data_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        if max_age_seconds is not None:
            cached_at = datetime.fromisoformat(row[1])
            age = (datetime.now(timezone.utc) - cached_at).total_seconds()
            if age > max_age_seconds:
                return None
        return json.loads(row[0])

    def save_provider_cache(self, cache_key, data):
        """Persist optional provider/weather payloads without altering prediction history."""
        with self.connect() as db:
            db.execute("""INSERT INTO provider_data_cache (cache_key, data_json, cached_at_utc)
                VALUES (?, ?, ?) ON CONFLICT(cache_key) DO UPDATE SET
                data_json = excluded.data_json, cached_at_utc = excluded.cached_at_utc""",
                (cache_key, json.dumps(data), datetime.now(timezone.utc).isoformat()))

    def training_records(self):
        """Build historical ML examples and retain an honest readiness diagnostic."""
        from collections import Counter
        historical_rows = build_historical_training_rows(
            self.path, from_year=2020, minimum_history=5, max_samples=4000
        )
        counts = Counter(
            "Home" if row[1] > row[2] else ("Away" if row[1] < row[2] else "Draw")
            for row in historical_rows
        )
        self.training_data_report = {
            "source": "Imported historical matches (2020+)",
            "examples": len(historical_rows),
            "home": counts["Home"],
            "draw": counts["Draw"],
            "away": counts["Away"],
            "minimum_examples": 200,
            "minimum_per_class": 10,
            "ready": len(historical_rows) >= 200 and all(counts[name] >= 10 for name in ("Home", "Draw", "Away")),
        }
        if historical_rows:
            return historical_rows
        with self.connect() as db:
            fallback = db.execute("""SELECT features_json, actual_home_goals, actual_away_goals
                FROM prediction_runs WHERE is_demo = 0 AND result_status = 'settled'
                AND features_json IS NOT NULL AND features_json != '{}'""").fetchall()
        fallback_counts = Counter(
            "Home" if row[1] > row[2] else ("Away" if row[1] < row[2] else "Draw")
            for row in fallback if row[1] is not None and row[2] is not None
        )
        self.training_data_report.update({
            "source": "Settled real predictions (fallback; no historical examples qualified)",
            "examples": len(fallback),
            "home": fallback_counts["Home"], "draw": fallback_counts["Draw"],
            "away": fallback_counts["Away"],
            "ready": len(fallback) >= 200 and all(fallback_counts[name] >= 10 for name in ("Home", "Draw", "Away")),
        })
        return fallback

    def predicted_fixture_ids(self):
        """Return provider fixture IDs that already have a saved real prediction."""
        with self.connect() as db:
            rows = db.execute("""SELECT DISTINCT fixture_id FROM prediction_runs
                WHERE is_demo = 0 AND fixture_id IS NOT NULL""").fetchall()
        return {int(row[0]) for row in rows if row[0] is not None}

    def pending_predictions(self):
        with self.connect() as db:
            return db.execute("""SELECT id, fixture_id, markets_json FROM prediction_runs
                WHERE is_demo = 0 AND result_status = 'pending' AND fixture_id IS NOT NULL
                ORDER BY id""").fetchall()

    def performance_records(self):
        """Return saved and settled real predictions for accuracy reporting."""
        with self.connect() as db:
            return db.execute("""SELECT created_at_utc, result_status, outcomes_json,
                markets_json, actual_home_goals, actual_away_goals
                FROM prediction_runs WHERE is_demo = 0 ORDER BY created_at_utc""").fetchall()

    def settle_prediction(self, prediction_id, home_goals, away_goals, outcomes):
        with self.connect() as db:
            db.execute("""UPDATE prediction_runs SET result_status = 'settled',
                actual_home_goals = ?, actual_away_goals = ?, settled_at_utc = ?,
                outcomes_json = ? WHERE id = ? AND result_status = 'pending'""",
                (home_goals, away_goals, datetime.now(timezone.utc).isoformat(),
                 json.dumps(outcomes), prediction_id))



class HistoricalBacktestWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, database_path, from_year, minimum_history):
        super().__init__()
        self.database_path = database_path
        self.from_year = from_year
        self.minimum_history = minimum_history

    def run(self):
        try:
            result = run_historical_backtest(
                self.database_path,
                from_year=self.from_year,
                minimum_history=self.minimum_history,
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class ProfileWeightingExperimentWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, database_path, from_year, minimum_history):
        super().__init__()
        self.database_path = database_path
        self.from_year = from_year
        self.minimum_history = minimum_history

    def run(self):
        try:
            result = run_profile_weighting_experiment(
                self.database_path,
                from_year=self.from_year,
                minimum_history=self.minimum_history,
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class DrawProbabilityExperimentWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, database_path, from_year, minimum_history):
        super().__init__()
        self.database_path = database_path
        self.from_year = from_year
        self.minimum_history = minimum_history

    def run(self):
        try:
            result = run_draw_probability_experiment(
                self.database_path,
                from_year=self.from_year,
                minimum_history=self.minimum_history,
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class Card(QFrame):
    def __init__(self, title, value, note):
        super().__init__()
        self.setStyleSheet("QFrame{background:#111D30;border:1px solid #26364D;border-radius:10px}")
        box = QVBoxLayout(self)
        self.title_label = QLabel(title)
        self.value_label = QLabel(value)
        self.note_label = QLabel(note)
        self.title_label.setStyleSheet("color:#94A9C7;border:0;font-size:11px;font-weight:700")
        self.value_label.setStyleSheet("font-size:25px;font-weight:800;color:#168BFF;border:0")
        self.note_label.setStyleSheet("color:#94A9C7;border:0;font-size:11px")
        box.addWidget(self.title_label); box.addWidget(self.value_label); box.addWidget(self.note_label)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1100, 740)
        self.store = Store()
        self._local_ml_model_cache = None
        self._local_ml_model_cache_loaded = False
        self.historical_db = HistoricalDatabase(self.store.path)
        self.csv_importer = HistoricalCsvImporter(self.store.path)
        self.reconciliation_db = HistoricalReconciliation(self.store.path)
        self.player_intelligence_db = PlayerIntelligenceDatabase(self.store.path)
        self.prediction_tracker = PredictionTracker(self.store.path)
        self.setStyleSheet(APP_STYLESHEET)
        root = QWidget(); outer = QVBoxLayout(root)
        head = QHBoxLayout()
        # Keep the app identity area intentionally blank until a neutral name is chosen.
        head.addStretch()
        outer.addLayout(head)
        self.warning = QLabel("Forecasts are estimates, not guarantees. Demo fixtures are illustrative; real-match analysis requires provider data.")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("background:#302817;color:#F5B942;padding:10px;border:1px solid #725521;border-radius:7px")
        outer.addWidget(self.warning)
        self.tabs = QTabWidget()
        self.add_scrollable_tab(self.dashboard(), "Dashboard")
        self.add_scrollable_tab(self.live_fixtures_page(), "Live Fixtures")
        self.add_scrollable_tab(self.history_page(), "Prediction History")
        self.add_scrollable_tab(self.performance(), "Performance Lab")
        self.add_scrollable_tab(self.data_library_page(), "Data Library")
        self.add_scrollable_tab(self.reconciliation_page(), "Reconciliation")
        self.add_scrollable_tab(self.player_intelligence_page(), "Player Intelligence")
        self.add_scrollable_tab(self.prediction_tracker_page(), "Prediction Tracker")
        outer.addWidget(self.tabs); self.setCentralWidget(root)
        # Open directly on the real-fixture scanner, where Double Chance is the default market.
        self.tabs.setCurrentIndex(1)
        self.refresh_history()
        self.update_api_status()
        self.restore_cached_fixtures()
        enable_text_selection(self)


    def add_scrollable_tab(self, page, title):
        """Give every main page a persistent right-side scrollbar and full-height content."""
        if isinstance(page, QScrollArea):
            scroll = page
        else:
            page_layout = page.layout()
            if page_layout is not None:
                page_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet(
            "QScrollBar:vertical{background:#0B1422;width:14px;margin:2px 2px 2px 2px;}"
            "QScrollBar::handle:vertical{background:#38516F;min-height:34px;border-radius:6px;}"
            "QScrollBar::handle:vertical:hover{background:#168BFF;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0px;}"
            "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:transparent;}"
        )
        self.tabs.addTab(scroll, title)

    def reconciliation_page(self):
        page = QWidget()
        box = QVBoxLayout(page)
        heading = QLabel("HISTORICAL DATA RECONCILIATION")
        heading.setStyleSheet("font-size:19px;font-weight:800;color:#EAF2FF")
        box.addWidget(heading)
        intro = QLabel(
            "Match CSV team identities to API-Football teams, then link corresponding fixtures. "
            "Suggestions are ranked by name similarity, but every link requires your approval. "
            "Original CSV IDs and historical rows remain unchanged."
        )
        intro.setWordWrap(True)
        box.addWidget(intro)
        self.reconciliation_summary = QLabel("")
        self.reconciliation_summary.setWordWrap(True)
        box.addWidget(self.reconciliation_summary)

        team_heading = QLabel("1. REVIEW TEAM IDENTITIES")
        team_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(team_heading)
        self.reconciliation_team_table = QTableWidget(0, 4)
        self.reconciliation_team_table.setHorizontalHeaderLabels(
            ["Competition ID", "CSV team name", "Suggested API-Football team", "Similarity"]
        )
        self.reconciliation_team_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.reconciliation_team_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.reconciliation_team_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.reconciliation_team_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.reconciliation_team_table)
        team_actions = QHBoxLayout()
        self.approve_team_link_button = QPushButton("Approve Selected Team Match")
        self.approve_team_link_button.clicked.connect(self.approve_selected_team_identity)
        team_actions.addWidget(self.approve_team_link_button)
        team_actions.addStretch()
        box.addLayout(team_actions)

        fixture_heading = QLabel("2. REVIEW FIXTURE IDENTITIES")
        fixture_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(fixture_heading)
        fixture_note = QLabel(
            "Fixture suggestions appear after both home and away team identities have been approved. "
            "Matching scores and nearby dates are highlighted for review."
        )
        fixture_note.setWordWrap(True)
        box.addWidget(fixture_note)
        self.reconciliation_fixture_table = QTableWidget(0, 6)
        self.reconciliation_fixture_table.setHorizontalHeaderLabels(
            ["CSV fixture", "API fixture", "CSV date", "API date", "Match", "Score check"]
        )
        self.reconciliation_fixture_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.reconciliation_fixture_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.reconciliation_fixture_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.reconciliation_fixture_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.reconciliation_fixture_table)
        fixture_actions = QHBoxLayout()
        self.approve_fixture_link_button = QPushButton("Approve Selected Fixture Match")
        self.approve_fixture_link_button.clicked.connect(self.approve_selected_fixture_identity)
        fixture_actions.addWidget(self.approve_fixture_link_button)
        refresh = QPushButton("Refresh Reconciliation")
        refresh.clicked.connect(self.refresh_reconciliation)
        fixture_actions.addWidget(refresh)
        fixture_actions.addStretch()
        box.addLayout(fixture_actions)
        self.refresh_reconciliation()
        return page

    def refresh_reconciliation(self):
        if not hasattr(self, "reconciliation_team_table"):
            return
        summary = self.reconciliation_db.summary()
        self.reconciliation_summary.setText(
            f"CSV teams: {summary['csv_teams']}  •  API-Football teams: {summary['provider_teams']}  •  "
            f"Approved team links: {summary['linked_teams']}  •  CSV fixtures: {summary['csv_fixtures']}  •  "
            f"Approved fixture links: {summary['linked_fixtures']}"
        )
        teams = self.reconciliation_db.team_candidates()
        table = self.reconciliation_team_table
        table.setRowCount(len(teams))
        for row_index, record in enumerate(teams):
            candidates = record["candidates"]
            suggested = candidates[0] if candidates else None
            values = [
                record["competition_id"],
                record["source_team_name"],
                suggested["team_name"] if suggested else "No candidate found",
                f"{suggested['score']:.0%}" if suggested else "—",
            ]
            for column, value in enumerate(values):
                table.setItem(row_index, column, QTableWidgetItem(str(value)))
            table.item(row_index, 0).setData(Qt.ItemDataRole.UserRole, record)
            if suggested and suggested["exact"]:
                table.item(row_index, 3).setToolTip("Exact normalized name match; still requires approval.")
            elif suggested:
                table.item(row_index, 3).setToolTip(
                    "Name similarity is a suggestion only. Confirm the club before approving."
                )
        table.resizeColumnsToContents()

        fixtures = self.reconciliation_db.fixture_candidates()
        fixture_table = self.reconciliation_fixture_table
        fixture_table.setRowCount(len(fixtures))
        for row_index, record in enumerate(fixtures):
            values = [
                record["csv_fixture_id"], record["api_fixture_id"],
                record["csv_date"], record["api_date"],
                f"{record['csv_home']} vs {record['csv_away']}",
                "Scores agree" if record["score_match"] else "Review scores",
            ]
            for column, value in enumerate(values):
                fixture_table.setItem(row_index, column, QTableWidgetItem(str(value)))
            fixture_table.item(row_index, 0).setData(Qt.ItemDataRole.UserRole, record)
        fixture_table.resizeColumnsToContents()

    def approve_selected_team_identity(self):
        row = self.reconciliation_team_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select a team", "Select a CSV team row first.")
            return
        record = self.reconciliation_team_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        candidates = record["candidates"]
        if not candidates:
            QMessageBox.warning(self, "No candidate", "No API-Football team candidate was found for this CSV team.")
            return
        options = [f"{item['team_name']} (ID {item['team_id']}, {item['score']:.0%})"
                   for item in candidates]
        choice, accepted = QInputDialog.getItem(
            self, "Confirm team identity",
            f"Which API-Football team is '{record['source_team_name']}'?",
            options, 0, False
        )
        if not accepted:
            return
        target = candidates[options.index(choice)]
        try:
            self.reconciliation_db.approve_team_link(
                record["source_team_id"], record["competition_id"], target["team_id"]
            )
        except (ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Team mapping not saved", str(exc))
            return
        self.refresh_reconciliation()
        QMessageBox.information(
            self, "Team identity approved",
            f"{record['source_team_name']} is now linked to {target['team_name']}."
        )

    def approve_selected_fixture_identity(self):
        row = self.reconciliation_fixture_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select a fixture", "Select a CSV/API fixture pair first.")
            return
        record = self.reconciliation_fixture_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        answer = QMessageBox.question(
            self, "Confirm fixture identity",
            f"Link CSV fixture {record['csv_fixture_id']} ({record['csv_home']} vs {record['csv_away']}) "
            f"to API-Football fixture {record['api_fixture_id']}?\n\n"
            f"Dates: {record['csv_date']} / {record['api_date']}\n"
            f"Scores agree: {'Yes' if record['score_match'] else 'No'}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.reconciliation_db.approve_fixture_link(
                record["csv_fixture_id"], record["api_fixture_id"], record["competition_id"]
            )
        except (ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "Fixture mapping not saved", str(exc))
            return
        self.refresh_reconciliation()
        QMessageBox.information(self, "Fixture identity approved", "The fixture link has been saved.")

    def player_intelligence_page(self):
        page = QWidget()
        box = QVBoxLayout(page)
        heading = QLabel("PLAYER AVAILABILITY & TEAM PERFORMANCE")
        heading.setStyleSheet("font-size:19px;font-weight:800;color:#EAF2FF")
        box.addWidget(heading)
        intro = QLabel(
            "Compare a team's completed results when a player appeared, when a confirmed injury "
            "report ruled them out, and when their absence reason is unknown. Unknown absences are "
            "never treated as injuries. Records accumulate as match intelligence is captured."
        )
        intro.setWordWrap(True)
        box.addWidget(intro)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Team API ID:"))
        self.intel_team_id = QSpinBox()
        self.intel_team_id.setRange(1, 999999)
        controls.addWidget(self.intel_team_id)
        controls.addWidget(QLabel("Player API ID:"))
        self.intel_player_id = QSpinBox()
        self.intel_player_id.setRange(1, 99999999)
        controls.addWidget(self.intel_player_id)
        compare = QPushButton("Compare performance")
        compare.clicked.connect(self.refresh_player_comparison)
        controls.addWidget(compare)
        box.addLayout(controls)
        self.player_intel_status = QLabel(
            "Enter the API-Football team and player IDs. Historical coverage depends on the "
            "matches, injury reports and player statistics stored in your local database."
        )
        self.player_intel_status.setWordWrap(True)
        box.addWidget(self.player_intel_status)
        self.player_intel_table = QTableWidget(0, 9)
        self.player_intel_table.setHorizontalHeaderLabels([
            "Availability group", "Matches", "Wins", "Win rate", "Points / match",
            "Goals for", "Goals against", "Corners for", "Player rating"
        ])
        self.player_intel_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.player_intel_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.player_intel_table.horizontalHeader().setStretchLastSection(True)
        enable_table_copy(self.player_intel_table)
        box.addWidget(self.player_intel_table, 1)
        return page

    def refresh_player_comparison(self):
        team_id = self.intel_team_id.value()
        player_id = self.intel_player_id.value()
        result = self.player_intelligence_db.compare_team_with_player(team_id, player_id)
        labels = [
            ("Player appeared", "player_played"),
            ("Confirmed injury absence", "confirmed_injured_absence"),
            ("Absence reason unknown", "absence_unknown"),
        ]
        self.player_intel_table.setRowCount(len(labels))
        for row, (label, key) in enumerate(labels):
            stats = result[key]
            def fmt(value, suffix=""):
                return f"{value:.2f}{suffix}" if value is not None else "—"
            values = [
                label, stats["matches"], stats["wins"], fmt(stats["win_rate"]) if stats["win_rate"] is not None else "—",
                fmt(stats["points_per_match"]), fmt(stats["average_goals_for"]),
                fmt(stats["average_goals_against"]), fmt(stats["average_corners_for"]),
                fmt(stats["average_player_rating"]),
            ]
            if stats["win_rate"] is not None:
                values[3] = f"{stats['win_rate']:.1%}"
            for column, value in enumerate(values):
                self.player_intel_table.setItem(row, column, QTableWidgetItem(str(value)))
        snapshots = self.player_intelligence_db.player_appearances(player_id, limit=500)
        injuries = self.player_intelligence_db.player_availability_history(player_id)
        self.player_intel_status.setText(
            f"Player records: {len(snapshots)} match appearances • {len(injuries)} availability reports. "
            "A player absent from a lineup is not assumed injured unless a matching injury/suspension "
            "report exists for that fixture. Small samples should be interpreted cautiously."
        )

    def data_library_page(self):
        # Keep the full Data Library navigable while giving long tables their
        # own bounded viewport and scrollbars.
        page = QWidget()
        box = QVBoxLayout(page)
        heading = QLabel("HISTORICAL FOOTBALL DATABASE")
        heading.setStyleSheet("font-size:19px;font-weight:800;color:#EAF2FF")
        box.addWidget(heading)
        intro = QLabel(
            "Import historical seasons manually. Match analysis checks this local archive first "
            "and only requests missing history from API-Football. Missing statistics remain unavailable, not zero."
        )
        intro.setWordWrap(True)
        box.addWidget(intro)

        quality_heading = QLabel("DATA INTEGRITY & COVERAGE  •  JANUARY 2020 ONWARD")
        quality_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(quality_heading)
        quality_note = QLabel(
            "Run a read-only scan of the local match database. It checks duplicate match identities, "
            "missing or invalid results, suspicious season/date combinations, and actual league-season coverage. "
            "No records are changed or deleted."
        )
        quality_note.setWordWrap(True)
        box.addWidget(quality_note)
        quality_actions = QHBoxLayout()
        self.run_data_quality_button = QPushButton("Run Data Integrity Scan")
        self.run_data_quality_button.clicked.connect(self.run_data_quality_scan)
        quality_actions.addWidget(self.run_data_quality_button)
        self.data_quality_summary = QLabel("Run the scan to inspect all valid dated records from January 2020 onward.")
        self.data_quality_summary.setWordWrap(True)
        quality_actions.addWidget(self.data_quality_summary, 1)
        box.addLayout(quality_actions)

        self.data_quality_issues_table = QTableWidget(0, 3)
        self.data_quality_issues_table.setHorizontalHeaderLabels(["Integrity check", "Records / groups", "What it means"])
        self.data_quality_issues_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.data_quality_issues_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.data_quality_issues_table.horizontalHeader().setStretchLastSection(True)
        self.data_quality_issues_table.setMaximumHeight(230)
        enable_table_copy(self.data_quality_issues_table)
        box.addWidget(self.data_quality_issues_table)

        quality_coverage_heading = QLabel("VERIFIED HISTORICAL COVERAGE (2020+)")
        quality_coverage_heading.setStyleSheet("font-size:14px;font-weight:700;color:#168BFF;margin-top:6px")
        box.addWidget(quality_coverage_heading)
        self.verified_coverage_total_label = QLabel(
            "Verified coverage totals will appear after the integrity scan."
        )
        self.verified_coverage_total_label.setWordWrap(True)
        self.verified_coverage_total_label.setStyleSheet(
            "color:#D8E5F7;font-weight:600;padding:4px;background:#101B2B;border-radius:6px"
        )
        box.addWidget(self.verified_coverage_total_label)
        self.data_quality_coverage_table = QTableWidget(0, 9)
        self.data_quality_coverage_table.setHorizontalHeaderLabels([
            "Competition", "Country", "Season", "Matches", "Completed",
            "Teams", "CSV", "API", "Date range"
        ])
        self.data_quality_coverage_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.data_quality_coverage_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.data_quality_coverage_table.horizontalHeader().setStretchLastSection(True)
        self.data_quality_coverage_table.setMaximumHeight(260)
        self.data_quality_coverage_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.data_quality_coverage_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.data_quality_coverage_table)
        box.addWidget(self.data_quality_coverage_table)

        duplicate_heading = QLabel("POTENTIAL DUPLICATE MATCHES  •  REVIEW BEFORE CLEANUP")
        duplicate_heading.setStyleSheet("font-size:14px;font-weight:700;color:#168BFF;margin-top:6px")
        box.addWidget(duplicate_heading)
        self.data_quality_duplicates_table = QTableWidget(0, 7)
        self.data_quality_duplicates_table.setHorizontalHeaderLabels([
            "Competition", "Date", "Home", "Away", "Records", "Stored scores", "Fixture IDs"
        ])
        self.data_quality_duplicates_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.data_quality_duplicates_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.data_quality_duplicates_table.horizontalHeader().setStretchLastSection(True)
        self.data_quality_duplicates_table.setMaximumHeight(220)
        self.data_quality_duplicates_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.data_quality_duplicates_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.data_quality_duplicates_table)
        box.addWidget(self.data_quality_duplicates_table)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Competition:"))
        self.library_competition = QComboBox()
        for competition in MAJOR_COMPETITIONS:
            self.library_competition.addItem(
                f"{competition['name']} ({competition['country']})", competition["league_id"]
            )
        controls.addWidget(self.library_competition, 2)
        controls.addWidget(QLabel("From:"))
        self.library_season_from = QSpinBox()
        self.library_season_from.setRange(2000, 2035)
        self.library_season_from.setValue(2021)
        controls.addWidget(self.library_season_from)
        controls.addWidget(QLabel("To:"))
        self.library_season_to = QSpinBox()
        self.library_season_to.setRange(2000, 2035)
        self.library_season_to.setValue(2026)
        controls.addWidget(self.library_season_to)
        box.addLayout(controls)
        actions = QHBoxLayout()
        self.import_competition_button = QPushButton("Import Selected Competition")
        self.import_competition_button.clicked.connect(self.sync_selected_competition)
        actions.addWidget(self.import_competition_button)
        self.import_all_button = QPushButton("Import All Major Competitions")
        self.import_all_button.clicked.connect(self.sync_all_major_competitions)
        actions.addWidget(self.import_all_button)
        self.import_csv_button = QPushButton("Import Historical CSV")
        self.import_csv_button.clicked.connect(self.import_historical_csv)
        actions.addWidget(self.import_csv_button)
        self.scan_csv_folder_button = QPushButton("Add Folder + Subfolders")
        self.scan_csv_folder_button.clicked.connect(self.scan_historical_csv_folder)
        actions.addWidget(self.scan_csv_folder_button)
        self.add_csv_files_button = QPushButton("Add Multiple CSV Files")
        self.add_csv_files_button.clicked.connect(self.add_historical_csv_files)
        actions.addWidget(self.add_csv_files_button)
        self.clear_csv_queue_button = QPushButton("Clear Import Queue")
        self.clear_csv_queue_button.clicked.connect(self.clear_csv_import_queue)
        actions.addWidget(self.clear_csv_queue_button)
        self.bulk_import_csv_button = QPushButton("Import Reviewed Files")
        self.bulk_import_csv_button.clicked.connect(self.import_reviewed_csv_files)
        self.bulk_import_csv_button.setEnabled(False)
        actions.addWidget(self.bulk_import_csv_button)
        self.clear_csv_imports_button = QPushButton("Clear CSV Imports")
        self.clear_csv_imports_button.clicked.connect(self.clear_csv_imports)
        actions.addWidget(self.clear_csv_imports_button)
        refresh = QPushButton("Refresh Summary")
        refresh.clicked.connect(self.refresh_data_library)
        actions.addWidget(refresh)
        box.addLayout(actions)
        synced_actions = QHBoxLayout()
        self.import_synced_data_button = QPushButton("Import Synced OpenFootball Dataset")
        self.import_synced_data_button.clicked.connect(self.import_synced_openfootball_data)
        synced_actions.addWidget(self.import_synced_data_button)
        synced_actions.addWidget(QLabel("Optional bundled public-domain archive (separate from your imported CSV history)"))
        synced_actions.addStretch()
        box.addLayout(synced_actions)
        self.csv_folder_preview = QTableWidget(0, 7)
        self.csv_folder_preview.setHorizontalHeaderLabels([
            "CSV file", "Competition (edit if needed)", "Country (edit if needed)",
            "Season / AUTO", "Rows", "Date range", "Import status"
        ])
        self.csv_folder_preview.setEditTriggers(QTableWidget.EditTrigger.DoubleClicked |
                                                 QTableWidget.EditTrigger.EditKeyPressed)
        self.csv_folder_preview.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.csv_folder_preview.horizontalHeader().setStretchLastSection(True)
        self.csv_folder_preview.setMinimumHeight(150)
        self.csv_folder_preview.setMaximumHeight(230)
        self.csv_folder_preview.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.csv_folder_preview.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.csv_folder_preview)
        box.addWidget(self.csv_folder_preview)
        self.csv_folder_path = ""
        self.library_summary = QLabel("")
        self.library_summary.setWordWrap(True)
        self.library_status = QLabel("Manual synchronization only. Each season import generally uses one API request.")
        self.library_status.setWordWrap(True)
        box.addWidget(self.library_summary)
        box.addWidget(self.library_status)
        self.library_table = QTableWidget(0, 7)
        self.library_table.setHorizontalHeaderLabels([
            "Competition", "Season", "Matches", "Completed", "Status", "Last sync (UTC)", "Details"
        ])
        self.library_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.library_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.library_table.horizontalHeader().setStretchLastSection(True)
        self.library_table.setMinimumHeight(150)
        self.library_table.setMaximumHeight(250)
        self.library_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.library_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.library_table)
        box.addWidget(self.library_table)
        coverage_heading = QLabel("IMPORTED MATCH COVERAGE")
        coverage_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(coverage_heading)
        self.imported_coverage_total_label = QLabel("Imported coverage totals: loading…")
        self.imported_coverage_total_label.setWordWrap(True)
        self.imported_coverage_total_label.setStyleSheet(
            "color:#D8E5F7;font-weight:600;padding:4px;background:#101B2B;border-radius:6px"
        )
        box.addWidget(self.imported_coverage_total_label)
        coverage_note = QLabel(
            "Breakdown of the records actually stored in this local database, including CSV/API source, "
            "season range, completed matches and distinct teams."
        )
        coverage_note.setWordWrap(True)
        box.addWidget(coverage_note)
        self.coverage_table = QTableWidget(0, 10)
        self.coverage_table.setHorizontalHeaderLabels([
            "Competition", "Country", "Season", "Matches", "Completed",
            "Teams", "CSV", "API", "Date range", "Matches with corners"
        ])
        self.coverage_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.coverage_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.coverage_table.horizontalHeader().setStretchLastSection(True)
        self.coverage_table.setMinimumHeight(170)
        self.coverage_table.setMaximumHeight(280)
        self.coverage_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.coverage_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.coverage_table)
        self.coverage_table.cellDoubleClicked.connect(
            lambda row, column: self.show_coverage_details(row)
        )
        box.addWidget(self.coverage_table)
        coverage_actions = QHBoxLayout()
        coverage_actions.addWidget(QLabel("Double-click a competition/season row or select it and view details."))
        coverage_actions.addStretch()
        self.view_coverage_details_button = QPushButton("View selected details")
        self.view_coverage_details_button.clicked.connect(
            lambda: self.show_coverage_details(self.coverage_table.currentRow())
        )
        coverage_actions.addWidget(self.view_coverage_details_button)
        box.addLayout(coverage_actions)
        self.coverage_table.cellClicked.connect(
            lambda row, column: self.show_coverage_details(row)
        )
        self.csv_history_page = 0
        self.csv_history_page_size = 100
        csv_heading = QLabel("CSV IMPORT HISTORY")
        csv_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(csv_heading)
        self.csv_history_total_label = QLabel("CSV import records: loading…")
        self.csv_history_total_label.setStyleSheet("color:#D8E5F7;font-weight:600;padding:3px")
        box.addWidget(self.csv_history_total_label)
        self.csv_import_history_table = QTableWidget(0, 6)
        self.csv_import_history_table.setHorizontalHeaderLabels([
            "File", "Competition", "Season", "Imported", "Skipped", "Imported (UTC)"
        ])
        self.csv_import_history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.csv_import_history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.csv_import_history_table.horizontalHeader().setStretchLastSection(True)
        self.csv_import_history_table.setMinimumHeight(150)
        self.csv_import_history_table.setMaximumHeight(250)
        self.csv_import_history_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.csv_import_history_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        enable_table_copy(self.csv_import_history_table)
        self.csv_import_history_table.cellDoubleClicked.connect(
            lambda row, column: self.show_csv_import_details(row)
        )
        box.addWidget(self.csv_import_history_table)
        csv_page_actions = QHBoxLayout()
        self.csv_history_page_label = QLabel("Page 1")
        self.csv_history_previous_button = QPushButton("Previous 100")
        self.csv_history_previous_button.clicked.connect(
            lambda: self.change_csv_history_page(-1)
        )
        self.csv_history_next_button = QPushButton("Next 100")
        self.csv_history_next_button.clicked.connect(
            lambda: self.change_csv_history_page(1)
        )
        csv_page_actions.addWidget(self.csv_history_previous_button)
        csv_page_actions.addWidget(self.csv_history_page_label)
        csv_page_actions.addWidget(self.csv_history_next_button)
        csv_page_actions.addStretch()
        box.addLayout(csv_page_actions)
        csv_actions = QHBoxLayout()
        csv_actions.addWidget(QLabel("Double-click an imported file or select it and view details."))
        csv_actions.addStretch()
        self.view_csv_details_button = QPushButton("View selected CSV details")
        self.view_csv_details_button.clicked.connect(
            lambda: self.show_csv_import_details(self.csv_import_history_table.currentRow())
        )
        csv_actions.addWidget(self.view_csv_details_button)
        box.addLayout(csv_actions)
        self.csv_import_history_table.cellClicked.connect(
            lambda row, column: self.show_csv_import_details(row)
        )
        self.library_detail_panel = QLabel(
            "DATA INSPECTION\nSelect a row in Imported Match Coverage or CSV Import History "
            "to see its details here. You no longer need to double-click or use a separate button."
        )
        self.library_detail_panel.setWordWrap(True)
        self.library_detail_panel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.library_detail_panel.setStyleSheet(
            "background:#101B2B;color:#D8E5F7;border:1px solid #26364D;"
            "border-radius:8px;padding:10px;margin-top:6px"
        )
        box.addWidget(self.library_detail_panel)
        self.refresh_data_library()

        return page

    def run_data_quality_scan(self):
        """Display read-only integrity diagnostics for the local historical archive."""
        if not hasattr(self, "data_quality_summary"):
            return
        self.run_data_quality_button.setEnabled(False)
        self.run_data_quality_button.setText("Scanning…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            report = inspect_data_quality(self.historical_db.path, from_year=2020)
            self.data_quality_summary.setText(
                f"Stored records: {report['total_records']:,}  •  "
                f"2020+ valid-date records: {report['records_in_scope']:,}  •  "
                f"Completed: {report['completed_matches']:,}  •  "
                f"Competitions: {report['competitions']}  •  "
                f"Competition-seasons: {report['competition_seasons']}  •  "
                f"Before 2020: {report['records_before_start_year']:,}  •  Invalid dates: {report['invalid_date_records']:,}"
            )
            issues = report["issues"]
            self.data_quality_issues_table.setRowCount(len(issues))
            for row_index, item in enumerate(issues):
                values = [item["issue"], item["count"], item["detail"]]
                for column, value in enumerate(values):
                    self.data_quality_issues_table.setItem(
                        row_index, column, QTableWidgetItem(str(value))
                    )

            coverage = report["coverage"]
            verified_matches = sum(item["matches"] for item in coverage)
            verified_completed = sum(item["completed"] for item in coverage)
            verified_competitions = len({item["competition"] for item in coverage})
            self.verified_coverage_total_label.setText(
                f"2020+ verified totals: {verified_matches:,} matches  •  "
                f"{verified_completed:,} completed  •  {verified_competitions:,} competitions  •  "
                f"{len(coverage):,} competition-seasons"
            )
            self.data_quality_coverage_table.setRowCount(len(coverage))
            for row_index, item in enumerate(coverage):
                values = [
                    item["competition"], item["country"] or "—", item["season"] or "—",
                    item["matches"], item["completed"], item["teams"], item["csv"],
                    item["api"], f"{item['date_from']} → {item['date_to']}",
                ]
                for column, value in enumerate(values):
                    self.data_quality_coverage_table.setItem(
                        row_index, column, QTableWidgetItem(str(value))
                    )

            duplicates = report["duplicate_samples"]
            self.data_quality_duplicates_table.setRowCount(len(duplicates))
            for row_index, item in enumerate(duplicates):
                values = [
                    item["competition"], item["date"], item["home_team"], item["away_team"],
                    item["records"], item["scores"], item["fixture_ids"],
                ]
                for column, value in enumerate(values):
                    self.data_quality_duplicates_table.setItem(
                        row_index, column, QTableWidgetItem(str(value))
                    )
            if not duplicates:
                self.data_quality_duplicates_table.setRowCount(1)
                self.data_quality_duplicates_table.setItem(
                    0, 0, QTableWidgetItem("No potential duplicate match identities found.")
                )
            self.data_quality_coverage_table.resizeColumnsToContents()
            self.data_quality_issues_table.resizeColumnsToContents()
            self.data_quality_duplicates_table.resizeColumnsToContents()
        except (sqlite3.Error, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Data integrity scan", f"Could not complete the scan: {exc}")
        finally:
            QApplication.restoreOverrideCursor()
            self.run_data_quality_button.setEnabled(True)
            self.run_data_quality_button.setText("Run Data Integrity Scan")

    def refresh_data_library(self):
        if not hasattr(self, "library_table"):
            return
        stats = self.historical_db.stats()
        corner_coverage = self.historical_db.corner_coverage_summary()
        advanced_coverage = self.historical_db.advanced_metrics_coverage()["by_metric"]
        self.library_summary.setText(
            f"Stored matches: {stats['matches']:,}  •  Completed: {stats['completed']:,}  •  "
            f"Competitions: {stats['competitions']}  •  Competition-seasons: {stats['competition_seasons']}  •  "
            f"Matches with saved statistics: {stats['with_statistics']:,}  •  "
            f"Completed matches with both corner totals: {corner_coverage['completed_with_corners']:,}  •  "
            f"Advanced metrics — xG: {advanced_coverage['xg']:,}, shots: {advanced_coverage['shots']:,}, "
            f"shots on target: {advanced_coverage['shots_on_target']:,}, possession: {advanced_coverage['possession']:,}, "
            f"fouls: {advanced_coverage['fouls']:,}, cards: {advanced_coverage['yellow_cards'] + advanced_coverage['red_cards']:,}"
        )
        coverage = self.historical_db.coverage_summary()
        self.imported_coverage_total_label.setText(
            f"All imported records: {stats['matches']:,} matches  •  "
            f"{stats['completed']:,} completed  •  {stats['competitions']:,} competitions  •  "
            f"{stats['competition_seasons']:,} competition-seasons"
        )
        corner_rows = self.historical_db.corner_coverage_summary()["by_competition"]
        corner_counts = {
            (row["competition"], row["season"]): row["matches"] for row in corner_rows
        }
        self.coverage_table.setRowCount(len(coverage))
        for row_index, record in enumerate(coverage):
            values = [
                record["competition"], record["country"] or "—", record["season"],
                record["match_count"], record["completed_count"], record["team_count"],
                record["csv_count"], record["api_count"],
                f"{record['date_from']} → {record['date_to']}",
                corner_counts.get((record["competition"], record["season"]), 0),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 0:
                    detail_record = dict(record)
                    detail_record["corner_matches"] = corner_counts.get(
                        (record["competition"], record["season"]), 0
                    )
                    item.setData(Qt.ItemDataRole.UserRole, detail_record)
                self.coverage_table.setItem(row_index, column, item)
        rows = self.historical_db.season_summary()
        self.library_table.setRowCount(len(rows))
        for row_index, record in enumerate(rows):
            values = [
                f"{record['competition']} ({record['country'] or '—'})",
                record["season"], record["match_count"], record["completed_count"],
                record["status"], (record["synced_at_utc"] or "").replace("T", " ")[:19],
                record["error"] or "—",
            ]
            for column, value in enumerate(values):
                self.library_table.setItem(row_index, column, QTableWidgetItem(str(value)))
        if hasattr(self, "csv_import_history_table"):
            total_imports = self.csv_importer.history_count()
            page_size = self.csv_history_page_size
            total_pages = max(1, (total_imports + page_size - 1) // page_size)
            self.csv_history_page = min(max(0, self.csv_history_page), total_pages - 1)
            offset = self.csv_history_page * page_size
            imports = self.csv_importer.history(limit=page_size, offset=offset)
            first_record = offset + 1 if total_imports else 0
            last_record = min(offset + len(imports), total_imports)
            self.csv_history_total_label.setText(
                f"Total CSV import records: {total_imports:,}"
            )
            self.csv_history_page_label.setText(
                f"Showing {first_record:,}–{last_record:,} of {total_imports:,}  •  "
                f"Page {self.csv_history_page + 1} of {total_pages}"
            )
            self.csv_history_previous_button.setEnabled(self.csv_history_page > 0)
            self.csv_history_next_button.setEnabled(self.csv_history_page < total_pages - 1)
            self.csv_import_history_table.setRowCount(len(imports))
            for row_index, record in enumerate(imports):
                values = [
                    record["file_name"], record["competition"], record["season"],
                    record["imported_rows"], record["skipped_rows"],
                    (record["imported_at_utc"] or "").replace("T", " ")[:19],
                ]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    if column == 0:
                        item.setData(Qt.ItemDataRole.UserRole, record.get("file_sha256"))
                    self.csv_import_history_table.setItem(row_index, column, item)

    def change_csv_history_page(self, direction):
        """Move through the complete CSV import history in pages."""
        total = self.csv_importer.history_count()
        page_size = self.csv_history_page_size
        total_pages = max(1, (total + page_size - 1) // page_size)
        self.csv_history_page = min(
            max(0, self.csv_history_page + int(direction)), total_pages - 1
        )
        self.refresh_data_library()

    def show_coverage_details(self, row):
        if row is None or row < 0:
            QMessageBox.information(self, "Select a competition", "Select a competition/season row first.")
            return
        item = self.coverage_table.item(row, 0)
        record = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not record:
            return
        details = [
            f"Competition: {record['competition']}",
            f"Country: {record.get('country') or '—'}",
            f"Season: {record['season']}",
            f"Stored matches: {record['match_count']:,}",
            f"Completed matches: {record['completed_count']:,}",
            f"Distinct teams: {record['team_count']:,}",
            f"CSV records: {record['csv_count']:,}",
            f"API records: {record['api_count']:,}",
            f"Date range: {record.get('date_from') or '—'} to {record.get('date_to') or '—'}",
            f"Completed matches with both corner totals: {record['corner_matches']:,}",
        ]
        if hasattr(self, "library_detail_panel"):
            self.library_detail_panel.setText("COMPETITION / SEASON DETAILS\n" + "\n".join(details))

    def show_csv_import_details(self, row):
        if row is None or row < 0:
            QMessageBox.information(self, "Select an imported file", "Select a CSV import row first.")
            return
        item = self.csv_import_history_table.item(row, 0)
        file_hash = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not file_hash:
            return
        record = self.csv_importer.inspect_import(file_hash)
        if not record:
            QMessageBox.warning(self, "Import details unavailable", "The selected import record could not be found.")
            return
        headers = record.get("headers")
        mapped = record.get("mapped_columns") or {}
        lines = [
            f"File: {record['file_name']}",
            f"Competition: {record['competition']}",
            f"Recorded season: {record['season']}",
            f"Rows stored at import: {record['imported_rows']:,}",
            f"Rows skipped: {record['skipped_rows']:,}",
            f"Corner rows detected while parsing: {record.get('parsed_corner_rows', 0):,}",
            f"Stored rows still linked to this CSV: {record.get('stored_matches_found', 0):,}",
            f"Stored rows with both corner totals: {record.get('stored_corner_matches', 0):,}",
            "",
        ]
        if headers:
            lines.append("ORIGINAL CSV HEADERS")
            lines.append(", ".join(headers))
            lines.append("")
            lines.append("RECOGNISED COLUMN MAPPING")
            if mapped:
                lines.extend(f"{field}: {header}" for field, header in sorted(mapped.items()))
            else:
                lines.append("No saved column mapping is available.")
            lines.append(f"Home-corners column recognised: {'Yes' if 'home_corners' in mapped else 'No'}")
            lines.append(f"Away-corners column recognised: {'Yes' if 'away_corners' in mapped else 'No'}")
        else:
            lines.extend([
                "ORIGINAL CSV HEADERS",
                "Not recorded for this older import. The app can show fields retained in the database,",
                "but the exact original header row was not saved at the time of import.",
                "",
                "STATISTIC FIELDS FOUND IN STORED MATCHES",
                ", ".join(record.get("observed_fields") or []) or "No statistic fields were retained.",
                f"Home-corners values found: {'Yes' if 'home_corners' in (record.get('observed_fields') or []) else 'No'}",
                f"Away-corners values found: {'Yes' if 'away_corners' in (record.get('observed_fields') or []) else 'No'}",
            ])
        if hasattr(self, "library_detail_panel"):
            self.library_detail_panel.setText("CSV IMPORT DETAILS\n" + "\n".join(lines))

    def clear_csv_imports(self):
        answer = QMessageBox.question(
            self, "Clear CSV-imported history",
            "This will permanently remove all matches imported from CSV files and the CSV import history. "
            "API-Football records and API sync history will be preserved. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            result = self.historical_db.clear_csv_imports()
            self.refresh_data_library()
            summary = (
                f"Removed {result['matches_removed']:,} CSV match(es) and "
                f"{result['imports_removed']:,} CSV import-history record(s). "
                "API-Football records were preserved."
            )
            self.library_status.setText(summary)
            QMessageBox.information(self, "CSV history cleared", summary)
        except Exception as exc:
            QMessageBox.critical(self, "Could not clear CSV history", str(exc))

    def import_synced_openfootball_data(self):
        """Load the repository's bundled 2022+ public-domain CSV archive."""
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        folder = base / "Data" / "OpenFootball_2022_2026"
        if not folder.exists():
            source_folder = Path(__file__).resolve().parent / "Data" / "OpenFootball_2022_2026"
            if source_folder.exists():
                folder = source_folder
        if not folder.exists():
            QMessageBox.information(
                self, "Synced dataset not found",
                "The optional bundled OpenFootball archive is not present in this app build. "
                "Pull the latest GitHub changes and download the latest Windows build."
            )
            return

        self.csv_folder_path = str(folder)
        self.library_status.setText("Checking the optional bundled OpenFootball historical archive...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            previews, errors = scan_csv_folder(folder)
        except Exception as exc:
            QMessageBox.warning(self, "Synced dataset scan", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.csv_folder_preview.setRowCount(len(previews))
        for row_index, item in enumerate(previews):
            file_item = QTableWidgetItem(item["file_name"])
            file_item.setData(Qt.ItemDataRole.UserRole, item["path"])
            file_item.setFlags(file_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            values = [
                file_item, QTableWidgetItem(item["competition"]),
                QTableWidgetItem(item["country"]),
                QTableWidgetItem(str(item["season"])), QTableWidgetItem(str(item["rows"])),
                QTableWidgetItem(f"{item['date_from']} to {item['date_to']}"),
                QTableWidgetItem("Ready for review"),
            ]
            for column, cell in enumerate(values):
                if column not in (1, 2, 3):
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.csv_folder_preview.setItem(row_index, column, cell)

        self.bulk_import_csv_button.setEnabled(bool(previews))
        summary = f"Synced archive found: {len(previews)} CSV file(s) ready for import."
        if errors:
            summary += " Some files could not be read: " + " | ".join(errors[:5])
        self.library_status.setText(summary)
        if not previews:
            QMessageBox.information(self, "Synced dataset", summary)
            return
        self.import_reviewed_csv_files()

    def _queue_csv_paths(self, paths, source_label):
        """Append inspected CSV files to the review queue without discarding earlier batches."""
        existing_paths = set()
        used_names = set()
        for row in range(self.csv_folder_preview.rowCount()):
            file_item = self.csv_folder_preview.item(row, 0)
            if file_item:
                existing_paths.add(str(Path(file_item.data(Qt.ItemDataRole.UserRole)).resolve()))
                used_names.add(file_item.text().casefold())
        for record in self.csv_importer.history(limit=10000):
            used_names.add(str(record.get("file_name") or "").casefold())

        added = errors = 0
        for raw_path in sorted({str(Path(p).resolve()) for p in paths}):
            if raw_path in existing_paths:
                continue
            path = Path(raw_path)
            if not path.is_file() or path.suffix.casefold() != ".csv":
                continue
            try:
                preview = inspect_csv_file(path)
                base_name = path.name
                candidate = base_name
                stem, suffix = path.stem, path.suffix
                number = 2
                while candidate.casefold() in used_names:
                    candidate = f"{stem} ({number}){suffix}"
                    number += 1
                used_names.add(candidate.casefold())
                preview["display_name"] = candidate
                preview["source_location"] = str(path.parent)
                self._append_csv_preview(preview)
                existing_paths.add(raw_path)
                added += 1
            except (OSError, ValueError, csv.Error) as exc:
                errors += 1
                self.library_status.setText(f"Could not inspect {path.name}: {exc}")

        queued = self.csv_folder_preview.rowCount()
        self.bulk_import_csv_button.setEnabled(queued > 0)
        self.library_status.setText(
            f"{source_label}: added {added} file(s); {queued} file(s) currently queued."
            + (f" {errors} file(s) could not be inspected." if errors else "")
        )
        if errors:
            QMessageBox.warning(
                self, "Some CSV files could not be inspected",
                f"{errors} file(s) could not be read. The other files remain in the queue."
            )

    def _append_csv_preview(self, item):
        row_index = self.csv_folder_preview.rowCount()
        self.csv_folder_preview.insertRow(row_index)
        display_name = item.get("display_name") or item["file_name"]
        location = item.get("source_location") or str(Path(item["path"]).parent)
        file_item = QTableWidgetItem(display_name)
        file_item.setToolTip(str(Path(item["path"])))
        file_item.setData(Qt.ItemDataRole.UserRole, item["path"])
        file_item.setData(Qt.ItemDataRole.UserRole + 1, display_name)
        file_item.setFlags(file_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        values = [
            file_item, QTableWidgetItem(item["competition"]),
            QTableWidgetItem(item["country"]),
            QTableWidgetItem(str(item["season"])), QTableWidgetItem(str(item["rows"])),
            QTableWidgetItem(f"{item['date_from']} to {item['date_to']}"),
            QTableWidgetItem("Ready for review"),
        ]
        for column, cell in enumerate(values):
            if column not in (1, 2, 3):
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if column == 0:
                cell.setToolTip(f"{display_name}\n{location}")
            self.csv_folder_preview.setItem(row_index, column, cell)

    def add_historical_csv_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select one or more historical CSV files", "",
            "CSV files (*.csv);;All files (*)"
        )
        if not paths:
            return
        self._queue_csv_paths(paths, "CSV file selection complete")

    def scan_historical_csv_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select a folder; all nested subfolders will also be scanned", ""
        )
        if not folder:
            return
        self.csv_folder_path = folder
        paths = sorted(Path(folder).rglob("*.csv"))
        self._queue_csv_paths(paths, "Recursive folder scan complete")

    def clear_csv_import_queue(self):
        if self.csv_folder_preview.rowCount():
            answer = QMessageBox.question(
                self, "Clear import queue",
                "Remove all files from the current review queue? Already imported database records will not be changed.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.csv_folder_preview.setRowCount(0)
        self.bulk_import_csv_button.setEnabled(False)
        self.library_status.setText("Import queue cleared. Your historical database is unchanged.")

    def import_reviewed_csv_files(self):
        count = self.csv_folder_preview.rowCount()
        if not count:
            return
        answer = QMessageBox.question(
            self, "Confirm bulk CSV import",
            f"Import the {count} reviewed CSV file(s) into your local historical database? "
            "Existing API-Football fixture records are preserved; CSV records use separate stable IDs.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.bulk_import_csv_button.setEnabled(False)
        self.scan_csv_folder_button.setEnabled(False)
        self.add_csv_files_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        succeeded = failed = stored = skipped = duplicates = 0
        errors = []
        try:
            for row_index in range(count):
                file_item = self.csv_folder_preview.item(row_index, 0)
                path = file_item.data(Qt.ItemDataRole.UserRole)
                name = file_item.data(Qt.ItemDataRole.UserRole + 1) or file_item.text()
                status_item = self.csv_folder_preview.item(row_index, 6)
                if status_item and status_item.text().startswith("Imported"):
                    continue
                competition_name = self.csv_folder_preview.item(row_index, 1).text().strip()
                country = self.csv_folder_preview.item(row_index, 2).text().strip()
                season_text = self.csv_folder_preview.item(row_index, 3).text().strip().upper()
                if not competition_name:
                    self.csv_folder_preview.item(row_index, 6).setText("Skipped: missing competition")
                    failed += 1
                    continue
                try:
                    if season_text in ("CHECK", ""):
                        raise ValueError("Enter the correct season in the preview table before importing this file.")
                    fallback_season = 2021 if season_text == "AUTO" else _season_start(season_text, 2021)
                    competition = {
                        "name": competition_name, "country": country,
                        "league_id": _stable_id(f"csv-league|{country.casefold()}|{competition_name.casefold()}"),
                    }
                    self.csv_folder_preview.item(row_index, 6).setText("Importing...")
                    self.library_status.setText(f"Importing {name} ({row_index + 1}/{count})...")
                    QApplication.processEvents()
                    result = self.csv_importer.import_file(
                        path, competition, fallback_season, source_file_name=name
                    )
                    succeeded += 1
                    stored += result["stored"]
                    skipped += result["skipped"]
                    duplicates += result.get("duplicate_rows", 0)
                    seasons = ", ".join(map(str, result.get("seasons", [result["season"]])))
                    self.csv_folder_preview.item(row_index, 6).setText(
                        f"Imported {result['stored']:,} • seasons {seasons}"
                    )
                except Exception as exc:
                    failed += 1
                    errors.append(f"{name}: {exc}")
                    self.csv_folder_preview.item(row_index, 6).setText("Failed")
                QApplication.processEvents()
        finally:
            QApplication.restoreOverrideCursor()
            self.scan_csv_folder_button.setEnabled(True)
            self.add_csv_files_button.setEnabled(True)
            self.bulk_import_csv_button.setEnabled(self.csv_folder_preview.rowCount() > 0)
        self.refresh_data_library()
        summary = (
            f"Bulk import finished. Files imported: {succeeded}; failed: {failed}; "
            f"match rows stored: {stored:,}; existing matches not duplicated: {duplicates:,}; "
            f"invalid/incomplete rows skipped: {skipped:,}."
        )
        if errors:
            summary += "\n" + "\n".join(errors[:8])
        self.library_status.setText(summary)
        QMessageBox.information(self, "Bulk CSV import complete", summary)

    def import_historical_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select historical football CSV", "", "CSV files (*.csv);;All files (*)"
        )
        if not path:
            return
        season, accepted = QInputDialog.getInt(
            self, "Dataset season",
            "Which season does this CSV contain? Enter the season start year (e.g. 2024 for 2024/25).",
            self.library_season_from.value(), 2000, 2035
        )
        if not accepted:
            return
        competition = next(
            item for item in MAJOR_COMPETITIONS
            if item["league_id"] == self.library_competition.currentData()
        )
        self.import_csv_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = self.csv_importer.import_file(path, competition, season)
        except (ValueError, OSError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "CSV import", str(exc))
            self.library_status.setText(f"CSV import failed: {exc}")
            return
        except Exception as exc:
            QMessageBox.warning(self, "CSV import", f"Unexpected import error: {exc}")
            self.library_status.setText("CSV import failed.")
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.import_csv_button.setEnabled(True)
        self.refresh_data_library()
        message = (
            f"CSV import complete: {result['stored']:,} matches stored for "
            f"{result['competition']} {result['season']}. Skipped rows: {result['skipped']}. "
            "Re-importing matching fixtures updates them without creating duplicates."
        )
        if result["errors"]:
            message += "\n" + "\n".join(result["errors"][:5])
        self.library_status.setText(message)
        QMessageBox.information(self, "CSV import complete", message)

    def sync_selected_competition(self):
        selected_id = self.library_competition.currentData()
        competition = next(item for item in MAJOR_COMPETITIONS if item["league_id"] == selected_id)
        start, end = self.library_season_from.value(), self.library_season_to.value()
        if start > end:
            QMessageBox.warning(self, "Season range", "The starting season must not be later than the ending season.")
            return
        self.run_historical_sync([competition], range(start, end + 1))

    def sync_all_major_competitions(self):
        start, end = self.library_season_from.value(), self.library_season_to.value()
        if start > end:
            QMessageBox.warning(self, "Season range", "The starting season must not be later than the ending season.")
            return
        request_count = len(MAJOR_COMPETITIONS) * (end - start + 1)
        answer = QMessageBox.question(
            self, "Confirm historical import",
            f"This may make up to {request_count} API requests. Your plan may reject some seasons. Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.run_historical_sync(MAJOR_COMPETITIONS, range(start, end + 1))

    def run_historical_sync(self, competitions, seasons):
        key = self.get_api_key()
        if not key:
            QMessageBox.information(self, "API key needed", "Set your API-Football key before importing seasons.")
            return
        jobs = [(competition, season) for competition in competitions for season in seasons]
        succeeded = failed = imported = 0
        errors = []
        self.import_competition_button.setEnabled(False)
        self.import_all_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for index, (competition, season) in enumerate(jobs, start=1):
                self.library_status.setText(
                    f"Importing {competition['name']} — {season} ({index}/{len(jobs)}). "
                    "Each successful season is saved immediately."
                )
                QApplication.processEvents()
                try:
                    fixtures = fetch_fixtures(
                        api_key=key, league=competition["league_id"], season=season
                    )
                    saved = self.historical_db.upsert_fixtures(
                        fixtures, league_id=competition["league_id"], season=season
                    )
                    completed = sum(
                        1 for item in fixtures
                        if ((item.get("fixture") or {}).get("status") or {}).get("short") in {"FT", "AET", "PEN"}
                    )
                    self.historical_db.record_sync(competition, season, saved, completed)
                    succeeded += 1
                    imported += saved
                except ApiFootballError as exc:
                    message = str(exc)
                    self.historical_db.record_sync(
                        competition, season, 0, 0, status="failed", error=message
                    )
                    failed += 1
                    errors.append(f"{competition['name']} {season}: {message}")
                    lowered = message.lower()
                    if any(term in lowered for term in ("limit", "quota", "too many requests")):
                        errors.append("Provider quota limit detected; remaining import jobs were stopped.")
                        break
                except Exception as exc:
                    message = f"Unexpected import error: {exc.__class__.__name__}"
                    self.historical_db.record_sync(
                        competition, season, 0, 0, status="failed", error=message
                    )
                    failed += 1
                    errors.append(f"{competition['name']} {season}: {message}")
                self.refresh_data_library()
                self.update_api_status()
        finally:
            QApplication.restoreOverrideCursor()
            self.import_competition_button.setEnabled(True)
            self.import_all_button.setEnabled(True)
        self.refresh_data_library()
        self.update_api_status()
        summary = (
            f"Import finished. Successful competition-seasons: {succeeded}; failed: {failed}; "
            f"match records added or updated: {imported:,}."
        )
        self.library_status.setText(summary + (("\n" + "\n".join(errors[:8])) if errors else ""))
        QMessageBox.information(self, "Historical import", self.library_status.text())

    def dashboard(self):
        page = QWidget(); box = QVBoxLayout(page)
        intro = QLabel("Your football forecasting workspace")
        intro.setStyleSheet("font-size:19px;font-weight:700;color:#EAF2FF")
        box.addWidget(intro)
        subtitle = QLabel("A live snapshot of fixtures, saved analysis and verified prediction performance.")
        subtitle.setStyleSheet("color:#94A9C7")
        box.addWidget(subtitle)

        grid = QGridLayout()
        self.fixtures_card = Card("LOADED FIXTURES", "0", "Load a date in Live Fixtures")
        self.saved_card = Card("REAL PREDICTIONS", "0", "Saved from provider fixtures")
        self.pending_card = Card("PENDING RESULTS", "0", "Awaiting verified final scores")
        self.api_card = Card("MARKET ACCURACY", "—", "Based on settled real predictions")
        for col, card in enumerate((self.fixtures_card, self.saved_card, self.pending_card, self.api_card)):
            grid.addWidget(card, 0, col)
        box.addLayout(grid)

        recent_heading = QLabel("RECENT PREDICTIONS")
        recent_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(recent_heading)
        self.dashboard_recent_table = QTableWidget(0, 5)
        self.dashboard_recent_table.setHorizontalHeaderLabels(
            ["Saved (UTC)", "Competition", "Match", "Expected goals", "Status"]
        )
        self.dashboard_recent_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.dashboard_recent_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.dashboard_recent_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.dashboard_recent_table.horizontalHeader().setStretchLastSection(True)
        self.dashboard_recent_table.setMaximumHeight(245)
        enable_table_copy(self.dashboard_recent_table)
        box.addWidget(self.dashboard_recent_table)

        quick_heading = QLabel("QUICK ACCESS")
        quick_heading.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF;margin-top:8px")
        box.addWidget(quick_heading)
        actions = QHBoxLayout()
        for label, index in (("Load Fixtures", 1), ("Analyze Fixtures", 1),
                             ("Prediction History", 3), ("Performance Lab", 4)):
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, tab=index: self.tabs.setCurrentIndex(tab))
            actions.addWidget(button)
        box.addLayout(actions)
        box.addStretch()
        return page

    def refresh_dashboard(self):
        if not hasattr(self, "dashboard_recent_table"):
            return
        records = self.store.performance_records()
        pending = sum(1 for record in records if record[1] == "pending")
        summary = summarize_performance(records)
        self.fixtures_card.value_label.setText(str(len(getattr(self, "live_fixtures", []))))
        self.saved_card.value_label.setText(str(len(records)))
        self.pending_card.value_label.setText(str(pending))
        accuracy = summary["accuracy"]
        self.api_card.value_label.setText(f"{accuracy:.1%}" if accuracy is not None else "—")
        self.api_card.note_label.setText("Correct graded markets / all graded markets")

        rows = self.store.history()[:6]
        table = self.dashboard_recent_table
        table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            saved = row[0].replace("T", " ")[:16]
            match = f"{row[2]} vs {row[3]}"
            expected = f"{row[4]:.2f} - {row[5]:.2f}"
            status = row[6].replace("_", " ").title()
            values = (saved, row[1], match, expected, status)
            for col, value in enumerate(values):
                table.setItem(row_index, col, QTableWidgetItem(str(value)))

    def live_fixtures_page(self):
        page = QWidget(); box = QVBoxLayout(page)
        intro = QLabel("Browse provider fixtures, narrow the list and open a match for analysis. Your API key remains in Windows Credential Manager.")
        intro.setWordWrap(True); box.addWidget(intro)

        controls = QHBoxLayout()
        self.key_button = QPushButton("Set / Replace API Key")
        self.key_button.clicked.connect(self.set_api_key)
        controls.addWidget(self.key_button)
        controls.addWidget(QLabel("Fixture date:"))
        self.fixture_date = QDateEdit(QDate.currentDate())
        self.fixture_date.setCalendarPopup(True)
        self.fixture_date.setDisplayFormat("yyyy-MM-dd")
        self.fixture_date.dateChanged.connect(self.restore_cached_fixtures)
        controls.addWidget(self.fixture_date)
        self.load_fixtures_button = QPushButton("Load / Use Cached")
        self.load_fixtures_button.setToolTip("Load saved fixtures for this date; fetch only if no local copy exists.")
        self.load_fixtures_button.clicked.connect(self.load_live_fixtures)
        controls.addWidget(self.load_fixtures_button)
        self.refresh_fixtures_button = QPushButton("Refresh from API")
        self.refresh_fixtures_button.setToolTip("Make a new API-Football request and replace the local cache.")
        self.refresh_fixtures_button.clicked.connect(lambda: self.load_live_fixtures(force_refresh=True))
        controls.addWidget(self.refresh_fixtures_button)
        self.demo_fixtures_button = QPushButton("Load Demo Fixtures")
        self.demo_fixtures_button.clicked.connect(self.load_demo_fixtures)
        controls.addWidget(self.demo_fixtures_button)
        self.intelligence_button = QPushButton("Load Match Intelligence")
        self.intelligence_button.setToolTip(
            "Fetch and cache injuries, lineups, venue weather and historical corner statistics for the selected fixture."
        )
        self.intelligence_button.clicked.connect(self.load_selected_match_intelligence)
        controls.addWidget(self.intelligence_button)
        self.analyze_fixture_button = QPushButton("Analyze Selected Match")
        self.analyze_fixture_button.clicked.connect(self.analyze_selected_fixture)
        controls.addWidget(self.analyze_fixture_button)
        controls.addStretch()
        box.addLayout(controls)

        filters = QHBoxLayout()
        self.fixture_search = QLineEdit()
        self.fixture_search.setPlaceholderText("Search team, competition or country…")
        self.fixture_search.textChanged.connect(self.apply_fixture_filters)
        filters.addWidget(self.fixture_search, 2)
        self.fixture_league_filter = QComboBox()
        self.fixture_league_filter.addItem("All competitions")
        self.fixture_league_filter.currentTextChanged.connect(self.apply_fixture_filters)
        filters.addWidget(self.fixture_league_filter, 1)
        self.fixture_status_filter = QComboBox()
        self.fixture_status_filter.addItems(["All statuses", "Scheduled", "Live", "Finished"])
        self.fixture_status_filter.currentTextChanged.connect(self.apply_fixture_filters)
        filters.addWidget(self.fixture_status_filter, 1)
        filters.addWidget(QLabel("Recent form:"))
        self.recent_form_limit = QComboBox()
        self.recent_form_limit.addItem("Last 5 matches", 5)
        self.recent_form_limit.addItem("Last 10 matches", 10)
        self.recent_form_limit.setToolTip("Use the latest completed matches strictly before the selected fixture kickoff.")
        filters.addWidget(self.recent_form_limit)
        clear_filters = QPushButton("Clear filters")
        clear_filters.clicked.connect(self.clear_fixture_filters)
        filters.addWidget(clear_filters)
        box.addLayout(filters)

        self.fixture_summary = QLabel("No fixtures loaded yet.")
        self.fixture_summary.setStyleSheet("color:#94A9C7;font-weight:600;padding:4px 1px")
        box.addWidget(self.fixture_summary)
        self.api_message = QLabel("Fixtures can be loaded from your local cache, demo data, or API-Football.")
        self.api_message.setWordWrap(True)
        box.addWidget(self.api_message)
        self.api_usage_label = QLabel("")
        self.api_usage_label.setWordWrap(True)
        self.api_usage_label.setStyleSheet("color:#94A9C7;font-size:11px;padding:2px")
        box.addWidget(self.api_usage_label)

        self.live_fixtures = []
        self.visible_fixtures = []
        self.fixture_data_mode = "none"
        self.live_table = QTableWidget(0, 7)
        self.live_table.setHorizontalHeaderLabels([
            "Kick-off (provider time)", "Competition", "Home team", "Away team",
            "Venue", "Status", "Prediction"
        ])
        self.live_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.live_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.live_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.live_table.setAlternatingRowColors(True)
        self.live_table.setSortingEnabled(False)
        self.live_table.verticalHeader().setVisible(False)
        self.live_table.horizontalHeader().setStretchLastSection(True)
        self.live_table.itemSelectionChanged.connect(self.update_fixture_details)
        enable_table_copy(self.live_table)
        # Resizable work area: drag the dividers to give any section more room.
        self.live_content_splitter = QSplitter(Qt.Orientation.Vertical)
        self.live_content_splitter.setChildrenCollapsible(True)
        self.live_content_splitter.setHandleWidth(8)
        self.live_content_splitter.setStyleSheet(
            "QSplitter::handle{background:#26364D;margin:2px 0;border-radius:3px;}"
            "QSplitter::handle:hover{background:#168BFF;}"
        )

        self.live_table.setMinimumHeight(120)
        self.live_content_splitter.addWidget(self.live_table)

        details_panel = QWidget()
        details_layout = QVBoxLayout(details_panel)
        details_layout.setContentsMargins(0, 4, 0, 4)
        details_heading = QLabel("SELECTED FIXTURE DETAILS")
        details_heading.setStyleSheet("font-size:13px;font-weight:800;color:#168BFF")
        details_layout.addWidget(details_heading)
        self.fixture_details = QLabel("Select a fixture to see its details.")
        self.fixture_details.setWordWrap(True)
        self.fixture_details.setMinimumHeight(48)
        self.fixture_details.setStyleSheet(
            "background:#111D30;border:1px solid #26364D;border-radius:8px;"
            "padding:10px;color:#D7E3F5"
        )
        details_layout.addWidget(self.fixture_details)
        self.live_content_splitter.addWidget(details_panel)

        intelligence_panel = QWidget()
        intelligence_layout = QVBoxLayout(intelligence_panel)
        intelligence_layout.setContentsMargins(0, 4, 0, 4)
        intelligence_heading = QLabel("MATCH INTELLIGENCE")
        intelligence_heading.setStyleSheet("font-size:13px;font-weight:800;color:#168BFF")
        intelligence_layout.addWidget(intelligence_heading)
        self.match_intelligence_scroll = QScrollArea()
        self.match_intelligence_scroll.setWidgetResizable(True)
        self.match_intelligence_scroll.setMinimumHeight(80)
        self.match_intelligence_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.match_intelligence_content = QWidget()
        self.match_intelligence_layout = QVBoxLayout(self.match_intelligence_content)
        self.match_intelligence_layout.setContentsMargins(8, 8, 8, 8)
        self.match_intelligence_layout.setSpacing(8)
        self.match_intelligence_scroll.setWidget(self.match_intelligence_content)
        intelligence_layout.addWidget(self.match_intelligence_scroll)
        self.live_content_splitter.addWidget(intelligence_panel)

        # Automatic scanner is an inline, expandable work area rather than a pop-up.
        self.scanner_panel = QWidget()
        scanner_layout = QVBoxLayout(self.scanner_panel)
        scanner_layout.setContentsMargins(4, 4, 4, 4)
        scanner_title_row = QHBoxLayout()
        scanner_heading = QLabel("AUTOMATIC MATCH SCANNER — DOUBLE CHANCE FIRST")
        scanner_heading.setStyleSheet("font-size:13px;font-weight:800;color:#168BFF")
        scanner_title_row.addWidget(scanner_heading)
        scanner_title_row.addStretch()
        self.scan_all_button = QPushButton("Scan All Fixtures")
        self.scan_all_button.setToolTip("Analyse every visible fixture using local historical data and rank its markets below.")
        self.scan_all_button.clicked.connect(self.scan_all_fixtures)
        scanner_title_row.addWidget(self.scan_all_button)
        self.stop_scan_button = QPushButton("Stop Scan")
        self.stop_scan_button.setEnabled(False)
        self.stop_scan_button.setToolTip("Stop after the current fixture finishes; completed fixture results will be kept.")
        self.stop_scan_button.clicked.connect(self.stop_scanner)
        scanner_title_row.addWidget(self.stop_scan_button)
        scanner_layout.addLayout(scanner_title_row)
        self.scanner_summary = QLabel("Load real fixtures, then scan. Double Chance (1X, X2 and 12) is the default view; all other markets remain available in separate categories.")
        self.scanner_summary.setWordWrap(True)
        self.scanner_summary.setStyleSheet("color:#AFC3DF;padding:4px;background:#111D30;border:1px solid #26364D;border-radius:6px")
        scanner_layout.addWidget(self.scanner_summary)
        scanner_filters = QHBoxLayout()
        scanner_filters.addWidget(QLabel("Scan mode:"))
        self.scanner_mode = QComboBox()
        self.scanner_mode.addItem("Intelligent Scan — local scan + deep top 20", "intelligent")
        self.scanner_mode.addItem("Fast Scan Only — local history", "fast")
        self.scanner_mode.addItem("Deep Scan All — every fixture", "deep_all")
        self.scanner_mode.setToolTip("Intelligent mode scans all fixtures locally, then enriches only the best shortlist.")
        scanner_filters.addWidget(self.scanner_mode, 2)
        scanner_filters.addWidget(QLabel("Deep shortlist:"))
        self.scanner_shortlist = QComboBox()
        for shortlist_count in (5, 10, 15, 20):
            self.scanner_shortlist.addItem(f"{shortlist_count} fixtures", shortlist_count)
        self.scanner_shortlist.setCurrentIndex(3)
        scanner_filters.addWidget(self.scanner_shortlist)
        scanner_filters.addWidget(QLabel("Market category:"))
        self.scanner_category = QComboBox()
        self.scanner_category.addItem("Scan results will appear here")
        self.scanner_category.currentTextChanged.connect(self.render_scanner_category)
        scanner_filters.addWidget(self.scanner_category, 1)
        scanner_layout.addLayout(scanner_filters)
        self.scanner_table = QTableWidget(0, 6)
        self.scanner_table.setHorizontalHeaderLabels(["Rank", "Fixture", "Selection", "Probability", "Historical reliability", "Notes / coverage"])
        self.scanner_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.scanner_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.scanner_table.setAlternatingRowColors(True)
        self.scanner_table.verticalHeader().setVisible(False)
        self.scanner_table.setMinimumHeight(170)
        self.scanner_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scanner_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scanner_table.horizontalHeader().setStretchLastSection(True)
        enable_table_copy(self.scanner_table)
        scanner_layout.addWidget(self.scanner_table, 1)
        self.live_content_splitter.addWidget(self.scanner_panel)

        self.live_content_splitter.setStretchFactor(0, 4)
        self.live_content_splitter.setStretchFactor(1, 1)
        self.live_content_splitter.setStretchFactor(2, 1)
        self.live_content_splitter.setStretchFactor(3, 3)
        self.live_content_splitter.setSizes([330, 95, 115, 280])
        self.scanner_results = {}
        self._scanner_cancel_requested = False
        self._scanner_worker = None
        self._scanner_running = False
        box.addWidget(self.live_content_splitter, 1)
        self.set_match_intelligence_sections({
            "Injuries & suspensions": ["Not loaded"],
            "Expected lineups": ["Not loaded"],
            "Referee": ["Not supplied"],
            "Weather": ["Not loaded"],
            "Corner data": ["Not loaded"],
        })
        return page

    def stop_scanner(self):
        """Request cooperative cancellation from the background scanner."""
        worker = getattr(self, "_scanner_worker", None)
        if not getattr(self, "_scanner_running", False) or worker is None:
            return
        self._scanner_cancel_requested = True
        worker.request_stop()
        self.stop_scan_button.setEnabled(False)
        self.stop_scan_button.setText("Stopping…")
        self.scanner_summary.setText(
            "STOP REQUESTED — the worker will finish its current safe checkpoint and keep completed results…"
        )

    def scan_all_fixtures(self):
        """Run local-first scanning and optional shortlist enrichment off the GUI thread."""
        if getattr(self, "_scanner_running", False):
            return
        if self.fixture_data_mode == "demo":
            self.scanner_summary.setText(
                "Demo fixtures are illustrative and are not scanned. Load real provider fixtures first."
            )
            return
        # Scan every loaded scheduled fixture, independent of the table's search,
        # competition and status filters. UI filters must never hide scan candidates.
        fixtures = filter_fixtures(self.live_fixtures, status="Scheduled")
        if not fixtures:
            self.scanner_summary.setText("No scheduled fixtures are available in the loaded fixture set.")
            return

        mode = self.scanner_mode.currentData() if hasattr(self, "scanner_mode") else "intelligent"
        shortlist_size = self.scanner_shortlist.currentData() if hasattr(self, "scanner_shortlist") else 20
        try:
            training_records = self.store.training_records()
            calibration_profile = self.store.get_provider_cache("live_calibration_profile")
            api_key = self.get_api_key()
        except Exception as exc:
            self.scanner_summary.setText(f"Could not prepare scanner inputs: {exc}")
            return

        self._scanner_running = True
        self._scanner_cancel_requested = False
        self.scan_all_button.setEnabled(False)
        self.scanner_mode.setEnabled(False)
        self.scanner_shortlist.setEnabled(False)
        self.stop_scan_button.setEnabled(True)
        self.stop_scan_button.setText("Stop Scan")
        self.scanner_results = {}
        self.scanner_summary.setText(
            f"Starting a full scan of all {len(fixtures)} loaded scheduled fixtures in the background. "
            "Stage 1 uses local history; Stage 2 enriches the selected shortlist."
        )
        self._scanner_worker = IntelligentScannerWorker(
            fixtures=fixtures,
            database_path=self.historical_db.path,
            training_records=training_records,
            calibration_profile=calibration_profile,
            api_key=api_key,
            mode=mode,
            shortlist_size=int(shortlist_size or 20),
            history_limit=int(self.recent_form_limit.currentData() or 5),
        )
        self._scanner_worker.progress.connect(self._on_scanner_progress)
        self._scanner_worker.completed.connect(self._on_scanner_completed)
        self._scanner_worker.failed.connect(self._on_scanner_failed)
        self._scanner_worker.finished.connect(self._on_scanner_thread_finished)
        self._scanner_worker.start()

    def _scanner_candidates_from_results(self, results):
        candidates = []
        for result in results or []:
            fixture = result.get("fixture") or {}
            deep_status = result.get("deep_status")
            for candidate in result.get("candidates") or []:
                entry = dict(candidate)
                entry["fixture"] = fixture
                history_note = (
                    f"Local history: {result.get('home_history', 0)} / "
                    f"{result.get('away_history', 0)} recent matches."
                )
                details = [history_note]
                if deep_status:
                    details.append("Deep analysis: " + str(deep_status))
                if entry.get("note"):
                    details.append(str(entry["note"]))
                entry["note"] = " ".join(details)
                candidates.append(entry)
        return candidates

    def _publish_intelligent_scan_results(self, results, status, skipped=None, phase=None):
        candidates = self._scanner_candidates_from_results(results)
        self.scanner_results = rank_market_categories(candidates)
        self.scanner_category.blockSignals(True)
        self.scanner_category.clear()
        categories = sorted(self.scanner_results)
        for priority in ("Double Chance", "TOP PICKS — VALIDATED", "ALL MARKET OPPORTUNITIES"):
            if priority in categories:
                categories.remove(priority)
                categories.insert(0, priority)
        for category in categories:
            self.scanner_category.addItem(category)
        if self.scanner_category.findText("Double Chance") >= 0:
            self.scanner_category.setCurrentIndex(self.scanner_category.findText("Double Chance"))
        self.scanner_category.blockSignals(False)
        self.render_scanner_category(self.scanner_category.currentText())
        self.live_content_splitter.setSizes([260, 75, 90, 390])
        top_count = len(self.scanner_results.get("TOP PICKS — VALIDATED", []))
        deep_count = sum(1 for item in (results or []) if item.get("deep_status"))
        skipped_count = len(skipped or [])
        phase_text = f" • {phase}" if phase else ""
        self.scanner_summary.setText(
            f"{status}{phase_text} • {len(results or [])} fixtures with usable local history • "
            f"{len(candidates):,} market selections • {skipped_count} skipped • "
            f"{deep_count} deep analyses completed • {top_count} validated Top Picks."
        )
        self.scanner_summary.setToolTip("\\n".join(skipped or []) if skipped else
            "Completed fixture results are retained in this session.")
        self.api_message.setText(
            f"{status}: local historical scan completed. Deep enrichment attempted for "
            f"{deep_count} shortlisted fixtures; unavailable provider fields remain explicitly marked."
        )

    def _on_scanner_progress(self, payload):
        if not isinstance(payload, dict):
            return
        phase = payload.get("phase", "SCANNING")
        if phase == "FAST LOCAL SCAN":
            results = payload.get("stage_one") or []
            self._publish_intelligent_scan_results(
                results, "SCANNING LOCAL HISTORY",
                phase=f"{payload.get('completed', 0)}/{payload.get('total', 0)} "
                      f"— {payload.get('fixture', '')}"
            )
        else:
            results = payload.get("enriched") or payload.get("stage_one") or []
            self._publish_intelligent_scan_results(
                results, "DEEP ANALYSIS IN PROGRESS",
                phase=f"{payload.get('completed', 0)}/{payload.get('total', 0)} "
                      f"— {payload.get('fixture', '')}"
            )

    def _on_scanner_completed(self, payload):
        results = payload.get("final_results") or []
        skipped = payload.get("skipped") or []
        status = "SCAN STOPPED — PARTIAL RESULTS" if payload.get("stopped") else "SCAN COMPLETE"
        self._publish_intelligent_scan_results(results, status, skipped=skipped)
        capture = self.prediction_tracker.capture_scan(results)
        if hasattr(self, "tracker_table"):
            self.refresh_prediction_tracker()
        elapsed = float(payload.get("elapsed") or 0)
        self.scanner_summary.setText(
            self.scanner_summary.text()
            + f" • Total time: {elapsed:.1f}s • Deep shortlist: {payload.get('deep_count', 0)}"
        )
        self.api_message.setText(
            f"{status}: {len(results)} fixtures retained; {len(skipped)} skipped; "
            f"{payload.get('deep_count', 0)} deep analyses attempted. "
            "Missing injuries, lineups, referee or weather data is not treated as confirmation of availability."
        )

    def _on_scanner_failed(self, message):
        self.scanner_summary.setText(f"SCANNER ERROR — {message}")
        self.api_message.setText("The background scan stopped because of an error. Previously displayed results remain available.")

    def _on_scanner_thread_finished(self):
        self._scanner_running = False
        self._scanner_cancel_requested = False
        self.scan_all_button.setEnabled(True)
        self.scanner_mode.setEnabled(True)
        self.scanner_shortlist.setEnabled(True)
        self.stop_scan_button.setEnabled(False)
        self.stop_scan_button.setText("Stop Scan")
        self._scanner_worker = None

    def render_scanner_category(self, category):
        if not hasattr(self, "scanner_table"):
            return
        rows = self.scanner_results.get(category, []) if category else []
        self.scanner_table.clearSpans()
        if category == "TOP PICKS — VALIDATED" and not rows:
            self.scanner_table.setRowCount(1)
            self.scanner_table.setItem(
                0, 0,
                QTableWidgetItem(
                    "No validated picks yet. This shortlist requires a current calibration profile, "
                    "at least 30 historical observations in the relevant confidence range, and probability of 60% or higher."
                ),
            )
            self.scanner_table.setSpan(0, 0, 1, self.scanner_table.columnCount())
            return
        self.scanner_table.setRowCount(len(rows))
        for row, item in enumerate(rows):
            fixture = item.get("fixture") or {}
            values = [
                item.get("rank", row + 1),
                "{} vs {} • {}".format(fixture.get("home_team", ""), fixture.get("away_team", ""), fixture.get("competition", "")),
                item.get("selection", ""),
                "{:.1%}".format(item.get("probability", 0.0)),
                item.get("reliability", "NOT CALIBRATED"),
                item.get("note", ""),
            ]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                self.scanner_table.setItem(row, column, cell)
        self.scanner_table.resizeColumnsToContents()
        self.scanner_table.setColumnWidth(1, 250)
        self.scanner_table.setColumnWidth(5, 300)

    def set_match_intelligence_sections(self, sections):
        """Render match intelligence as independently headed, scrollable lists."""
        if not hasattr(self, "match_intelligence_layout"):
            return
        while self.match_intelligence_layout.count():
            item = self.match_intelligence_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        for heading, values in sections.items():
            title = QLabel(str(heading).upper())
            title.setStyleSheet("font-weight:800;color:#168BFF;border:0;padding-top:3px")
            self.match_intelligence_layout.addWidget(title)
            entries = values if isinstance(values, (list, tuple)) else [values]
            if not entries:
                entries = ["No information supplied"]
            for value in entries:
                label = QLabel("• " + str(value))
                label.setWordWrap(True)
                label.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse
                    | Qt.TextInteractionFlag.TextSelectableByKeyboard
                )
                label.setStyleSheet(
                    "background:#111D30;border:1px solid #26364D;border-radius:6px;"
                    "padding:7px;color:#D7E3F5"
                )
                self.match_intelligence_layout.addWidget(label)
        self.match_intelligence_layout.addStretch(1)

    def clear_fixture_filters(self):
        self.fixture_search.clear()
        self.fixture_league_filter.setCurrentIndex(0)
        self.fixture_status_filter.setCurrentIndex(0)
        self.apply_fixture_filters()

    def apply_fixture_filters(self):
        if not hasattr(self, "live_table"):
            return
        query = self.fixture_search.text() if hasattr(self, "fixture_search") else ""
        league = self.fixture_league_filter.currentText() if hasattr(self, "fixture_league_filter") else "All competitions"
        status = self.fixture_status_filter.currentText() if hasattr(self, "fixture_status_filter") else "All statuses"
        visible = filter_fixtures(self.live_fixtures, query=query, league=league, status=status)
        predicted_ids = self.store.predicted_fixture_ids()
        self.visible_fixtures = visible
        self.live_table.setRowCount(len(visible))
        for row, item in enumerate(visible):
            fixture = item.get("fixture") or {}
            teams = item.get("teams") or {}
            league_data = item.get("league") or {}
            home = teams.get("home") or {}
            away = teams.get("away") or {}
            venue = fixture.get("venue") or {}
            fixture_id = fixture.get("id")
            kickoff = (fixture.get("date") or "").replace("T", " ")[:16]
            competition = league_data.get("name", "Unknown")
            country = league_data.get("country")
            if country:
                competition = f"{competition} ({country})"
            status_data = fixture.get("status") or {}
            status_label = status_data.get("long") or status_data.get("short") or "Unknown"
            status_short = status_data.get("short") or ""
            prediction = "Saved" if fixture_id in predicted_ids else "Not analyzed"
            values = [
                kickoff, competition, home.get("name", "Unknown"),
                away.get("name", "Unknown"), venue.get("name") or "—",
                status_label, prediction
            ]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                if column == 5:
                    cell.setToolTip(f"Provider status: {status_short or 'not supplied'}")
                self.live_table.setItem(row, column, cell)
        total = len(self.live_fixtures)
        shown = len(visible)
        self.fixture_summary.setText(
            f"Showing {shown} of {total} fixtures  •  "
            f"{sum(1 for f in visible if fixture_status_group(f) == 'Live')} live  •  "
            f"{sum(1 for f in visible if fixture_status_group(f) == 'Scheduled')} scheduled  •  "
            f"{sum(1 for f in visible if fixture_status_group(f) == 'Finished')} finished"
        )
        self.update_fixture_details()

    def update_fixture_details(self):
        if not hasattr(self, "fixture_details"):
            return
        row = self.live_table.currentRow()
        if row < 0 or row >= len(self.visible_fixtures):
            self.fixture_details.setText("Select a fixture to see its details.")
            return
        item = self.visible_fixtures[row]
        fixture = item.get("fixture") or {}
        league = item.get("league") or {}
        teams = item.get("teams") or {}
        home = teams.get("home") or {}
        away = teams.get("away") or {}
        venue = fixture.get("venue") or {}
        status = fixture.get("status") or {}
        self.fixture_details.setText(
            f"<b>{home.get('name', 'Home')} vs {away.get('name', 'Away')}</b>  •  "
            f"{league.get('name', 'Unknown')}<br>"
            f"Kick-off: {(fixture.get('date') or 'Not supplied').replace('T', ' ')[:19]}  |  "
            f"Status: {status.get('long') or status.get('short') or 'Unknown'}<br>"
            f"Venue: {venue.get('name') or 'Not supplied'}"
            f"{(' — ' + venue.get('city')) if venue.get('city') else ''}  |  "
            f"Round: {league.get('round') or 'Not supplied'}  |  "
            f"Referee: {fixture.get('referee') or 'Not supplied'}"
        )
        referee = fixture.get("referee") or "Not supplied by fixture feed"
        if self.fixture_data_mode == "demo":
            intelligence = (
                "DEMO DATA — no real match intelligence is attached. "
                "Injuries & suspensions: Not available  •  Expected lineups: Not available  •  "
                "Referee: Sample fixture only  •  Weather: Not available  •  Corner data: Not available"
            )
        else:
            intelligence = (
                f"Injuries & suspensions: Not loaded  •  Expected lineups: Not loaded  •  "
                f"Referee: {referee}  •  Weather: Not loaded  •  Corner data: Not loaded"
            )
        if self.fixture_data_mode == "demo":
            self.set_match_intelligence_sections({
                "Demo data": ["No real match intelligence is attached to sample fixtures."],
                "Injuries & suspensions": ["Not available in demo mode"],
                "Expected lineups": ["Not available in demo mode"],
                "Referee": ["Sample fixture only"],
                "Weather": ["Not available in demo mode"],
                "Corner data": ["Not available in demo mode"],
            })
        else:
            self.set_match_intelligence_sections({
                "Fixture information": [f"Referee: {referee}"],
                "Injuries & suspensions": ["Not loaded"],
                "Expected lineups": ["Not loaded"],
                "Weather": ["Not loaded"],
                "Corner data": ["Not loaded"],
            })

    def get_api_key(self):
        try:
            return keyring.get_password(KEYRING_SERVICE, "api_key")
        except Exception:
            return None

    def set_api_key(self):
        # Use an explicit modal dialog instead of the static QInputDialog helper.
        # This is more reliable in the packaged Windows executable.
        dialog = QDialog(self)
        dialog.setWindowTitle("Set API-Football key")
        dialog.setModal(True)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.setMinimumWidth(460)
        layout = QVBoxLayout(dialog)
        prompt = QLabel(
            "Paste your regenerated API-Football key below. "
            "The key will be saved in Windows Credential Manager."
        )
        prompt.setWordWrap(True)
        layout.addWidget(prompt)
        entry = QLineEdit(dialog)
        entry.setEchoMode(QLineEdit.EchoMode.Password)
        entry.setPlaceholderText("Paste API key here")
        existing = self.get_api_key()
        if existing:
            entry.setPlaceholderText("A key is already saved; enter a replacement")
        layout.addWidget(entry)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=dialog
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.adjustSize()
        dialog.raise_()
        dialog.activateWindow()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        key = entry.text().strip()
        if not key:
            QMessageBox.warning(self, "Missing key", "No key was entered. Please paste your API key and press Save.")
            return
        try:
            keyring.set_password(KEYRING_SERVICE, "api_key", key)
            saved = keyring.get_password(KEYRING_SERVICE, "api_key")
            if saved != key:
                raise RuntimeError("Credential could not be verified after saving")
        except Exception:
            QMessageBox.critical(
                self, "Secure storage unavailable",
                "Windows could not save the API key securely. No key was confirmed as saved. "
                "Please check that you are signed in to Windows and try again."
            )
            return
        self.api_message.setText("API key saved securely. Click Load Fixtures to test the connection.")
        self.update_api_status()
        QMessageBox.information(self, "API key saved", "Your API key was saved. Now click Load Fixtures.")

    def update_api_status(self):
        if hasattr(self, "api_card"):
            self.api_card.value_label.setText("Key saved" if self.get_api_key() else "Not configured")
        if hasattr(self, "api_usage_label"):
            self.api_usage_label.setText(
                f"Local API requests today (UTC): {api_requests_today()} "
                "• This is an app counter, not the provider's remaining quota."
            )

    def set_live_fixtures(self, fixtures, mode):
        self.live_fixtures = list(fixtures or [])
        self.fixture_data_mode = mode
        self.fixture_league_filter.blockSignals(True)
        self.fixture_league_filter.clear()
        self.fixture_league_filter.addItems(competition_options(self.live_fixtures))
        self.fixture_league_filter.blockSignals(False)
        self.apply_fixture_filters()
        self.refresh_dashboard()

    def load_demo_fixtures(self):
        date = self.fixture_date.date().toString("yyyy-MM-dd")
        sample = []
        for index, (league, home, away, home_xg, away_xg) in enumerate(FIXTURES, start=1):
            country = "Uganda" if "Uganda" in league else ("Egypt" if "CAF" in league else "England")
            sample.append({
                "fixture": {
                    "id": -index, "date": f"{date}T{15 + index:02d}:00:00+00:00",
                    "status": {"short": "NS", "long": "Not Started"},
                    "venue": {"name": "Demo Stadium", "city": "Demo City"},
                    "referee": None, "round": "Demo Matchday"
                },
                "league": {"id": -index, "name": league, "country": country},
                "teams": {
                    "home": {"id": -(index * 10), "name": home},
                    "away": {"id": -(index * 10 + 1), "name": away}
                },
                "goals": {"home": None, "away": None},
                "demo_expected_goals": [home_xg, away_xg]
            })
        self.set_live_fixtures(sample, "demo")
        self.api_message.setText(
            f"Demo mode: {len(sample)} sample fixtures loaded for {date}. "
            "No API request was made; demo matches cannot be saved as real predictions."
        )

    def restore_cached_fixtures(self):
        """Restore the selected date from SQLite without contacting the provider."""
        if not hasattr(self, "fixture_date") or not hasattr(self, "live_table"):
            return
        date = self.fixture_date.date().toString("yyyy-MM-dd")
        cached = self.store.get_fixture_cache(date)
        if not cached:
            self.set_live_fixtures([], "none")
            self.api_message.setText(
                f"No local fixture cache exists for {date}. Load Demo Fixtures or refresh from API."
            )
            return
        fixtures, cached_at = cached
        self.set_live_fixtures(fixtures, "cache")
        self.api_message.setText(
            f"Restored {len(fixtures)} locally cached fixtures for {date} "
            f"(saved {cached_at.replace('T', ' ')[:16]} UTC). No API request was made."
        )

    def load_live_fixtures(self, force_refresh=False):
        date = self.fixture_date.date().toString("yyyy-MM-dd")
        if not force_refresh:
            cached = self.store.get_fixture_cache(date)
            if cached:
                fixtures, cached_at = cached
                self.set_live_fixtures(fixtures, "cache")
                self.api_message.setText(
                    f"Loaded {len(fixtures)} locally cached fixtures for {date} "
                    f"(saved {cached_at.replace('T', ' ')[:16]} UTC). "
                    "No API request was made. Use Refresh from API to fetch newer data."
                )
                self.update_api_status()
                return

        key = self.get_api_key()
        if not key:
            QMessageBox.information(
                self, "API key needed",
                "No cached fixtures exist for this date. Set an API key or load Demo Fixtures."
            )
            return
        self.api_message.setText(f"Requesting fixtures for {date}…")
        self.load_fixtures_button.setEnabled(False)
        self.refresh_fixtures_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.update_api_status()
        try:
            fixtures = fetch_fixtures(api_key=key, date=date)
        except ApiFootballError as exc:
            cached = self.store.get_fixture_cache(date)
            if cached:
                cached_fixtures, cached_at = cached
                self.set_live_fixtures(cached_fixtures, "cache")
                self.api_message.setText(
                    f"API request failed: {exc} Cached fixtures from {cached_at.replace('T', ' ')[:16]} UTC "
                    "are displayed instead. No new provider data was received."
                )
            else:
                self.api_message.setText(str(exc))
                QMessageBox.warning(self, "API request", str(exc))
            return
        except Exception:
            cached = self.store.get_fixture_cache(date)
            if cached:
                cached_fixtures, cached_at = cached
                self.set_live_fixtures(cached_fixtures, "cache")
                self.api_message.setText(
                    f"Connection error. Showing locally cached fixtures saved at "
                    f"{cached_at.replace('T', ' ')[:16]} UTC."
                )
            else:
                self.api_message.setText("Unexpected error while loading fixtures. Check your connection and try again.")
                QMessageBox.warning(self, "API request", "Unexpected error. No key details were displayed.")
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.load_fixtures_button.setEnabled(True)
            self.refresh_fixtures_button.setEnabled(True)
        self.store.save_fixture_cache(date, fixtures)
        self.historical_db.upsert_fixtures(fixtures)
        self.set_live_fixtures(fixtures, "provider")
        self.api_message.setText(
            f"Loaded {len(fixtures)} fixtures for {date} from API-Football and saved a local copy. "
            "Provider coverage depends on your API plan."
        )
        self.update_api_status()
        self.refresh_dashboard()


    def cached_provider_data(self, cache_key, fetcher, ttl_seconds):
        cached = self.store.get_provider_cache(cache_key, ttl_seconds)
        if cached is not None:
            return cached
        data = fetcher()
        self.store.save_provider_cache(cache_key, data)
        return data

    def selected_fixture(self):
        row = self.live_table.currentRow()
        if row < 0 or row >= len(self.visible_fixtures):
            return None
        return self.visible_fixtures[row]

    def load_selected_match_intelligence(self):
        item = self.selected_fixture()
        if not item:
            QMessageBox.information(self, "Select a match", "Select a fixture first.")
            return
        if self.fixture_data_mode == "demo":
            self.set_match_intelligence_sections({
                "Data status": ["DEMO DATA — no real injuries, lineups, weather or corner statistics are attached."]
            })
            return
        fixture = item.get("fixture") or {}
        fixture_id = fixture.get("id")
        if not fixture_id:
            QMessageBox.information(self, "Fixture ID missing", "This fixture has no provider ID.")
            return
        key = self.get_api_key()
        if not key:
            QMessageBox.information(self, "API key needed", "Set your API key before loading match intelligence.")
            return

        teams = item.get("teams") or {}
        home_id = (teams.get("home") or {}).get("id")
        away_id = (teams.get("away") or {}).get("id")
        match_date = (fixture.get("date") or "")[:10]
        form_limit = int(self.recent_form_limit.currentData() or 5)
        notes = []
        quota_exhausted = False

        def optional_data(label, cache_key, fetcher, ttl):
            nonlocal quota_exhausted
            if quota_exhausted:
                return None
            try:
                return self.cached_provider_data(cache_key, fetcher, ttl)
            except ApiFootballError as exc:
                notes.append(f"{label} unavailable: {exc}")
                message = str(exc).lower()
                if "limit" in message or "quota" in message or "too many requests" in message:
                    quota_exhausted = True
                return None

        self.intelligence_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        injuries = lineups = weather = corner_averages = None
        try:
            injuries = optional_data(
                "Injuries", f"injuries:{fixture_id}",
                lambda: fetch_fixture_injuries(fixture_id, api_key=key), 30 * 60
            )
            lineups = optional_data(
                "Lineups", f"lineups:{fixture_id}",
                lambda: fetch_fixture_lineups(fixture_id, api_key=key), 10 * 60
            )

            if injuries is not None:
                self.player_intelligence_db.save_snapshot(
                    "injuries", injuries, fixture_id=fixture_id
                )
            if lineups is not None:
                self.player_intelligence_db.save_snapshot(
                    "lineups", lineups, fixture_id=fixture_id
                )
            fixture_status = ((fixture.get("status") or {}).get("short") or "").upper()
            if fixture_status in {"FT", "AET", "PEN"}:
                player_stats = optional_data(
                    "Player statistics", f"player_stats:{fixture_id}",
                    lambda: fetch_fixture_player_statistics(fixture_id, api_key=key),
                    30 * 24 * 60 * 60,
                )
                if player_stats is not None:
                    self.player_intelligence_db.save_snapshot(
                        "player_statistics", player_stats, fixture_id=fixture_id
                    )

            venue = fixture.get("venue") or {}
            venue_data = optional_data(
                "Venue", f"venue:{venue.get('id')}",
                lambda: fetch_venue_details(venue.get("id"), api_key=key),
                30 * 24 * 60 * 60,
            ) if venue.get("id") else None
            venue_data = venue_data or {}
            latitude, longitude = venue_data.get("latitude"), venue_data.get("longitude")
            if not quota_exhausted and latitude is not None and longitude is not None and fixture.get("date"):
                weather = optional_data(
                    "Weather", f"weather:{latitude}:{longitude}:{match_date}",
                    lambda: fetch_match_weather(latitude, longitude, fixture["date"]),
                    60 * 60,
                )
            elif latitude is None or longitude is None:
                notes.append("Weather unavailable: venue coordinates were not supplied.")

            recent = {}
            for side, team_id, team_name in (("home", home_id, (teams.get("home") or {}).get("name", "")),
                                             ("away", away_id, (teams.get("away") or {}).get("name", ""))):
                recent[side] = self.historical_db.team_recent_matches(
                    team_id, match_date, limit=form_limit
                )
                if team_name:
                    imported = self.historical_db.team_recent_matches_by_name(
                        team_name, match_date, limit=form_limit, provider_team_id=team_id
                    )
                    combined = {((match.get("fixture") or {}).get("id")): match
                                for match in recent[side]}
                    for match in imported:
                        combined.setdefault((match.get("fixture") or {}).get("id"), match)
                    recent[side] = sorted(
                        combined.values(),
                        key=lambda match: (match.get("fixture") or {}).get("date", ""),
                        reverse=True,
                    )[:form_limit]
                if not recent[side]:
                    recent[side] = optional_data(
                        f"{side.title()} history", f"team_recent:{team_id}:{match_date}:{form_limit}",
                        lambda tid=team_id: fetch_recent_team_fixtures(
                            tid, api_key=key, last=form_limit, before_date=match_date
                        ),
                        7 * 24 * 60 * 60,
                    ) or []
                    if recent[side]:
                        self.historical_db.upsert_fixtures(recent[side])

            corner_data = {"home_for": [], "home_against": [], "away_for": [], "away_against": []}
            for side, team_id, fixtures in (
                ("home", home_id, recent.get("home", [])),
                ("away", away_id, recent.get("away", [])),
            ):
                for old_match in fixtures:
                    if len(corner_data[f"{side}_for"]) >= 3:
                        break
                    old_fixture = old_match.get("fixture") or {}
                    old_id = old_fixture.get("id")
                    old_teams = old_match.get("teams") or {}
                    old_home, old_away = old_teams.get("home") or {}, old_teams.get("away") or {}
                    opponent_id = old_away.get("id") if old_home.get("id") == team_id else old_home.get("id")
                    if not old_id:
                        continue
                    counts = self.historical_db.corner_counts(old_id)
                    if counts is None and opponent_id and not quota_exhausted and old_id > 0:
                        stats = optional_data(
                            "Historical corner statistics", f"corners:{old_id}",
                            lambda fid=old_id: fetch_fixture_corner_statistics(fid, api_key=key),
                            30 * 24 * 60 * 60,
                        )
                        if isinstance(stats, dict):
                            self.historical_db.save_corner_statistics(old_id, stats)
                            counts = self.historical_db.corner_counts(old_id)
                    if not counts:
                        continue
                    old_home_name = old_home.get("name", "")
                    old_away_name = old_away.get("name", "")
                    is_home_team = self.historical_db._team_name_key(old_home_name) == self.historical_db._team_name_key(
                        (teams.get(side) or {}).get("name", "")
                    )
                    own = counts["home"] if is_home_team else counts["away"]
                    against = counts["away"] if is_home_team else counts["home"]
                    corner_data[f"{side}_for"].append(float(own))
                    corner_data[f"{side}_against"].append(float(against))

            if all(len(corner_data[f"{side}_for"]) >= 2 for side in ("home", "away")):
                corner_averages = {
                    key_name: sum(values) / len(values)
                    for key_name, values in corner_data.items() if values
                }
                self.store.save_provider_cache(f"corner_averages:{fixture_id}", corner_averages)
            else:
                notes.append("Corner predictions need at least two observed historical matches for each team.")
            if quota_exhausted:
                notes.append("Provider quota limit detected; further provider calls were stopped for this action.")
        finally:
            QApplication.restoreOverrideCursor()
            self.intelligence_button.setEnabled(True)

        injury_items = []
        for record in injuries or []:
            player = record.get("player") or {}
            team = record.get("team") or {}
            reason = player.get("reason") or player.get("type") or record.get("reason") or record.get("type") or "Unavailable"
            name = player.get("name") or "Player not identified"
            injury_items.append(f"{name} — {reason}" + (f" ({team.get('name')})" if team.get("name") else ""))
        lineup_items = []
        for record in lineups or []:
            team = record.get("team") or {}
            coach = record.get("coach") or {}
            lineup_items.append(f"{team.get('name', 'Team')}: {record.get('formation') or 'Formation not supplied'}")
            if coach.get("name"):
                lineup_items.append(f"{team.get('name', 'Team')} coach: {coach['name']}")
            for player in record.get("startXI") or []:
                person = player.get("player") or {}
                lineup_items.append(f"{team.get('name', 'Team')} — {person.get('name', 'Player')} (starter)")
            for player in record.get("substitutes") or []:
                person = player.get("player") or {}
                lineup_items.append(f"{team.get('name', 'Team')} — {person.get('name', 'Player')} (substitute)")
        weather_items = (
            [f"Temperature: {weather.get('temperature_c', '—')}°C",
             f"Rain probability: {weather.get('precipitation_probability', '—')}%",
             f"Wind: {weather.get('wind_speed_kmh', '—')} km/h"]
            if isinstance(weather, dict) else ["Unavailable"]
        )
        sections = {
            "Injuries & suspensions": injury_items or (["No injury records returned"] if injuries is not None else ["Not loaded"]),
            "Expected lineups": lineup_items or (["Lineups not yet announced / not returned"] if lineups is not None else ["Not loaded"]),
            "Referee": [fixture.get("referee") or "Not supplied"],
            "Weather": weather_items,
            "Corner data": [
                f"Home avg: {corner_averages.get('home_for', 0):.2f} for / {corner_averages.get('home_against', 0):.2f} against; "
                f"Away avg: {corner_averages.get('away_for', 0):.2f} for / {corner_averages.get('away_against', 0):.2f} against"
                if corner_averages else "Insufficient historical corner coverage for both teams"
            ],
        }
        if notes:
            sections["Data notes"] = notes[:8]
        self.set_match_intelligence_sections(sections)
        self.api_message.setText(
            "API quota limit detected; remaining optional calls were stopped. Cached data remains available."
            if quota_exhausted else
            "Match intelligence loaded. Cached data will be reused; review unavailable items."
        )
        self.update_api_status()

    def analyze_selected_fixture(self, automatic_scan=False):
        if self.fixture_data_mode == "demo":
            if automatic_scan:
                return {"error": "Demo fixtures are not eligible for analysis."}
            QMessageBox.information(
                self, "Demo fixture",
                "This is sample data for testing the interface. Load provider fixtures before creating a real analysis."
            )
            return
        row = self.live_table.currentRow()
        if row < 0 or row >= len(self.visible_fixtures):
            QMessageBox.information(self, "Select a match", "Select a fixture row first, then choose Analyze Selected Match.")
            return
        item = self.visible_fixtures[row]
        teams = item.get("teams") or {}
        home = teams.get("home") or {}
        away = teams.get("away") or {}
        home_id, away_id = home.get("id"), away.get("id")
        home_name, away_name = home.get("name", "Home"), away.get("name", "Away")
        key = self.get_api_key()
        fixture_date = ((item.get("fixture") or {}).get("date") or "")[:10]
        form_limit = 10 if automatic_scan else int(self.recent_form_limit.currentData() or 5)

        def scan_cancelled():
            if not automatic_scan:
                return False
            QApplication.processEvents()
            return bool(getattr(self, "_scanner_cancel_requested", False))

        if scan_cancelled():
            return {"cancelled": True}
        self.api_message.setText(
            f"Checking local historical database for {home_name} and {away_name} first…"
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            scan_context = getattr(self, "_scanner_context", None) if automatic_scan else None
            def cached_history(cache_key, loader):
                if scan_context is None:
                    return loader()
                cache = scan_context["history"]
                if cache_key not in cache:
                    started = time.perf_counter()
                    cache[cache_key] = loader()
                    scan_context["history_seconds"] += time.perf_counter() - started
                return cache[cache_key]

            home_recent = cached_history(
                ("id", home_id, fixture_date) if home_id is not None else
                ("name-id-fallback", self.historical_db._team_name_key(home_name), fixture_date),
                lambda: self.historical_db.team_recent_matches(home_id, fixture_date, limit=form_limit),
            )
            away_recent = cached_history(
                ("id", away_id, fixture_date) if away_id is not None else
                ("name-id-fallback", self.historical_db._team_name_key(away_name), fixture_date),
                lambda: self.historical_db.team_recent_matches(away_id, fixture_date, limit=form_limit),
            )
            if scan_cancelled():
                return {"cancelled": True}
            # Merge name-matched CSV history even when API-ID history exists, so
            # imported statistics (especially corners) remain available to models.
            for team_name, team_id, history in (
                (home_name, home_id, home_recent), (away_name, away_id, away_recent)
            ):
                imported = cached_history(
                    ("name", self.historical_db._team_name_key(team_name), fixture_date, team_id),
                    lambda: self.historical_db.team_recent_matches_by_name(
                        team_name, fixture_date, limit=form_limit, provider_team_id=team_id
                    ),
                )
                combined = {(match.get("fixture") or {}).get("id"): match for match in history}
                for match in imported:
                    combined.setdefault((match.get("fixture") or {}).get("id"), match)
                merged = sorted(
                    combined.values(),
                    key=lambda match: (match.get("fixture") or {}).get("date", ""),
                    reverse=True,
                )[:form_limit]
                if team_name == home_name:
                    home_recent = merged
                else:
                    away_recent = merged
            if scan_cancelled():
                return {"cancelled": True}
            if not home_recent or not away_recent:
                if automatic_scan:
                    raise ApiFootballError("Insufficient local history for one or both teams; import more completed matches in Data Library.")
                if not key:
                    raise ApiFootballError(
                        "Local history is incomplete for one or both teams. Set an API key or import their seasons in Data Library."
                    )
                if not home_recent:
                    home_recent = self.cached_provider_data(
                        f"team_recent:{home_id}:{fixture_date}:{form_limit}",
                        lambda: fetch_recent_team_fixtures(
                            home_id, api_key=key, last=form_limit, before_date=fixture_date
                        ),
                        7 * 24 * 60 * 60,
                    )
                    self.historical_db.upsert_fixtures(home_recent)
                if not away_recent:
                    away_recent = self.cached_provider_data(
                        f"team_recent:{away_id}:{fixture_date}:{form_limit}",
                        lambda: fetch_recent_team_fixtures(
                            away_id, api_key=key, last=form_limit, before_date=fixture_date
                        ),
                        7 * 24 * 60 * 60,
                    )
                    self.historical_db.upsert_fixtures(away_recent)
            # Head-to-head history is not used by the automatic market scanner.
            # Skip these extra lookups during scans; they can otherwise trigger a
            # full normalized-name fallback across the historical database.
            if automatic_scan:
                h2h_matches = []
                h2h_error = None
            else:
                h2h_matches = self.historical_db.head_to_head_matches(
                    home_id, away_id, fixture_date, limit=10
                )
                if not h2h_matches:
                    h2h_matches = self.historical_db.head_to_head_matches_by_name(
                        home_name, away_name, fixture_date, limit=10
                    )
                if not h2h_matches and key:
                    try:
                        h2h_matches = self.cached_provider_data(
                            f"h2h:{home_id}:{away_id}:{fixture_date}:10",
                            lambda: fetch_head_to_head_fixtures(
                                home_id, away_id, api_key=key, before_date=fixture_date, limit=10
                            ),
                            7 * 24 * 60 * 60,
                        )
                        self.historical_db.upsert_fixtures(h2h_matches)
                        h2h_error = None
                    except ApiFootballError as h2h_exc:
                        h2h_error = str(h2h_exc)
                else:
                    h2h_error = None
        except ApiFootballError as exc:
            self.api_message.setText(str(exc))
            if automatic_scan:
                return {"error": str(exc)}
            QMessageBox.warning(self, "Form data unavailable", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.update_api_status()

        def matches_used(fixtures, team_id):
            used = []
            for match in fixtures:
                goals = match.get("goals") or {}
                match_teams = match.get("teams") or {}
                match_home = match_teams.get("home") or {}
                match_away = match_teams.get("away") or {}
                hg, ag = goals.get("home"), goals.get("away")
                if hg is None or ag is None:
                    continue
                if match_home.get("id") == team_id or match_away.get("id") == team_id:
                    used.append(match)
            return used

        home_used = matches_used(home_recent, home_id)
        away_used = matches_used(away_recent, away_id)
        if scan_cancelled():
            return {"cancelled": True}
        selected_fixture_data = item.get("fixture") or {}
        selected_fixture_id = selected_fixture_data.get("id")
        corner_averages = self.store.get_provider_cache(
            f"corner_averages:{selected_fixture_id}", 30 * 24 * 60 * 60
        )

        # Build corner averages from local CSV/API history automatically; do not
        # require a separate intelligence-button action when sufficient data exists.
        def observed_corner_rates(matches, team_name):
            own, against = [], []
            target = self.historical_db._team_name_key(team_name)
            for historical_match in matches:
                historical_fixture_id = (historical_match.get("fixture") or {}).get("id")
                counts = self.historical_db.corner_counts(historical_fixture_id) if historical_fixture_id else None
                if not counts:
                    continue
                match_teams = historical_match.get("teams") or {}
                historical_home = match_teams.get("home") or {}
                is_home = self.historical_db._team_name_key(historical_home.get("name")) == target
                own.append(counts["home"] if is_home else counts["away"])
                against.append(counts["away"] if is_home else counts["home"])
            return own, against

        home_for, home_against = observed_corner_rates(home_used, home_name)
        away_for, away_against = observed_corner_rates(away_used, away_name)
        if not corner_averages and min(len(home_for), len(away_for)) >= 2:
            corner_averages = {
                "home_for": sum(home_for) / len(home_for),
                "home_against": sum(home_against) / len(home_against),
                "away_for": sum(away_for) / len(away_for),
                "away_against": sum(away_against) / len(away_against),
            }
            self.store.save_provider_cache(f"corner_averages:{selected_fixture_id}", corner_averages)

        hr = team_profile(home_used, home_id)
        ar = team_profile(away_used, away_id)
        if scan_cancelled():
            return {"cancelled": True}
        if not hr or not ar:
            message = "Not enough completed local results with scores for both teams."
            self.api_message.setText(message)
            if automatic_scan:
                return {"error": message}
            QMessageBox.information(
                self, "Not enough results",
                "The provider did not return enough completed matches with scores for both teams. "
                "Try another fixture or date."
            )
            return

        home_xg_seed = max(0.05, (hr["scored_avg"] + ar["conceded_avg"]) / 2)
        away_xg_seed = max(0.05, (ar["scored_avg"] + hr["conceded_avg"]) / 2)
        fixture_league = item.get("league") or {}
        competition_name = fixture_league.get("name") or "Unknown"
        competition_identity = (
            fixture_league.get("country") or "",
            fixture_league.get("id") or "",
            competition_name,
        )
        elo_ratings = build_pre_match_elo_ratings(
            self.store.path, fixture_date, competition_identity, home_name, away_name,
            country=fixture_league.get("country"), league_id=fixture_league.get("id"),
        )
        advanced_features = build_pre_match_advanced_features(
            self.store.path, fixture_date, home_id, away_id, home_name, away_name,
        )
        model_features = build_model_features(
            hr, ar, home_xg_seed, away_xg_seed,
            elo_home_rating=elo_ratings["home"],
            elo_away_rating=elo_ratings["away"],
            advanced_features=advanced_features,
        )
        if automatic_scan and scan_context is not None:
            if not scan_context["training_loaded"]:
                training_started = time.perf_counter()
                scan_context["training_model"] = train_ai_engine(self.store.training_records())
                scan_context["training_seconds"] += time.perf_counter() - training_started
                scan_context["training_loaded"] = True
            local_ml = scan_context["training_model"]
        else:
            if not self._local_ml_model_cache_loaded:
                self._local_ml_model_cache = train_ai_engine(self.store.training_records())
                self._local_ml_model_cache_loaded = True
            local_ml = self._local_ml_model_cache
        ml_probabilities = predict_ai_engine(local_ml, model_features) if local_ml else None
        training_report = getattr(self.store, "training_data_report", {})

        injuries_data = self.store.get_provider_cache(f"injuries:{selected_fixture_id}", 30 * 60)
        lineups_data = self.store.get_provider_cache(f"lineups:{selected_fixture_id}", 10 * 60)
        weather_data = None
        venue_data = selected_fixture_data.get("venue") or {}
        if venue_data.get("id"):
            cached_venue = self.store.get_provider_cache(f"venue:{venue_data['id']}", 30 * 24 * 60 * 60) or {}
            if cached_venue.get("latitude") is not None and cached_venue.get("longitude") is not None:
                weather_key = f"weather:{cached_venue.get('latitude')}:{cached_venue.get('longitude')}:{fixture_date}"
                weather_data = self.store.get_provider_cache(weather_key, 60 * 60)
        context_quality = {
            "injuries": injuries_data is not None,
            "lineups": lineups_data is not None,
            "referee": bool(selected_fixture_data.get("referee")),
            "weather": weather_data is not None,
            "corners": corner_averages is not None,
        }
        context_summary = [
            "Injuries: " + (summarize_injuries(injuries_data) if injuries_data is not None else "Not loaded"),
            "Expected lineups: " + (summarize_lineups(lineups_data) if lineups_data is not None else "Not loaded"),
            "Referee: " + (selected_fixture_data.get("referee") or "Not supplied"),
            "Weather: " + (
                f"{weather_data.get('temperature_c', '—')}°C; rain chance "
                f"{weather_data.get('precipitation_probability', '—')}%; wind "
                f"{weather_data.get('wind_speed_kmh', '—')} km/h"
                if isinstance(weather_data, dict) else "Not loaded / unavailable"
            ),
            "Corner history: " + ("Loaded" if corner_averages else "Not loaded / insufficient coverage"),
        ]
        ensemble = predict_ensemble(
            hr, ar, ml_probabilities=ml_probabilities,
            ml_samples=local_ml["samples"] if local_ml else 0,
            context=context_quality,
            elo_home_rating=elo_ratings["home"],
            elo_away_rating=elo_ratings["away"],
            ml_engine_info=local_ml.get("backend_status") if local_ml else None,
        )
        home_xg, away_xg = ensemble["home_xg"], ensemble["away_xg"]
        markets = ensemble["markets"]
        if corner_averages:
            try:
                markets["corners"] = predict_corner_markets(
                    corner_averages["home_for"], corner_averages["home_against"],
                    corner_averages["away_for"], corner_averages["away_against"],
                )
            except (KeyError, TypeError, ValueError):
                markets["corner_data_status"] = "Insufficient valid historical corner data"
        else:
            markets["corner_data_status"] = "Not loaded — use Load Match Intelligence first"

        # Reuse a walk-forward calibration profile only when its source snapshot
        # still matches the local completed-match database.
        calibration_profile = self.store.get_provider_cache("live_calibration_profile")
        calibration_current = False
        if calibration_profile:
            profile_year = int(calibration_profile.get("from_year", 2020))
            with self.store.connect() as calibration_db:
                signature = calibration_db.execute("""
                    SELECT COUNT(*), MAX(match_date)
                    FROM historical_matches
                    WHERE match_date >= ? AND status IN ('FT','AET','PEN')
                      AND home_goals IS NOT NULL AND away_goals IS NOT NULL
                      AND trim(COALESCE(home_team,'')) != ''
                      AND trim(COALESCE(away_team,'')) != ''
                """, (f"{profile_year:04d}-01-01",)).fetchone()
            calibration_current = bool(
                signature
                and int(signature[0] or 0) == int(calibration_profile.get("source_completed_matches", -1))
                and (signature[1] or None) == calibration_profile.get("source_latest_match_date")
            )
        if calibration_current:
            markets = apply_live_calibration(markets, calibration_profile)
        else:
            markets = apply_live_calibration(markets, None)
            markets["calibration_status"]["state"] = (
                "STALE PROFILE" if calibration_profile else "NOT RUN"
            )
            markets["calibration_status"]["message"] = (
                "Historical data changed after calibration. Run Historical Backtest again; current probabilities remain raw."
                if calibration_profile else
                "Run Historical Backtest to build a validated live calibration profile. Current probabilities are raw."
            )
        ensemble["markets"] = markets
        fixture_info = {
            "competition": (item.get("league") or {}).get("name", "Unknown"),
            "home_team": home_name,
            "away_team": away_name,
            "fixture_id": (item.get("fixture") or {}).get("id"),
            "match_date": fixture_date,
        }
        source_matches = (
            [{"team_side": "home", "team_id": home_id, "match": match} for match in home_used]
            + [{"team_side": "away", "team_id": away_id, "match": match} for match in away_used]
        )
        if automatic_scan:
            candidates = build_market_candidates(
                home_name, away_name, markets, home_xg, away_xg
            )
            return {
                "fixture": {
                    "home_team": home_name, "away_team": away_name,
                    "competition": fixture_info["competition"],
                    "fixture_id": fixture_info["fixture_id"],
                },
                "candidates": candidates,
                "home_history": len(home_used),
                "away_history": len(away_used),
            }
        try:
            prediction_id = self.store.save_analysis(
                fixture_info, home_xg, away_xg, markets, source_matches, h2h_matches,
                features=model_features
            )
        except sqlite3.Error as exc:
            QMessageBox.critical(
                self, "Could not save analysis",
                f"The analysis was calculated, but its history could not be saved locally.\n{exc}"
            )
            return

        tracker_candidates = build_market_candidates(
            home_name, away_name, markets, home_xg, away_xg
        )
        self.prediction_tracker.capture_scan([{
            "fixture": fixture_info,
            "candidates": tracker_candidates,
            "markets": markets,
            "home_xg": home_xg,
            "away_xg": away_xg,
            "home_history": len(home_used),
            "away_history": len(away_used),
        }])
        if hasattr(self, "tracker_table"):
            self.refresh_prediction_tracker()

        scores = ", ".join(f"{h}-{a} ({p:.1%})" for h, a, p in markets["top_scores"][:5])
        explanation = build_analysis_explanation(
            home_name, away_name, hr, ar, home_xg, away_xg, markets
        )
        if markets.get("corners"):
            corner_model = markets["corners"]
            explanation.extend([
                f"Corner estimate: {corner_model['home_expected']:.2f} for {home_name}, "
                f"{corner_model['away_expected']:.2f} for {away_name}; total "
                f"{corner_model['total_expected']:.2f}.",
                "Corner probabilities use observed corners-for and corners-against averages from completed matches.",
            ])
        if markets.get("model_quality", {}).get("trained_ml_model"):
            explanation.append(
                f"A local ML model trained on {markets['model_quality']['ml_training_samples']} "
                "settled examples contributes to the 1X2 probabilities."
            )
        report = (
            f"{home_name} vs {away_name}\\n"
            f"{(item.get('league') or {}).get('name', 'Unknown')} • Analysis #{prediction_id}\\n\\n"
            "MODEL INPUTS\\n"
            f"Historical completed matches: {home_name} {hr['played']}, {away_name} {ar['played']} "
            "(selected latest completed matches before kickoff; local historical database is preferred)\\n"
            f"Estimated goals (xG-style baseline): {home_name} {home_xg:.2f} — "
            f"{away_xg:.2f} {away_name}\\n\\n"
            "PREDICTED MARKETS\\n"
            f"1X2: Home {markets['home_win']:.1%} | Draw {markets['draw']:.1%} | Away {markets['away_win']:.1%}\\n"
            "TOTAL GOALS — Over / Under\\n"
            f"1.5: Over {markets['over']['1.5']:.1%} | Under {1 - markets['over']['1.5']:.1%}\\n"
            f"2.5: Over {markets['over']['2.5']:.1%} | Under {1 - markets['over']['2.5']:.1%}\\n"
            f"3.5: Over {markets['over']['3.5']:.1%} | Under {1 - markets['over']['3.5']:.1%}\\n"
            f"BTTS Yes {markets['btts_yes']:.1%} | BTTS No {markets['btts_no']:.1%}\\n"
            f"Most likely scorelines: {scores}\\n\\n"
            + "\\n".join(explanation)
            + "\\n\\nDATA COVERAGE: Historical matches are drawn from the local database when available; "
            "coverage depends on imported dates, completed results and team-name matching."
        )
        self.api_message.setText(
            f"Analysis ready and saved (#{prediction_id}) for {home_name} vs {away_name}. "
            f"{len(home_used)} home-team and {len(away_used)} away-team source matches stored."
        )
        self.refresh_history()
        self.show_analysis_dialog(
            report, prediction_id, home_name, away_name,
            self.store.source_matches(prediction_id, "home"),
            self.store.source_matches(prediction_id, "away"),
            self.store.h2h_matches(prediction_id),
            h2h_error, competition=fixture_info["competition"],
            home_profile=hr, away_profile=ar, home_xg=home_xg,
            away_xg=away_xg, markets=markets, explanation=explanation,
            model_quality=ensemble["model_quality"], context_summary=context_summary
        )

    def show_analysis_dialog(
        self, report, prediction_id, home_name, away_name, home_rows,
        away_rows, h2h_rows, h2h_error=None, *, competition="",
        home_profile=None, away_profile=None, home_xg=0.0,
        away_xg=0.0, markets=None, explanation=None, model_quality=None,
        context_summary=None
    ):
        """Show the forecast as a structured, selectable analytics report."""
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Match Analysis — {home_name} vs {away_name}")
        dialog.resize(1120, 820)
        outer_layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(14)
        scroll.setWidget(content)
        outer_layout.addWidget(scroll)

        selectable = (
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )

        def section_title(text):
            label = QLabel(text)
            label.setStyleSheet(
                "font-size:16px;font-weight:800;color:#168BFF;"
                "padding:5px 0 2px 0;background:transparent"
            )
            label.setTextInteractionFlags(selectable)
            layout.addWidget(label)
            return label

        def panel():
            frame = QFrame()
            frame.setStyleSheet(
                "QFrame{background:#111D30;border:1px solid #26364D;"
                "border-radius:9px}"
            )
            return frame

        def metric_card(title, value, note=""):
            frame = panel()
            frame.setMinimumHeight(82)
            card_layout = QVBoxLayout(frame)
            card_layout.setContentsMargins(12, 10, 12, 10)
            heading = QLabel(title.upper())
            heading.setStyleSheet("font-size:9pt;font-weight:700;color:#94A9C7;border:0")
            number = QLabel(str(value))
            number.setStyleSheet("font-size:21px;font-weight:800;color:#EAF2FF;border:0")
            detail = QLabel(note)
            detail.setWordWrap(True)
            detail.setStyleSheet("font-size:9pt;color:#94A9C7;border:0")
            for widget in (heading, number, detail):
                widget.setTextInteractionFlags(selectable)
                card_layout.addWidget(widget)
            return frame

        # Match identity and report metadata.
        hero = panel()
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(18, 15, 18, 15)
        match_name = QLabel(f"{home_name}  vs  {away_name}")
        match_name.setStyleSheet("font-size:23px;font-weight:800;color:#FFFFFF;border:0")
        match_name.setTextInteractionFlags(selectable)
        meta = QLabel(f"{competition}    •    Analysis #{prediction_id}")
        meta.setStyleSheet("font-size:10pt;color:#94A9C7;border:0")
        meta.setTextInteractionFlags(selectable)
        hero_layout.addWidget(match_name)
        hero_layout.addWidget(meta)
        layout.addWidget(hero)

        if home_profile and away_profile and markets:
            section_title("TEAM FORM & EXPECTED GOALS")
            form_grid = QGridLayout()
            form_grid.setHorizontalSpacing(10)
            form_grid.setVerticalSpacing(10)
            form_grid.addWidget(metric_card(
                home_name, f"{home_profile['wins']}W  {home_profile['draws']}D  {home_profile['losses']}L",
                f"{home_profile['played']} matches • {home_profile['scored_avg']:.2f} scored / "
                f"{home_profile['conceded_avg']:.2f} conceded per match"
            ), 0, 0)
            form_grid.addWidget(metric_card(
                away_name, f"{away_profile['wins']}W  {away_profile['draws']}D  {away_profile['losses']}L",
                f"{away_profile['played']} matches • {away_profile['scored_avg']:.2f} scored / "
                f"{away_profile['conceded_avg']:.2f} conceded per match"
            ), 0, 1)
            form_grid.addWidget(metric_card(
                f"{home_name} expected goals", f"{home_xg:.2f}",
                "Estimated from own scoring and opponent conceding averages"
            ), 1, 0)
            form_grid.addWidget(metric_card(
                f"{away_name} expected goals", f"{away_xg:.2f}",
                "Estimated from own scoring and opponent conceding averages"
            ), 1, 1)
            layout.addLayout(form_grid)

            section_title("PREDICTED OUTCOMES")
            outcome_panel = panel()
            outcome_layout = QVBoxLayout(outcome_panel)
            outcome_layout.setContentsMargins(14, 12, 14, 12)

            def add_market_row(name, entries):
                row = QHBoxLayout()
                label = QLabel(name)
                label.setMinimumWidth(135)
                label.setStyleSheet("font-weight:700;color:#AFC3DF;border:0")
                label.setTextInteractionFlags(selectable)
                row.addWidget(label)
                for caption, probability in entries:
                    cell = QLabel(f"{caption}\n{probability:.1%}")
                    cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    cell.setMinimumWidth(105)
                    cell.setStyleSheet(
                        "background:#16243A;border:1px solid #26364D;"
                        "border-radius:6px;padding:8px;font-weight:700;color:#EAF2FF"
                    )
                    cell.setTextInteractionFlags(selectable)
                    row.addWidget(cell, 1)
                outcome_layout.addLayout(row)

            add_market_row("1X2", [
                (home_name + " win", markets["home_win"]),
                ("Draw", markets["draw"]),
                (away_name + " win", markets["away_win"]),
            ])
            add_market_row("GOALS OVER", [
                (f"Over {line}", probability)
                for line, probability in markets["over"].items()
            ])
            add_market_row("GOALS UNDER", [
                (f"Under {line}", 1.0 - probability)
                for line, probability in markets["over"].items()
            ])
            add_market_row("BTTS", [
                ("Yes", markets["btts_yes"]),
                ("No", markets["btts_no"]),
            ])
            corner_markets = markets.get("corners")
            if corner_markets:
                for title, key_name, under_key in (
                    ("TOTAL CORNERS OVER", "over", "under"),
                    ("TOTAL CORNERS UNDER", "under", None),
                    ("HOME CORNERS OVER", "home_over", "home_under"),
                    ("HOME CORNERS UNDER", "home_under", None),
                    ("AWAY CORNERS OVER", "away_over", "away_under"),
                    ("AWAY CORNERS UNDER", "away_under", None),
                ):
                    add_market_row(title, [
                        (f"{'Under' if 'UNDER' in title else 'Over'} {line}", probability)
                        for line, probability in corner_markets[key_name].items()
                    ])
            else:
                note = QLabel("Corner markets: " + markets.get("corner_data_status", "not available"))
                note.setWordWrap(True)
                outcome_layout.addWidget(note)
            layout.addWidget(outcome_panel)

            section_title("MODEL ENSEMBLE & DATA QUALITY")
            quality = model_quality or markets.get("model_quality", {})
            quality_text = QLabel(
                f"Models: {markets.get('model', 'Poisson baseline')}\\n"
                f"Completed matches per team: {quality.get('minimum_team_sample', 0)}\\n"
                f"Confidence band: {quality.get('confidence_band', 'Not assessed')}\\n"
                f"Trained local ML: {'Active' if quality.get('trained_ml_model') else 'Not active'}\\n"
                f"Training data: {getattr(self.store, 'training_data_report', {}).get('source', 'Not loaded')}\\n"
                f"Training examples: {getattr(self.store, 'training_data_report', {}).get('examples', 0):,} / 200 minimum\\n"
                f"Class counts (Home / Draw / Away): {getattr(self.store, 'training_data_report', {}).get('home', 0):,} / {getattr(self.store, 'training_data_report', {}).get('draw', 0):,} / {getattr(self.store, 'training_data_report', {}).get('away', 0):,} (minimum 10 each)\\n"
                f"Probability calibration: {(markets.get('calibration_status') or {}).get('state', 'NOT RUN')} — "
                f"{(markets.get('calibration_status') or {}).get('message', 'No calibration status available')}\\n"
                f"Historical confidence reliability: " + "; ".join(
                    f"{name}: {item.get('label')} (n={item.get('count', 0)})"
                    for name, item in (markets.get('calibration_status') or {}).get('historical_reliability', {}).items()
                )
            )
            quality_text.setWordWrap(True)
            quality_text.setTextInteractionFlags(selectable)
            quality_text.setStyleSheet("background:#111D30;padding:12px;border:1px solid #26364D;border-radius:8px")
            layout.addWidget(quality_text)

            section_title("MODEL COMPARISON")
            components = markets.get("model_components", {})
            component_rows = [
                ("Goal distribution (Poisson)", components.get("goal_distribution")),
                ("Recent-form strength", components.get("recent_form")),
                ("Trained local ML", components.get("trained_machine_learning")),
            ]
            component_rows = [(name, values) for name, values in component_rows if values]
            comparison_table = QTableWidget(len(component_rows), 4)
            comparison_table.setHorizontalHeaderLabels(["Model", home_name, "Draw", away_name])
            comparison_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            comparison_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            for row_index, (name, values) in enumerate(component_rows):
                row_values = [
                    name,
                    f"{values.get('home_win', 0):.1%}",
                    f"{values.get('draw', 0):.1%}",
                    f"{values.get('away_win', 0):.1%}",
                ]
                for column, value in enumerate(row_values):
                    comparison_table.setItem(row_index, column, QTableWidgetItem(str(value)))
            comparison_table.horizontalHeader().setStretchLastSection(True)
            layout.addWidget(comparison_table)

            section_title("MATCH INTELLIGENCE FACTORS")
            context_panel = panel()
            context_layout = QVBoxLayout(context_panel)
            context_layout.setContentsMargins(14, 12, 14, 12)
            for item in (context_summary or ["Injuries, lineups, referee, weather and corners: not loaded"]):
                label = QLabel(item)
                label.setWordWrap(True)
                label.setTextInteractionFlags(selectable)
                label.setStyleSheet("color:#D7E3F5;border:0;padding:3px")
                context_layout.addWidget(label)
            caution = QLabel(
                "These factors are shown as match context and influence the data-coverage confidence. "
                "Their numerical effects are not yet weighted until validated through historical backtesting."
            )
            caution.setWordWrap(True)
            caution.setTextInteractionFlags(selectable)
            caution.setStyleSheet("color:#F5D58A;border:0;padding:4px")
            context_layout.addWidget(caution)
            layout.addWidget(context_panel)

            section_title("MOST LIKELY SCORELINES")
            score_panel = panel()
            score_layout = QHBoxLayout(score_panel)
            score_layout.setContentsMargins(12, 10, 12, 10)
            for home_goals, away_goals, probability in markets.get("top_scores", [])[:5]:
                score_layout.addWidget(metric_card(
                    f"{home_name} – {away_name}",
                    f"{home_goals} – {away_goals}",
                    f"{probability:.1%} model probability"
                ), 1)
            layout.addWidget(score_panel)

            section_title("WHY THE MODEL LEANS THIS WAY")
            explanation_panel = panel()
            explanation_layout = QVBoxLayout(explanation_panel)
            explanation_layout.setContentsMargins(14, 12, 14, 12)
            for line in (explanation or []):
                if line == "WHY THE MODEL LEANS THIS WAY":
                    continue
                label = QLabel(line)
                label.setWordWrap(True)
                label.setStyleSheet("color:#D7E3F5;border:0;padding:3px")
                label.setTextInteractionFlags(selectable)
                explanation_layout.addWidget(label)
            layout.addWidget(explanation_panel)

            coverage = QLabel(
                "DATA COVERAGE  •  Goal probabilities combine the Poisson goal distribution "
                "and recent-form strength using the selected latest completed matches before kickoff. "
                "Corner markets are calculated separately when historical corner statistics are available. "
                "Injuries, lineups, referee and weather are shown as context and influence coverage confidence; "
                "their numerical effects are not weighted until validated through backtesting."
            )
            coverage.setWordWrap(True)
            coverage.setStyleSheet(
                "background:#302817;color:#F5D58A;padding:11px;"
                "border:1px solid #725521;border-radius:7px"
            )
            coverage.setTextInteractionFlags(selectable)
            layout.addWidget(coverage)
        else:
            # Keep older saved report text available if a caller has no structured data.
            fallback = QLabel(report)
            fallback.setWordWrap(True)
            fallback.setStyleSheet(
                "background:#111D30;padding:14px;border:1px solid #26364D;border-radius:8px"
            )
            fallback.setTextInteractionFlags(selectable)
            layout.addWidget(fallback)

        section_title(f"RECENT MATCHES USED  •  ANALYSIS #{prediction_id}")
        tables = QHBoxLayout()

        def add_team_table(title, rows):
            panel_layout = QVBoxLayout()
            label = QLabel(f"{title} — {len(rows)} matches")
            label.setStyleSheet("font-weight:700;color:#EAF2FF")
            label.setTextInteractionFlags(selectable)
            panel_layout.addWidget(label)
            table = QTableWidget(len(rows), 6)
            table.setHorizontalHeaderLabels(
                ["Date", "Competition", "Venue", "Opponent", "Score", "Result"]
            )
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
            table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
            enable_table_copy(table)
            table.horizontalHeader().setStretchLastSection(True)
            for row_index, record in enumerate(rows):
                (_side, _fixture_id, match_date, league, home_team, away_team,
                 home_goals, away_goals, venue, opponent, result) = record
                score = (
                    f"{home_goals}–{away_goals}"
                    if home_goals is not None and away_goals is not None else "—"
                )
                values = [match_date, league, venue, opponent, score, result]
                for column, value in enumerate(values):
                    cell = QTableWidgetItem(str(value))
                    if column == 5:
                        cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    table.setItem(row_index, column, cell)
            table.resizeColumnsToContents()
            panel_layout.addWidget(table)
            tables.addLayout(panel_layout, 1)

        add_team_table(home_name, home_rows)
        add_team_table(away_name, away_rows)
        layout.addLayout(tables)

        section_title(f"HEAD-TO-HEAD  •  {len(h2h_rows)} PREVIOUS MEETINGS")
        completed_h2h = [
            record for record in h2h_rows
            if record[5] is not None and record[6] is not None
        ]
        if completed_h2h:
            home_wins = draws = away_wins = total_goals = over_15 = over_25 = over_35 = btts = 0
            for record in completed_h2h:
                _fid, _date, _league, historical_home, historical_away, hg, ag = record
                home_score, away_score = (
                    (hg, ag) if historical_home == home_name else (ag, hg)
                )
                home_wins += home_score > away_score
                draws += home_score == away_score
                away_wins += home_score < away_score
                goals_total = home_score + away_score
                total_goals += goals_total
                over_15 += goals_total >= 2
                over_25 += goals_total >= 3
                over_35 += goals_total >= 4
                btts += home_score > 0 and away_score > 0
            count = len(completed_h2h)
            stats_panel = panel()
            stats_grid = QGridLayout(stats_panel)
            stats_grid.addWidget(metric_card(
                f"{home_name} wins", home_wins, f"{home_wins / count:.0%} of completed meetings"
            ), 0, 0)
            stats_grid.addWidget(metric_card(
                "Draws", draws, f"{draws / count:.0%} of completed meetings"
            ), 0, 1)
            stats_grid.addWidget(metric_card(
                f"{away_name} wins", away_wins, f"{away_wins / count:.0%} of completed meetings"
            ), 0, 2)
            stats_grid.addWidget(metric_card(
                "Average total goals", f"{total_goals / count:.2f}", "Goals per meeting"
            ), 1, 0)
            stats_grid.addWidget(metric_card(
                "Over 2.5 goals", f"{over_25 / count:.0%}", f"{over_25} of {count} meetings"
            ), 1, 1)
            stats_grid.addWidget(metric_card(
                "Both teams scored", f"{btts / count:.0%}", f"{btts} of {count} meetings"
            ), 1, 2)
            layout.addWidget(stats_panel)
        else:
            note = QLabel("No completed previous meetings were found in the accessible seasons.")
            note.setWordWrap(True)
            note.setStyleSheet("color:#94A9C7;padding:8px")
            layout.addWidget(note)

        h2h_table = QTableWidget(len(h2h_rows), 5)
        h2h_table.setHorizontalHeaderLabels(
            ["Date", "Competition", "Home Team", "Score", "Away Team"]
        )
        h2h_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        h2h_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        h2h_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        enable_table_copy(h2h_table)
        for row_index, record in enumerate(h2h_rows):
            _fixture_id, match_date, league, hteam, ateam, hg, ag = record
            values = [
                match_date, league, hteam,
                f"{hg}–{ag}" if hg is not None and ag is not None else "—",
                ateam
            ]
            for column, value in enumerate(values):
                h2h_table.setItem(row_index, column, QTableWidgetItem(str(value)))
        h2h_table.resizeColumnsToContents()
        layout.addWidget(h2h_table)

        if h2h_error:
            note = QLabel(f"Head-to-head data unavailable: {h2h_error}")
            note.setWordWrap(True)
            note.setTextInteractionFlags(selectable)
            layout.addWidget(note)
        elif not h2h_rows:
            note = QLabel("No previous completed meetings were found in the accessible seasons.")
            note.setWordWrap(True)
            layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        outer_layout.addWidget(buttons)
        enable_text_selection(dialog)
        dialog.exec()

    def analysis(self):
        page = QWidget(); box = QVBoxLayout(page); form = QFormLayout()
        self.fixture = QComboBox()
        for f in FIXTURES:
            self.fixture.addItem(f"{f[1]} vs {f[2]} — {f[0]}", f)
        self.hxg = QSpinBox(); self.hxg.setRange(20, 350); self.hxg.setValue(155); self.hxg.setSuffix(" / 100 (xG × 100)")
        self.axg = QSpinBox(); self.axg.setRange(20, 350); self.axg.setValue(95); self.axg.setSuffix(" / 100 (xG × 100)")
        form.addRow("Sample fixture", self.fixture); form.addRow("Home expected goals", self.hxg); form.addRow("Away expected goals", self.axg)
        box.addLayout(form); buttons = QHBoxLayout()
        calc = QPushButton("Calculate probabilities"); calc.clicked.connect(self.calculate)
        save = QPushButton("Save forecast"); save.clicked.connect(self.save_forecast)
        buttons.addWidget(calc); buttons.addWidget(save); buttons.addStretch(); box.addLayout(buttons)
        self.output = QLabel("Choose a sample fixture and calculate illustrative probabilities.")
        self.output.setWordWrap(True); self.output.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.output.setStyleSheet("background:#111D30;padding:18px;border:1px solid #26364D;border-radius:8px;font-size:14px")
        box.addWidget(self.output, 1); self.markets = None
        return page

    def calculate(self):
        self.markets = predict_markets(self.hxg.value() / 100, self.axg.value() / 100)
        m = self.markets; f = self.fixture.currentData()
        scores = ", ".join(f"{h}-{a} ({p:.1%})" for h, a, p in m["top_scores"])
        self.output.setText("\\n".join([
            f"{f[1]} vs {f[2]}", "",
            f"1X2: Home {m['home_win']:.1%} | Draw {m['draw']:.1%} | Away {m['away_win']:.1%}",
            "TOTAL GOALS — Over / Under:",
            f"1.5: Over {m['over']['1.5']:.1%} | Under {1 - m['over']['1.5']:.1%}",
            f"2.5: Over {m['over']['2.5']:.1%} | Under {1 - m['over']['2.5']:.1%}",
            f"3.5: Over {m['over']['3.5']:.1%} | Under {1 - m['over']['3.5']:.1%}",
            f"BTTS Yes: {m['btts_yes']:.1%} | BTTS No: {m['btts_no']:.1%}",
            f"Most likely scorelines: {scores}", "",
            "Corners are not modelled yet. These are illustrative outputs from manual xG inputs, not real match forecasts or betting advice."
        ]))

    def save_forecast(self):
        if self.markets is None: self.calculate()
        self.store.save(self.fixture.currentData(), self.hxg.value()/100, self.axg.value()/100, self.markets)
        self.refresh_history()
        QMessageBox.information(self, "Saved", "Saved a new demo forecast record locally.")

    def history_page(self):
        page = QWidget(); box = QVBoxLayout(page)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "Saved UTC", "Competition", "Home", "Away", "Home xG", "Away xG",
            "Status", "Final score", "Market record"
        ])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        enable_table_copy(self.table)
        self.table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.table)
        controls = QHBoxLayout()
        refresh = QPushButton("Refresh history"); refresh.clicked.connect(self.refresh_history); controls.addWidget(refresh)
        settle = QPushButton("Check completed match results"); settle.clicked.connect(self.refresh_match_results); controls.addWidget(settle)
        controls.addStretch(); box.addLayout(controls)
        self.settlement_message = QLabel("Real fixture predictions are linked to their provider fixture IDs. Demo forecasts cannot be settled.")
        self.settlement_message.setWordWrap(True); box.addWidget(self.settlement_message)
        return page

    def performance(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Performance Lab")
        title.setStyleSheet("font-size:20px;font-weight:700;color:#EAF2FF")
        box.addWidget(title)
        intro = QLabel("Measure how the platform performs using only real predictions with verified final scores. Demo forecasts and pending matches are excluded.")
        intro.setWordWrap(True); box.addWidget(intro)

        cards = QGridLayout()
        self.performance_saved_card = Card("REAL PREDICTIONS", "0", "Saved from live fixtures")
        self.performance_settled_card = Card("SETTLED MATCHES", "0", "Verified final scores")
        self.performance_accuracy_card = Card("MARKET ACCURACY", "—", "Correct selections / graded markets")
        self.performance_brier_card = Card("1X2 BRIER SCORE", "—", "Lower is better; probability quality")
        self.performance_logloss_card = Card("1X2 LOG LOSS", "—", "Lower is better; penalizes overconfidence")
        cards.addWidget(self.performance_saved_card, 0, 0)
        cards.addWidget(self.performance_settled_card, 0, 1)
        cards.addWidget(self.performance_accuracy_card, 0, 2)
        cards.addWidget(self.performance_brier_card, 1, 0)
        cards.addWidget(self.performance_logloss_card, 1, 1)
        box.addLayout(cards)

        market_title = QLabel("Accuracy by prediction market")
        market_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(market_title)
        self.market_performance_table = QTableWidget(0, 4)
        self.market_performance_table.setHorizontalHeaderLabels(["Market", "Graded predictions", "Correct", "Accuracy"])
        self.market_performance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.market_performance_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.market_performance_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.market_performance_table)

        daily_title = QLabel("Daily prediction performance")
        daily_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(daily_title)
        self.daily_performance_table = QTableWidget(0, 6)
        self.daily_performance_table.setHorizontalHeaderLabels([
            "Prediction date", "Settled matches", "Correct markets", "Market accuracy",
            "1X2 Brier", "1X2 Log loss"
        ])
        self.daily_performance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.daily_performance_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.daily_performance_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.daily_performance_table, 1)

        model_title = QLabel("Model comparison and probability quality")
        model_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(model_title)
        self.model_performance_table = QTableWidget(0, 4)
        self.model_performance_table.setHorizontalHeaderLabels([
            "Model version", "Settled matches", "Brier score", "Log loss"
        ])
        self.model_performance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.model_performance_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.model_performance_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.model_performance_table)

        calibration_title = QLabel("Saved prediction probability calibration")
        calibration_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(calibration_title)
        self.probability_calibration_table = QTableWidget(0, 5)
        self.probability_calibration_table.setHorizontalHeaderLabels([
            "Predicted confidence", "Predictions", "Average confidence", "Observed accuracy", "Calibration gap"
        ])
        self.probability_calibration_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.probability_calibration_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.probability_calibration_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.probability_calibration_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.probability_calibration_table)
        self.probability_calibration_note = QLabel(
            "A well-calibrated 70% confidence group should be correct about 70% of the time. "
            "Empty bins mean there are no saved predictions in that confidence range."
        )
        self.probability_calibration_note.setWordWrap(True)
        box.addWidget(self.probability_calibration_note)

        backtest_title = QLabel("Historical walk-forward backtest")
        backtest_title.setStyleSheet("font-size:17px;font-weight:800;color:#EAF2FF;margin-top:12px")
        box.addWidget(backtest_title)
        backtest_intro = QLabel(
            "Test the current prediction formula against completed matches from your local database. "
            "Each match is forecast using only results from earlier calendar days. The model formula is not changed."
        )
        backtest_intro.setWordWrap(True)
        box.addWidget(backtest_intro)

        backtest_controls = QHBoxLayout()
        backtest_controls.addWidget(QLabel("Start year:"))
        self.backtest_from_year = QSpinBox()
        self.backtest_from_year.setRange(2000, 2100)
        self.backtest_from_year.setValue(2020)
        backtest_controls.addWidget(self.backtest_from_year)
        backtest_controls.addWidget(QLabel("Minimum prior matches per team:"))
        self.backtest_min_history = QSpinBox()
        self.backtest_min_history.setRange(1, 10)
        self.backtest_min_history.setValue(5)
        backtest_controls.addWidget(self.backtest_min_history)
        self.backtest_button = QPushButton("Run Historical Backtest")
        self.backtest_button.clicked.connect(self.run_historical_backtest_ui)
        backtest_controls.addWidget(self.backtest_button)
        backtest_controls.addStretch()
        box.addLayout(backtest_controls)

        self.backtest_status = QLabel("Not run yet. This test reads your imported history and does not modify it.")
        self.backtest_status.setWordWrap(True)
        box.addWidget(self.backtest_status)
        self.profile_experiment_button = QPushButton("Compare Baseline vs Recency-Weighted")
        self.profile_experiment_button.clicked.connect(self.run_profile_weighting_experiment_ui)
        box.addWidget(self.profile_experiment_button)
        self.profile_experiment_result = QLabel(
            "Profile experiment not run. This compares two isolated walk-forward strategies "
            "on the same historical dates; it does not change production predictions."
        )
        self.profile_experiment_result.setWordWrap(True)
        self.profile_experiment_result.setStyleSheet(
            "color:#C7D7EF;padding:10px;background:#111D30;border:1px solid #26364D;border-radius:7px"
        )
        box.addWidget(self.profile_experiment_result)
        self.draw_experiment_button = QPushButton("Audit Fixed Draw Probability vs Goal-Anchored Draw")
        self.draw_experiment_button.clicked.connect(self.run_draw_probability_experiment_ui)
        box.addWidget(self.draw_experiment_button)
        self.draw_experiment_result = QLabel(
            "Draw-formula audit not run. This tests the fixed 25% draw prior against the "
            "goal-distribution draw probability without changing production predictions."
        )
        self.draw_experiment_result.setWordWrap(True)
        self.draw_experiment_result.setStyleSheet(
            "color:#C7D7EF;padding:10px;background:#111D30;border:1px solid #26364D;border-radius:7px"
        )
        box.addWidget(self.draw_experiment_result)

        self.draw_audit_metrics_table = QTableWidget(0, 3)
        self.draw_audit_metrics_table.setHorizontalHeaderLabels(["Draw-specific metric", "Fixed 25% baseline", "Goal-anchored candidate"])
        self.draw_audit_calibration_table = QTableWidget(0, 9)
        self.draw_audit_calibration_table.setHorizontalHeaderLabels([
            "Probability bin", "Baseline n", "Baseline avg p", "Baseline observed", "Baseline gap",
            "Candidate n", "Candidate avg p", "Candidate observed", "Candidate gap"
        ])
        self.draw_audit_period_table = QTableWidget(0, 10)
        self.draw_audit_period_table.setHorizontalHeaderLabels([
            "Period / competition-season", "Baseline n", "Baseline draw rate", "Baseline Brier", "Baseline log loss",
            "Candidate n", "Candidate draw rate", "Candidate Brier", "Candidate log loss", "Brier improvement"
        ])
        for table in (self.draw_audit_metrics_table, self.draw_audit_calibration_table, self.draw_audit_period_table):
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
            table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
            table.setMaximumHeight(260)
            table.horizontalHeader().setStretchLastSection(True)
            box.addWidget(table)

        draw_detail_title = QLabel("Draw experiment — baseline vs candidate diagnostics")
        draw_detail_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(draw_detail_title)
        draw_detail_note = QLabel(
            "These tables belong to the draw-formula experiment above (not the separate historical backtest). "
            "They compare both strategies on the same evaluated fixtures. Empty bins are omitted."
        )
        draw_detail_note.setWordWrap(True)
        box.addWidget(draw_detail_note)

        self.draw_market_table = QTableWidget(0, 10)
        self.draw_market_table.setHorizontalHeaderLabels([
            "Market / event", "Graded", "Baseline accuracy", "Candidate accuracy",
            "Baseline observed rate", "Candidate observed rate",
            "Baseline calibrated Brier", "Candidate calibrated Brier",
            "Baseline raw Brier", "Candidate raw Brier"
        ])
        self.draw_calibration_table = QTableWidget(0, 11)
        self.draw_calibration_table.setHorizontalHeaderLabels([
            "Market / event", "Probability set", "Confidence range", "Baseline n",
            "Baseline avg probability", "Baseline observed rate", "Baseline gap",
            "Candidate n", "Candidate avg probability", "Candidate observed rate", "Candidate gap"
        ])
        self.draw_comp_table = QTableWidget(0, 8)
        self.draw_comp_table.setHorizontalHeaderLabels([
            "Competition / season", "Baseline matches", "Candidate matches",
            "Baseline accuracy", "Candidate accuracy", "Baseline Brier",
            "Candidate Brier", "Brier improvement"
        ])
        for table in (self.draw_market_table, self.draw_calibration_table, self.draw_comp_table):
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
            table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
            table.setMaximumHeight(260)
            table.horizontalHeader().setStretchLastSection(True)
            box.addWidget(table)

        draw_copy_row = QHBoxLayout()
        self.draw_details_copy_button = QPushButton("Copy All Draw Experiment Details")
        self.draw_details_copy_button.clicked.connect(self.copy_draw_experiment_details)
        draw_copy_row.addWidget(self.draw_details_copy_button)
        draw_copy_row.addStretch()
        box.addLayout(draw_copy_row)

        backtest_cards = QGridLayout()
        self.backtest_source_card = Card("COMPLETED SOURCE MATCHES", "—", "From selected start year")
        self.backtest_evaluated_card = Card("MATCHES EVALUATED", "—", "Enough prior team history")
        self.backtest_accuracy_card = Card("1X2 ACCURACY", "—", "Most likely outcome")
        self.backtest_skipped_card = Card("SKIPPED MATCHES", "—", "Insufficient prior history")
        backtest_cards.addWidget(self.backtest_source_card, 0, 0)
        backtest_cards.addWidget(self.backtest_evaluated_card, 0, 1)
        backtest_cards.addWidget(self.backtest_accuracy_card, 0, 2)
        backtest_cards.addWidget(self.backtest_skipped_card, 0, 3)
        box.addLayout(backtest_cards)

        self.backtest_comparison = QLabel("1X2 probability quality vs the prior-results competition baseline: —")
        self.backtest_comparison.setWordWrap(True)
        box.addWidget(self.backtest_comparison)
        backtest_model_title = QLabel("Historical model component comparison")
        backtest_model_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(backtest_model_title)
        self.backtest_model_table = QTableWidget(0, 5)
        self.backtest_model_table.setHorizontalHeaderLabels([
            "Model component", "Matches", "1X2 accuracy", "Brier score", "Log loss"
        ])
        self.backtest_model_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.backtest_model_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.backtest_model_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.backtest_model_table.setMaximumHeight(180)
        self.backtest_model_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.backtest_model_table)

        backtest_market_title = QLabel("Historical market performance")
        backtest_market_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(backtest_market_title)
        self.backtest_market_table = QTableWidget(0, 10)
        self.backtest_market_table.setHorizontalHeaderLabels([
            "Market / event", "Graded", "Correct side selections",
            "Selection accuracy", "Observed event rate", "Calibrated Brier",
            "Raw Brier", "Historical baseline Brier", "Improvement vs baseline", "Sample warning"
        ])
        market_note = QLabel(
            "Selection accuracy measures whether the model chose the more likely side. "
            "Observed event rate is the historical hit rate for always choosing the named event "
            "(for example, always Over 2.5). These are different measures."
        )
        market_note.setWordWrap(True)
        box.addWidget(market_note)
        self.backtest_market_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.backtest_market_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.backtest_market_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.backtest_market_table.setMaximumHeight(220)
        self.backtest_market_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.backtest_market_table)

        dc_title = QLabel("DOUBLE CHANCE PERFORMANCE — PRIMARY MARKET")
        dc_title.setStyleSheet("font-size:15px;font-weight:800;color:#168BFF")
        box.addWidget(dc_title)
        dc_note = QLabel(
            "Each outcome is graded independently. Hit rate shows how often the named Double Chance event occurred; "
            "Brier scores measure probability quality. All calibration and baselines use earlier dates only."
        )
        dc_note.setWordWrap(True)
        box.addWidget(dc_note)
        self.backtest_double_chance_table = QTableWidget(0, 8)
        self.backtest_double_chance_table.setHorizontalHeaderLabels([
            "Double Chance", "Graded", "Hit rate", "Calibrated Brier",
            "Raw Brier", "Baseline Brier", "Improvement", "Sample warning"
        ])
        self.backtest_double_chance_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.backtest_double_chance_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.backtest_double_chance_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.backtest_double_chance_table.setMaximumHeight(160)
        self.backtest_double_chance_table.horizontalHeader().setStretchLastSection(True)
        enable_table_copy(self.backtest_double_chance_table)
        box.addWidget(self.backtest_double_chance_table)

        self.backtest_score_summary = QLabel("Correct-score top-1 and top-5 coverage: —")
        self.backtest_score_summary.setWordWrap(True)
        box.addWidget(self.backtest_score_summary)
        backtest_calibration_title = QLabel("Historical probability calibration")
        backtest_calibration_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(backtest_calibration_title)
        self.backtest_calibration_table = QTableWidget(0, 9)
        self.backtest_calibration_table.setHorizontalHeaderLabels([
            "Market / event", "Probability set", "Confidence range", "Graded",
            "Average probability", "Observed rate", "Overconfidence gap",
            "Sample warning", "Reliability"
        ])
        self.backtest_calibration_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.backtest_calibration_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.backtest_calibration_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        calibration_note = QLabel(
            "Overconfidence gap = average predicted probability minus observed event rate. "
            "A positive gap is a warning signal; OVERCONFIDENT is shown only when the mean probability "
            "exceeds the observed-rate 95% Wilson upper confidence bound with at least 30 observations. "
            "Below 30 samples is low evidence; 30–99 is caution; 100+ is a stronger sample."
        )
        calibration_note.setWordWrap(True)
        box.addWidget(calibration_note)
        self.backtest_calibration_table.setMaximumHeight(320)
        self.backtest_calibration_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.backtest_calibration_table)

        backtest_comp_title = QLabel("Performance by competition and season")
        backtest_comp_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(backtest_comp_title)
        self.backtest_comp_table = QTableWidget(0, 8)
        self.backtest_comp_table.setHorizontalHeaderLabels([
            "Competition / season", "Matches", "1X2 accuracy", "Model Brier",
            "Baseline Brier", "Model log loss", "Baseline log loss", "Assessment"
        ])
        self.backtest_comp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.backtest_comp_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectItems)
        self.backtest_comp_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.backtest_comp_table.setMaximumHeight(300)
        self.backtest_comp_table.horizontalHeader().setStretchLastSection(True)
        box.addWidget(self.backtest_comp_table)

        self.backtest_comp_summary = QLabel(
            "Strong and weak competition summaries will appear here after the backtest. "
            "Only competition-seasons with at least 100 evaluated matches are highlighted."
        )
        self.backtest_comp_summary.setWordWrap(True)
        self.backtest_comp_summary.setStyleSheet("color:#C7D7EF;padding:6px")
        box.addWidget(self.backtest_comp_summary)

        self.backtest_methodology = QLabel("")
        self.backtest_methodology.setWordWrap(True)
        self.backtest_methodology.setStyleSheet("color:#94A9C7;padding:6px")
        box.addWidget(self.backtest_methodology)

        share_title = QLabel("Share backtest results in small messages")
        share_title.setStyleSheet("font-size:15px;font-weight:700;color:#168BFF")
        box.addWidget(share_title)
        share_hint = QLabel(
            "Use Copy Summary first. Then select a table and copy it in small chunks. "
            "Each chunk includes its column headings and row numbers."
        )
        share_hint.setWordWrap(True)
        box.addWidget(share_hint)

        share_summary_row = QHBoxLayout()
        self.backtest_summary_copy_button = QPushButton("Copy Summary")
        self.backtest_summary_copy_button.clicked.connect(self.copy_historical_backtest_summary)
        share_summary_row.addWidget(self.backtest_summary_copy_button)
        share_summary_row.addStretch()
        box.addLayout(share_summary_row)

        chunk_controls = QHBoxLayout()
        self.backtest_chunk_table_selector = QComboBox()
        self.backtest_chunk_table_selector.addItem("Model Comparison", self.backtest_model_table)
        self.backtest_chunk_table_selector.addItem("Market Performance", self.backtest_market_table)
        self.backtest_chunk_table_selector.addItem("Calibration Table", self.backtest_calibration_table)
        self.backtest_chunk_table_selector.addItem("Competition Table", self.backtest_comp_table)
        self.backtest_chunk_table_selector.currentIndexChanged.connect(self.reset_historical_backtest_chunk)
        chunk_controls.addWidget(self.backtest_chunk_table_selector, 2)

        self.backtest_chunk_size = QSpinBox()
        self.backtest_chunk_size.setRange(5, 30)
        self.backtest_chunk_size.setValue(15)
        self.backtest_chunk_size.setSuffix(" rows per message")
        self.backtest_chunk_size.valueChanged.connect(self.reset_historical_backtest_chunk)
        chunk_controls.addWidget(self.backtest_chunk_size)

        self.backtest_chunk_index = 0
        self.backtest_copy_chunk_button = QPushButton("Copy Current Chunk")
        self.backtest_copy_chunk_button.clicked.connect(self.copy_historical_backtest_chunk)
        chunk_controls.addWidget(self.backtest_copy_chunk_button)

        self.backtest_next_chunk_button = QPushButton("Copy Next Chunk")
        self.backtest_next_chunk_button.clicked.connect(
            lambda: self.copy_historical_backtest_chunk(next_chunk=True)
        )
        chunk_controls.addWidget(self.backtest_next_chunk_button)
        box.addLayout(chunk_controls)

        self.backtest_chunk_progress = QLabel("Ready. Start with Copy Summary, then copy the first table chunk.")
        self.backtest_chunk_progress.setWordWrap(True)
        self.backtest_chunk_progress.setStyleSheet("color:#94A9C7;padding:4px")
        box.addWidget(self.backtest_chunk_progress)

        refresh = QPushButton("Refresh performance")
        refresh.clicked.connect(self.refresh_performance)
        box.addWidget(refresh)
        for table in page.findChildren(QTableWidget):
            enable_table_copy(table)
        self.refresh_performance()
        return page

    def run_historical_backtest_ui(self):
        if getattr(self, "backtest_worker", None) and self.backtest_worker.isRunning():
            return
        self.backtest_button.setEnabled(False)
        self.backtest_status.setText("Backtest running against the local historical database. You can leave this tab open; the app remains responsive.")
        self.backtest_worker = HistoricalBacktestWorker(
            self.store.path,
            self.backtest_from_year.value(),
            self.backtest_min_history.value(),
        )
        self.backtest_worker.completed.connect(self.display_historical_backtest)
        self.backtest_worker.failed.connect(self.historical_backtest_failed)
        self.backtest_worker.finished.connect(lambda: self.backtest_button.setEnabled(True))
        self.backtest_worker.start()

    def historical_backtest_failed(self, message):
        self.backtest_status.setText("Backtest failed: " + message)
        QMessageBox.warning(self, "Historical backtest", message)

    def run_profile_weighting_experiment_ui(self):
        if getattr(self, "profile_experiment_worker", None) and self.profile_experiment_worker.isRunning():
            return
        self.profile_experiment_button.setEnabled(False)
        self.profile_experiment_result.setText(
            "Experiment running: baseline and recency-weighted models are being evaluated "
            "chronologically against the same local historical database. The app remains responsive."
        )
        self.profile_experiment_worker = ProfileWeightingExperimentWorker(
            self.store.path,
            self.backtest_from_year.value(),
            self.backtest_min_history.value(),
        )
        self.profile_experiment_worker.completed.connect(self.display_profile_weighting_experiment)
        self.profile_experiment_worker.failed.connect(self.profile_weighting_experiment_failed)
        self.profile_experiment_worker.finished.connect(
            lambda: self.profile_experiment_button.setEnabled(True)
        )
        self.profile_experiment_worker.start()

    def profile_weighting_experiment_failed(self, message):
        self.profile_experiment_result.setText("Profile experiment failed: " + message)
        QMessageBox.warning(self, "Profile weighting experiment", message)

    def display_profile_weighting_experiment(self, result):
        baseline = result.get("baseline", {})
        candidate = result.get("recency_weighted", {})
        delta = result.get("delta_candidate_minus_baseline", {})
        def metric(value, digits=4):
            return f"{float(value):.{digits}f}" if value is not None else "—"
        def percent(value):
            return f"{float(value):.1%}" if value is not None else "—"
        same_coverage = bool(result.get("same_evaluation_coverage"))
        coverage_note = (
            "Same evaluation coverage." if same_coverage
            else "WARNING: evaluation coverage differs; do not compare these scores as a fair head-to-head."
        )
        self.profile_experiment_result.setText(
            "BASELINE vs RECENCY-WEIGHTED PROFILE EXPERIMENT\\n"
            f"Period: {result.get('from_year')}+ | Minimum prior matches/team: "
            f"{result.get('minimum_history')}\\n"
            f"Evaluated matches: baseline {baseline.get('evaluated_matches', 0):,} | "
            f"candidate {candidate.get('evaluated_matches', 0):,} | {coverage_note}\\n"
            f"1X2 accuracy: {percent(baseline.get('accuracy_1x2'))} → "
            f"{percent(candidate.get('accuracy_1x2'))} "
            f"(candidate change {percent(delta.get('accuracy_1x2')) if delta.get('accuracy_1x2') is not None else '—'})\\n"
            f"Brier score: {metric(baseline.get('brier_score_1x2'))} → "
            f"{metric(candidate.get('brier_score_1x2'))} "
            f"(improvement {metric(delta.get('brier_improvement'))})\\n"
            f"Log loss: {metric(baseline.get('log_loss_1x2'))} → "
            f"{metric(candidate.get('log_loss_1x2'))} "
            f"(improvement {metric(delta.get('log_loss_improvement'))})\\n"
            f"Promotion gate: {'PASSED — review market/competition breakdowns before any promotion' if result.get('promotion_gate_passed') else 'NOT PASSED — keep the current production profile'}\\n"
            f"{result.get('recommendation', '')}\\n"
            "This is an isolated experiment. Production predictions have not been changed."
        )

    @staticmethod
    def _fill_experiment_table(table, headers, rows):
        table.setRowCount(len(rows))
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        for row_index, values in enumerate(rows):
            for column_index, value in enumerate(values):
                item = QTableWidgetItem("" if value is None else str(value))
                table.setItem(row_index, column_index, item)
        table.resizeColumnsToContents()

    @staticmethod
    def _experiment_number(value, digits=4, percent=False):
        if value is None:
            return "—"
        number = float(value)
        return f"{number:.1%}" if percent else f"{number:.{digits}f}"

    def copy_draw_experiment_details(self):
        tables = [
            ("SUMMARY", self.draw_experiment_result),
            ("MARKET COMPARISON", self.draw_market_table),
            ("CALIBRATION COMPARISON", self.draw_calibration_table),
            ("COMPETITION / SEASON COMPARISON", self.draw_comp_table),
            ("DRAW-SPECIFIC METRICS", self.draw_audit_metrics_table),
            ("DRAW CALIBRATION", self.draw_audit_calibration_table),
            ("DRAW PERIOD AND COMPETITION", self.draw_audit_period_table),
        ]
        sections = []
        for title, table_or_label in tables:
            if isinstance(table_or_label, QLabel):
                sections.append(title + "\n" + table_or_label.text())
                continue
            headers = [
                table_or_label.horizontalHeaderItem(i).text()
                if table_or_label.horizontalHeaderItem(i) else ""
                for i in range(table_or_label.columnCount())
            ]
            lines = ["\t".join(headers)]
            for row in range(table_or_label.rowCount()):
                lines.append("\t".join(
                    table_or_label.item(row, col).text()
                    if table_or_label.item(row, col) else ""
                    for col in range(table_or_label.columnCount())
                ))
            sections.append(title + "\n" + "\n".join(lines))
        QApplication.clipboard().setText("\n\n".join(sections))
        QMessageBox.information(
            self, "Draw experiment copied",
            "The summary and all three comparison tables have been copied. Paste the results into this chat."
        )

    def run_draw_probability_experiment_ui(self):
        if getattr(self, "draw_experiment_worker", None) and self.draw_experiment_worker.isRunning():
            return
        self.draw_experiment_button.setEnabled(False)
        self.draw_experiment_result.setText(
            "Formula audit running: fixed-draw and goal-anchored candidates are being "
            "evaluated on identical chronological fixtures. The app remains responsive."
        )
        self.draw_experiment_worker = DrawProbabilityExperimentWorker(
            self.store.path,
            self.backtest_from_year.value(),
            self.backtest_min_history.value(),
        )
        self.draw_experiment_worker.completed.connect(self.display_draw_probability_experiment)
        self.draw_experiment_worker.failed.connect(self.draw_probability_experiment_failed)
        self.draw_experiment_worker.finished.connect(
            lambda: self.draw_experiment_button.setEnabled(True)
        )
        self.draw_experiment_worker.start()

    def draw_probability_experiment_failed(self, message):
        self.draw_experiment_result.setText("Draw-probability experiment failed: " + message)
        QMessageBox.warning(self, "Draw-probability experiment", message)

    def display_draw_probability_experiment(self, result):
        baseline = result.get("baseline", {})
        candidate = result.get("goal_anchored", {})
        delta = result.get("delta_candidate_minus_baseline", {})
        def metric(value, digits=4):
            return f"{float(value):.{digits}f}" if value is not None else "—"
        def percent(value):
            return f"{float(value):.1%}" if value is not None else "—"
        coverage = (
            "Same evaluation coverage." if result.get("same_evaluation_coverage")
            else "WARNING: evaluation coverage differs; do not compare these scores."
        )
        self.draw_experiment_result.setText(
            "FIXED 25% DRAW vs GOAL-ANCHORED DRAW EXPERIMENT\\n"
            f"Period: {result.get('from_year')}+ | Minimum prior matches/team: "
            f"{result.get('minimum_history')}\\n"
            f"Evaluated matches: baseline {baseline.get('evaluated_matches', 0):,} | "
            f"candidate {candidate.get('evaluated_matches', 0):,} | {coverage}\\n"
            f"1X2 accuracy: {percent(baseline.get('accuracy_1x2'))} → "
            f"{percent(candidate.get('accuracy_1x2'))} "
            f"(candidate change {percent(delta.get('accuracy_1x2')) if delta.get('accuracy_1x2') is not None else '—'})\\n"
            f"Brier score: {metric(baseline.get('brier_score_1x2'))} → "
            f"{metric(candidate.get('brier_score_1x2'))} "
            f"(improvement {metric(delta.get('brier_improvement'))})\\n"
            f"Log loss: {metric(baseline.get('log_loss_1x2'))} → "
            f"{metric(candidate.get('log_loss_1x2'))} "
            f"(improvement {metric(delta.get('log_loss_improvement'))})\\n"
            f"Promotion gate: {'PASSED — review market/competition breakdowns before any promotion' if result.get('promotion_gate_passed') else 'NOT PASSED — keep current production formula'}\\n"
            f"{result.get('recommendation', '')}\\n"
            "Isolated formula audit only. Production predictions have not been changed."
        )

        def pct(value):
            return "—" if value is None else f"{float(value):.3%}"
        def num(value):
            return self._experiment_number(value)
        base_draw = baseline.get("draw_audit", {})
        cand_draw = candidate.get("draw_audit", {})
        draw_metric_rows = []
        for label, key, formatter in (
            ("Matches graded", "graded", lambda v: f"{int(v):,}" if v is not None else "—"),
            ("Actual draw frequency", "observed_draw_rate", pct),
            ("Mean predicted draw probability", "mean_predicted_draw_probability", pct),
            ("Draw classification accuracy", "prediction_accuracy", pct),
            ("Draw precision", "precision", pct),
            ("Draw recall", "recall", pct),
            ("Draw F1 score", "f1_score", num),
            ("Draw Brier score (calibrated)", "brier_score", num),
            ("Draw log loss (calibrated)", "log_loss", num),
            ("Draw Brier score (raw)", "raw_brier_score", num),
            ("Draw log loss (raw)", "raw_log_loss", num),
            ("True positives / false positives / false negatives", "confusion", str),
        ):
            left = (f"{base_draw.get('true_positives', 0)} / {base_draw.get('false_positives', 0)} / {base_draw.get('false_negatives', 0)}"
                    if key == "confusion" else formatter(base_draw.get(key)))
            right = (f"{cand_draw.get('true_positives', 0)} / {cand_draw.get('false_positives', 0)} / {cand_draw.get('false_negatives', 0)}"
                     if key == "confusion" else formatter(cand_draw.get(key)))
            draw_metric_rows.append([label, left, right])
        self._fill_experiment_table(
            self.draw_audit_metrics_table,
            ["Draw-specific metric", "Fixed 25% baseline", "Goal-anchored candidate"],
            draw_metric_rows,
        )

        base_bins = base_draw.get("calibration", [])
        cand_bins = cand_draw.get("calibration", [])
        draw_bin_rows = []
        for index in range(max(len(base_bins), len(cand_bins))):
            left = base_bins[index] if index < len(base_bins) else {}
            right = cand_bins[index] if index < len(cand_bins) else {}
            if not left.get("count") and not right.get("count"):
                continue
            draw_bin_rows.append([
                left.get("range") or right.get("range") or "",
                left.get("count", 0), pct(left.get("mean_probability")), pct(left.get("observed_rate")), pct(left.get("signed_gap")),
                right.get("count", 0), pct(right.get("mean_probability")), pct(right.get("observed_rate")),
                pct(right.get("signed_gap")),
            ])
        self._fill_experiment_table(
            self.draw_audit_calibration_table,
            ["Probability bin", "Baseline n", "Baseline avg p", "Baseline observed", "Baseline gap",
             "Candidate n", "Candidate avg p", "Candidate observed", "Candidate gap"],
            draw_bin_rows,
        )

        base_periods = {str(item.get("year")): item for item in base_draw.get("by_year", [])}
        cand_periods = {str(item.get("year")): item for item in cand_draw.get("by_year", [])}
        base_periods.update({item.get("competition_season"): item for item in base_draw.get("by_competition_season", [])})
        cand_periods.update({item.get("competition_season"): item for item in cand_draw.get("by_competition_season", [])})
        period_rows = []
        for name in sorted(set(base_periods) | set(cand_periods)):
            left, right = base_periods.get(name, {}), cand_periods.get(name, {})
            gain = (float(left["brier_score"]) - float(right["brier_score"])
                    if left.get("brier_score") is not None and right.get("brier_score") is not None else None)
            period_rows.append([
                name, left.get("matches", 0), pct(left.get("actual_draw_rate")), num(left.get("brier_score")), num(left.get("log_loss")),
                right.get("matches", 0), pct(right.get("actual_draw_rate")), num(right.get("brier_score")), num(right.get("log_loss")), num(gain),
            ])
        self._fill_experiment_table(
            self.draw_audit_period_table,
            ["Period / competition-season", "Baseline n", "Baseline draw rate", "Baseline Brier", "Baseline log loss",
             "Candidate n", "Candidate draw rate", "Candidate Brier", "Candidate log loss", "Brier improvement"],
            period_rows,
        )

        baseline_markets = baseline.get("by_market", {})
        candidate_markets = candidate.get("by_market", {})
        market_rows = []
        for name in sorted(set(baseline_markets) | set(candidate_markets)):
            left, right = baseline_markets.get(name, {}), candidate_markets.get(name, {})
            market_rows.append([
                name, left.get("graded", 0), pct(left.get("selection_accuracy", left.get("accuracy"))),
                pct(right.get("selection_accuracy", right.get("accuracy"))),
                pct(left.get("observed_event_rate")), pct(right.get("observed_event_rate")),
                num(left.get("brier_score")), num(right.get("brier_score")),
                num(left.get("raw_brier_score")), num(right.get("raw_brier_score")),
            ])
        self._fill_experiment_table(
            self.draw_market_table, [
                "Market / event", "Graded", "Baseline accuracy", "Candidate accuracy",
                "Baseline observed rate", "Candidate observed rate",
                "Baseline calibrated Brier", "Candidate calibrated Brier",
                "Baseline raw Brier", "Candidate raw Brier"
            ], market_rows
        )

        calibration_rows = []
        base_cal = baseline.get("calibration_by_market", {})
        cand_cal = candidate.get("calibration_by_market", {})
        for market in sorted(set(base_cal) | set(cand_cal)):
            base_bins, cand_bins = base_cal.get(market, []), cand_cal.get(market, [])
            for index in range(max(len(base_bins), len(cand_bins))):
                left = base_bins[index] if index < len(base_bins) else {}
                right = cand_bins[index] if index < len(cand_bins) else {}
                if not left.get("count") and not right.get("count"):
                    continue
                calibration_rows.append([
                    market, "Calibrated", left.get("range") or right.get("range") or "",
                    left.get("count", 0), pct(left.get("mean_probability")),
                    pct(left.get("observed_rate")), pct(left.get("signed_gap")),
                    right.get("count", 0), pct(right.get("mean_probability")),
                    pct(right.get("observed_rate")), pct(right.get("signed_gap")),
                ])
        self._fill_experiment_table(
            self.draw_calibration_table, [
                "Market / event", "Probability set", "Confidence range", "Baseline n",
                "Baseline avg probability", "Baseline observed rate", "Baseline gap",
                "Candidate n", "Candidate avg probability", "Candidate observed rate", "Candidate gap"
            ], calibration_rows
        )

        base_comps = {
            item.get("competition_season"): item
            for item in baseline.get("by_competition_season", [])
        }
        cand_comps = {
            item.get("competition_season"): item
            for item in candidate.get("by_competition_season", [])
        }
        competition_rows = []
        for name in sorted(set(base_comps) | set(cand_comps)):
            left, right = base_comps.get(name, {}), cand_comps.get(name, {})
            brier_gain = (
                float(left["brier_score"]) - float(right["brier_score"])
                if left.get("brier_score") is not None and right.get("brier_score") is not None
                else None
            )
            competition_rows.append([
                name, left.get("matches", 0), right.get("matches", 0),
                pct(left.get("accuracy")), pct(right.get("accuracy")),
                num(left.get("brier_score")), num(right.get("brier_score")), num(brier_gain),
            ])
        self._fill_experiment_table(
            self.draw_comp_table, [
                "Competition / season", "Baseline matches", "Candidate matches",
                "Baseline accuracy", "Candidate accuracy", "Baseline Brier",
                "Candidate Brier", "Brier improvement"
            ], competition_rows
        )

    def copy_historical_backtest_summary(self):
        """Copy a compact summary that is safe to paste into a chat message."""
        report = [
            "HISTORICAL WALK-FORWARD BACKTEST SUMMARY",
            f"Start year: {self.backtest_from_year.value()}",
            f"Minimum prior matches per team: {self.backtest_min_history.value()}",
            f"Completed source matches: {self.backtest_source_card.value_label.text()}",
            f"Matches evaluated: {self.backtest_evaluated_card.value_label.text()}",
            f"1X2 accuracy: {self.backtest_accuracy_card.value_label.text()}",
            f"Skipped matches: {self.backtest_skipped_card.value_label.text()}",
            f"Execution time: {getattr(self, 'backtest_execution_seconds', 'not available')}",
            self.backtest_comparison.text(),
            self.backtest_score_summary.text(),
            self.backtest_comp_summary.text(),
        ]
        QApplication.clipboard().setText("\n".join(report))
        QMessageBox.information(
            self, "Summary copied",
            "The compact backtest summary has been copied. Paste it into this chat."
        )

    def reset_historical_backtest_chunk(self, *_args):
        """Return to the first chunk whenever the selected table or chunk size changes."""
        self.backtest_chunk_index = 0
        if hasattr(self, "backtest_chunk_progress"):
            self.backtest_chunk_progress.setText(
                "Selection changed. Click Copy Current Chunk to copy the first chunk."
            )

    def copy_historical_backtest_chunk(self, next_chunk=False):
        """Copy a small, numbered slice of the selected backtest table."""
        table = self.backtest_chunk_table_selector.currentData()
        table_name = self.backtest_chunk_table_selector.currentText()
        total_rows = table.rowCount()
        chunk_size = self.backtest_chunk_size.value()

        if total_rows == 0:
            QMessageBox.information(self, "No rows to copy", f"{table_name} has no rows yet.")
            return

        total_chunks = (total_rows + chunk_size - 1) // chunk_size
        if next_chunk:
            if self.backtest_chunk_index + 1 >= total_chunks:
                self.backtest_chunk_progress.setText(
                    f"All {total_rows:,} rows in {table_name} have been copied."
                )
                QMessageBox.information(self, "End of table", "There are no more chunks in this table.")
                return
            self.backtest_chunk_index += 1

        start_row = self.backtest_chunk_index * chunk_size
        end_row = min(start_row + chunk_size, total_rows)
        headers = [
            table.horizontalHeaderItem(column).text()
            if table.horizontalHeaderItem(column) else ""
            for column in range(table.columnCount())
        ]
        lines = ["\t".join(headers)]
        for row in range(start_row, end_row):
            values = []
            for column in range(table.columnCount()):
                item = table.item(row, column)
                values.append(item.text() if item else "")
            lines.append("\t".join(values))

        copied_text = (
            f"{table_name} | Chunk {self.backtest_chunk_index + 1}/{total_chunks} "
            f"| Rows {start_row + 1}-{end_row} of {total_rows}\n"
            + "\n".join(lines)
        )
        QApplication.clipboard().setText(copied_text)
        progress = (
            f"Copied {table_name}: rows {start_row + 1}-{end_row} of {total_rows:,} "
            f"(chunk {self.backtest_chunk_index + 1} of {total_chunks})."
        )
        self.backtest_chunk_progress.setText(progress)
        QMessageBox.information(
            self, "Chunk copied",
            progress + " Paste it into this chat, then use Copy Next Chunk when ready."
        )

    def display_historical_backtest(self, result):
        self.backtest_chunk_index = 0
        self.backtest_execution_seconds = f"{float(result.get('execution_seconds', 0.0)):.2f} seconds"
        self.backtest_source_card.value_label.setText(str(result.get("source_completed_matches", 0)))
        self.backtest_evaluated_card.value_label.setText(str(result.get("evaluated_matches", 0)))
        self.backtest_skipped_card.value_label.setText(str(result.get("skipped_insufficient_history", 0)))
        accuracy = result.get("accuracy_1x2")
        self.backtest_accuracy_card.value_label.setText(f"{accuracy:.1%}" if accuracy is not None else "—")
        if not result.get("evaluated_matches"):
            self.backtest_status.setText(result.get("message", "No matches could be evaluated."))
            self.backtest_comparison.setText("No 1X2 comparison is available.")
            self.backtest_market_table.setRowCount(0)
            self.backtest_double_chance_table.setRowCount(0)
            self.backtest_model_table.setRowCount(0)
            self.backtest_calibration_table.setRowCount(0)
            self.backtest_score_summary.setText("Correct-score coverage is unavailable.")
            self.backtest_comp_table.setRowCount(0)
            self.backtest_comp_summary.setText("No competition-season results are available.")
            self.backtest_methodology.setText(result.get("methodology", ""))
            return

        calibration_profile = result.get("live_calibration_profile")
        if calibration_profile:
            self.store.save_provider_cache("live_calibration_profile", calibration_profile)

        model_brier = result["brier_score_1x2"]
        baseline_brier = result["baseline_brier_score_1x2"]
        model_loss = result["log_loss_1x2"]
        baseline_loss = result["baseline_log_loss_1x2"]
        brier_read = "better" if model_brier < baseline_brier else ("equal to" if model_brier == baseline_brier else "worse than")
        loss_read = "better" if model_loss < baseline_loss else ("equal to" if model_loss == baseline_loss else "worse than")
        self.backtest_comparison.setText(
            f"Model Brier: {model_brier:.4f} ({brier_read} baseline {baseline_brier:.4f}). "
            f"Model log loss: {model_loss:.4f} ({loss_read} baseline {baseline_loss:.4f}). "
            "Lower Brier and log loss are better."
        )
        score_stats = result.get("correct_score", {})
        score_top1 = score_stats.get("top1_accuracy")
        score_top5 = score_stats.get("top5_coverage")
        self.backtest_score_summary.setText(
            f"Correct-score matches graded: {score_stats.get('graded', 0):,}. "
            f"Exact top-1 accuracy: {score_top1:.1%}." if score_top1 is not None else
            f"Correct-score matches graded: {score_stats.get('graded', 0):,}. Exact top-1 accuracy: unavailable."
        )
        self.backtest_score_summary.setText(
            self.backtest_score_summary.text() +
            (f" Top-5 score coverage: {score_top5:.1%}." if score_top5 is not None else
             " Top-5 score coverage: unavailable.")
        )
        ml_audit = result.get("ml_walk_forward", {})
        ml_status = (
            f" AI walk-forward: {ml_audit.get('common_fixture_count', ml_audit.get('evaluated_matches', 0)):,} common fixtures; "
            f"{ml_audit.get('training_examples_used', 0):,} training examples; "
            f"{ml_audit.get('retraining_events', 0)} model fits. {ml_audit.get('status', 'Not run')}. "
            "The three explicitly named AI audit rows below share this exact fixture count; compare them with one another, not the general Ensemble row."
        )
        self.backtest_status.setText(
            f"Completed in {self.backtest_execution_seconds}: {result['evaluated_matches']:,} historical matches evaluated from {result['from_year']} onward. "
            f"Corner market selections graded: {result.get('corner_market_predictions', 0):,}. "
            f"Pre-match calibration covers 1X2, Double Chance, goals, BTTS and corner markets using earlier dates only "
            f"({result.get('market_calibration', {}).get('minimum_prior_samples', 30)} prior same-bin samples required; "
            f"{result.get('market_calibration', {}).get('prior_strength', 30)} pseudo-sample shrinkage). "
            "Every reported market is benchmarked against a suitable historical baseline. "
            "Sample warnings: below 30 = low; 30–99 = caution; 100+ = adequate. "
            "Overconfidence is flagged only when average predicted probability exceeds the observed-rate 95% Wilson upper bound, with at least 30 samples. "
            "The imported database and production prediction formula were not changed."
            + ml_status
        )

        model_rows = result.get("by_model", [])
        self.backtest_model_table.setRowCount(len(model_rows))
        for row, stats in enumerate(model_rows):
            values = [
                stats["model"], stats["matches"],
                f"{stats['accuracy']:.1%}" if stats.get("accuracy") is not None else "—",
                f"{stats['brier_score']:.4f}" if stats.get("brier_score") is not None else "—",
                f"{stats['log_loss']:.4f}" if stats.get("log_loss") is not None else "—",
            ]
            for column, value in enumerate(values):
                self.backtest_model_table.setItem(row, column, QTableWidgetItem(str(value)))

        calibration_rows = []
        for market_name, bins in result.get("calibration_by_market", {}).items():
            for item in bins:
                if item.get("count", 0):
                    calibration_rows.append((
                        market_name, "Calibrated", item["range"], item["count"],
                        f"{item['mean_probability']:.1%}",
                        f"{item['observed_rate']:.1%}",
                        f"{item.get('signed_gap', 0.0):+.1%}",
                        item.get("sample_size_status", "—"),
                        "OVERCONFIDENT" if item.get("overconfident") else (
                            "No clear overconfidence" if item.get("count", 0) >= 30 else "Insufficient sample"
                        ),
                    ))
        for market_name, bins in result.get("raw_calibration_by_market", {}).items():
            for item in bins:
                if item.get("count", 0):
                    calibration_rows.append((
                        market_name, "Raw", item["range"], item["count"],
                        f"{item['mean_probability']:.1%}",
                        f"{item['observed_rate']:.1%}",
                        f"{item.get('signed_gap', 0.0):+.1%}",
                        item.get("sample_size_status", "—"),
                        "OVERCONFIDENT" if item.get("overconfident") else (
                            "No clear overconfidence" if item.get("count", 0) >= 30 else "Insufficient sample"
                        ),
                    ))
        self.backtest_calibration_table.setRowCount(len(calibration_rows))
        for row, values in enumerate(calibration_rows):
            for column, value in enumerate(values):
                self.backtest_calibration_table.setItem(row, column, QTableWidgetItem(str(value)))

        markets = result.get("by_market", {})
        self.backtest_market_table.setRowCount(len(markets))
        for row, (name, stats) in enumerate(sorted(markets.items())):
            values = [
                name, stats["graded"], stats["correct"],
                f"{stats['selection_accuracy']:.1%}" if stats.get("selection_accuracy") is not None else "—",
                f"{stats['observed_event_rate']:.1%}" if stats.get("observed_event_rate") is not None else "—",
                f"{stats['brier_score']:.4f}" if stats.get("brier_score") is not None else "—",
                f"{stats['raw_brier_score']:.4f}" if stats.get("raw_brier_score") is not None else "—",
                f"{stats['baseline_brier_score']:.4f}" if stats.get("baseline_brier_score") is not None else "—",
                f"{stats['baseline_improvement']:+.4f}" if stats.get("baseline_improvement") is not None else "—",
                stats.get("sample_size_status", "—"),
            ]
            for column, value in enumerate(values):
                self.backtest_market_table.setItem(row, column, QTableWidgetItem(str(value)))

        dc_names = ("Double Chance 1X", "Double Chance X2", "Double Chance 12")
        dc_markets = result.get("by_market", {})
        self.backtest_double_chance_table.setRowCount(
            sum(1 for name in dc_names if name in dc_markets)
        )
        dc_row = 0
        for name in dc_names:
            stats = dc_markets.get(name)
            if not stats:
                continue
            values = [
                name.replace("Double Chance ", ""),
                stats.get("graded", 0),
                f"{stats['observed_event_rate']:.1%}" if stats.get("observed_event_rate") is not None else "—",
                f"{stats['brier_score']:.4f}" if stats.get("brier_score") is not None else "—",
                f"{stats['raw_brier_score']:.4f}" if stats.get("raw_brier_score") is not None else "—",
                f"{stats['baseline_brier_score']:.4f}" if stats.get("baseline_brier_score") is not None else "—",
                f"{stats['baseline_improvement']:+.4f}" if stats.get("baseline_improvement") is not None else "—",
                stats.get("sample_size_status", "—"),
            ]
            for column, value in enumerate(values):
                self.backtest_double_chance_table.setItem(dc_row, column, QTableWidgetItem(str(value)))
            dc_row += 1

        groups = result.get("by_competition_season", [])
        self.backtest_comp_table.setRowCount(len(groups))
        for row, stats in enumerate(groups):
            values = [
                stats["competition_season"], stats["matches"], f"{stats['accuracy']:.1%}",
                f"{stats['brier_score']:.4f}", f"{stats['baseline_brier_score']:.4f}",
                f"{stats['log_loss']:.4f}", f"{stats['baseline_log_loss']:.4f}",
                stats.get("assessment", "—"),
            ]
            for column, value in enumerate(values):
                self.backtest_comp_table.setItem(row, column, QTableWidgetItem(str(value)))

        # Highlight only reasonably sized groups; keep every group visible in the table.
        eligible = [item for item in groups if int(item.get("matches", 0)) >= 100]
        strong = sorted(
            [item for item in eligible if item.get("assessment") == "Beats baseline"],
            key=lambda item: (
                item["brier_score"] - item["baseline_brier_score"],
                item["log_loss"] - item["baseline_log_loss"],
            ),
        )[:5]
        weak = sorted(
            [item for item in eligible if item.get("assessment") == "Needs attention"],
            key=lambda item: (
                item["brier_score"] - item["baseline_brier_score"],
                item["log_loss"] - item["baseline_log_loss"],
            ),
            reverse=True,
        )[:5]
        strong_text = "; ".join(
            f"{item['competition_season']} ({item['matches']} matches, "
            f"{item['accuracy']:.1%} accuracy)"
            for item in strong
        ) or "No competition-season beat the baseline on both metrics."
        weak_text = "; ".join(
            f"{item['competition_season']} ({item['matches']} matches, "
            f"{item['accuracy']:.1%} accuracy)"
            for item in weak
        ) or "No competition-season was worse than the baseline on both metrics."
        mixed_count = sum(1 for item in eligible if item.get("assessment") == "Mixed results")
        diagnostics = result.get("competition_diagnostics", [])
        persistent_weak = [
            item for item in diagnostics
            if item.get("assessment") == "Persistent underperformance"
            and item.get("matches", 0) >= 300
        ]
        persistent_text = "; ".join(
            f"{item['competition']} ({item['seasons_needing_attention']}/{item['eligible_seasons']} eligible seasons)"
            for item in persistent_weak[:8]
        ) or "No persistent underperformance established with the current sample."
        self.backtest_comp_summary.setText(
            f"STRONGEST (beats baseline on both Brier and log loss): {strong_text}\\n"
            f"NEEDS ATTENTION (worse on both): {weak_text}\\n"
            f"PERSISTENT COMPETITION WEAKNESS: {persistent_text}\\n"
            f"Mixed results: {mixed_count} competition-seasons. "
            "Persistent weakness requires at least two eligible seasons and aggregate underperformance; "
            "individual seasons with fewer than 100 matches are not used for this diagnosis."
        )
        self.backtest_methodology.setText(result.get("methodology", ""))

    def refresh_performance(self):
        if not hasattr(self, "market_performance_table"):
            return
        records = self.store.performance_records()
        summary = summarize_performance(records)
        self.performance_saved_card.value_label.setText(str(len(records)))
        self.performance_settled_card.value_label.setText(str(summary["settled_predictions"]))
        accuracy = summary["accuracy"]
        self.performance_accuracy_card.value_label.setText(f"{accuracy:.1%}" if accuracy is not None else "—")
        brier = summary.get("brier_score")
        log_loss = summary.get("log_loss")
        self.performance_brier_card.value_label.setText(f"{brier:.3f}" if brier is not None else "—")
        self.performance_logloss_card.value_label.setText(f"{log_loss:.3f}" if log_loss is not None else "—")

        market_rows = sorted(summary["by_market"].items(), key=lambda item: item[0])
        self.market_performance_table.setRowCount(len(market_rows))
        for row, (name, stats) in enumerate(market_rows):
            values = [name, stats["graded"], stats["correct"],
                      f"{stats['correct'] / stats['graded']:.1%}" if stats["graded"] else "—"]
            for column, value in enumerate(values):
                self.market_performance_table.setItem(row, column, QTableWidgetItem(str(value)))

        daily_rows = sorted(summary["by_day"].items(), reverse=True)
        self.daily_performance_table.setRowCount(len(daily_rows))
        for row, (day, stats) in enumerate(daily_rows):
            values = [
                day, stats["matches"], f"{stats['correct']} / {stats['graded']}",
                f"{stats['correct'] / stats['graded']:.1%}" if stats["graded"] else "—",
                f"{stats['brier_score']:.3f}" if stats.get("brier_score") is not None else "—",
                f"{stats['log_loss']:.3f}" if stats.get("log_loss") is not None else "—",
            ]
            for column, value in enumerate(values):
                self.daily_performance_table.setItem(row, column, QTableWidgetItem(str(value)))

        calibration = summary.get("probability_calibration", {})
        calibration_bins = calibration.get("bins", [])
        self.probability_calibration_table.setRowCount(len(calibration_bins))
        for row, item in enumerate(calibration_bins):
            values = [
                item["range"], item["count"],
                f"{item['mean_probability']:.1%}" if item.get("mean_probability") is not None else "—",
                f"{item['observed_rate']:.1%}" if item.get("observed_rate") is not None else "—",
                f"{item['absolute_gap']:.1%}" if item.get("absolute_gap") is not None else "—",
            ]
            for column, value in enumerate(values):
                self.probability_calibration_table.setItem(row, column, QTableWidgetItem(str(value)))
        ece = calibration.get("expected_calibration_error")
        self.probability_calibration_note.setText(
            "A well-calibrated 70% confidence group should be correct about 70% of the time. "
            f"Current expected calibration error: {ece:.1%} across {calibration.get('graded', 0):,} saved predictions."
            if ece is not None else
            "A well-calibrated 70% confidence group should be correct about 70% of the time. "
            "No saved 1X2 probabilities are available yet."
        )

        model_rows = sorted(summary.get("by_model", {}).items())
        self.model_performance_table.setRowCount(len(model_rows))
        for row, (model_name, stats) in enumerate(model_rows):
            values = [
                model_name, stats["matches"], f"{stats['brier_score']:.3f}",
                f"{stats['log_loss']:.3f}",
            ]
            for column, value in enumerate(values):
                self.model_performance_table.setItem(row, column, QTableWidgetItem(str(value)))


    def prediction_tracker_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("PREDICTION TRACKER & RESULTS CENTRE")
        heading.setStyleSheet("font-size:16px;font-weight:800;color:#168BFF")
        layout.addWidget(heading)
        self.tracker_summary = QLabel("Every individual market generated by a completed real-fixture scan is saved here.")
        self.tracker_summary.setWordWrap(True)
        self.tracker_summary.setStyleSheet("color:#AFC3DF;padding:8px;background:#111D30;border:1px solid #26364D;border-radius:6px")
        layout.addWidget(self.tracker_summary)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Status:"))
        self.tracker_status_filter = QComboBox()
        self.tracker_status_filter.addItems(["All", "PENDING", "WON", "LOST", "VOID"])
        self.tracker_status_filter.currentTextChanged.connect(self.refresh_prediction_tracker)
        controls.addWidget(self.tracker_status_filter)
        controls.addWidget(QLabel("Market:"))
        self.tracker_market_filter = QComboBox()
        self.tracker_market_filter.addItem("All")
        self.tracker_market_filter.currentTextChanged.connect(self.refresh_prediction_tracker)
        controls.addWidget(self.tracker_market_filter, 1)
        self.tracker_check_button = QPushButton("Check Results from API")
        self.tracker_check_button.clicked.connect(self.check_prediction_tracker_results)
        controls.addWidget(self.tracker_check_button)
        layout.addLayout(controls)
        filters = QHBoxLayout()
        filters.addWidget(QLabel("Date range:"))
        self.tracker_period_filter = QComboBox()
        self.tracker_period_filter.addItems(["All time", "Today", "Yesterday", "Last 7 days", "Last 30 days"])
        self.tracker_period_filter.currentTextChanged.connect(self.refresh_prediction_tracker)
        filters.addWidget(self.tracker_period_filter)
        self.tracker_search = QLineEdit()
        self.tracker_search.setPlaceholderText("Search team, competition or selection…")
        self.tracker_search.textChanged.connect(self.refresh_prediction_tracker)
        filters.addWidget(self.tracker_search, 2)
        filters.addWidget(QLabel("Minimum probability:"))
        self.tracker_min_probability = QSpinBox()
        self.tracker_min_probability.setRange(0, 100)
        self.tracker_min_probability.setSuffix("%")
        self.tracker_min_probability.valueChanged.connect(self.refresh_prediction_tracker)
        filters.addWidget(self.tracker_min_probability)
        layout.addLayout(filters)
        self.tracker_table = QTableWidget(0, 9)
        self.tracker_table.setHorizontalHeaderLabels(["Saved", "Kickoff", "Competition", "Fixture", "Market", "Selection", "Probability", "Reliability", "Result"])
        self.tracker_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tracker_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tracker_table.setAlternatingRowColors(True)
        self.tracker_table.verticalHeader().setVisible(False)
        self.tracker_table.setMinimumHeight(360)
        self.tracker_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tracker_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tracker_table.horizontalHeader().setStretchLastSection(True)
        enable_table_copy(self.tracker_table)
        layout.addWidget(self.tracker_table, 1)
        self.refresh_prediction_tracker()
        return page

    def refresh_prediction_tracker(self, *_):
        if not hasattr(self, "tracker_table"):
            return
        summary = self.prediction_tracker.summary()
        accuracy = "—" if summary["accuracy"] is None else "{:.1%}".format(summary["accuracy"])
        self.tracker_summary.setText(
            "Saved market predictions: {total:,} • Pending: {pending:,} • WON: {won:,} • LOST: {lost:,} • VOID: {void:,} • Settled-selection accuracy: {accuracy}. Pending and void records are excluded.".format(
                total=summary["total"], pending=summary["pending"], won=summary["won"],
                lost=summary["lost"], void=summary["void"], accuracy=accuracy
            )
        )
        selected_market = self.tracker_market_filter.currentText() if self.tracker_market_filter.count() else "All"
        categories = sorted({row["market_category"] for row in self.prediction_tracker.records(limit=10000)})
        self.tracker_market_filter.blockSignals(True)
        self.tracker_market_filter.clear()
        self.tracker_market_filter.addItem("All")
        self.tracker_market_filter.addItems(categories)
        self.tracker_market_filter.setCurrentIndex(max(0, self.tracker_market_filter.findText(selected_market)))
        self.tracker_market_filter.blockSignals(False)
        status = self.tracker_status_filter.currentText() if hasattr(self, "tracker_status_filter") else "All"
        market = self.tracker_market_filter.currentText() if hasattr(self, "tracker_market_filter") else "All"
        period = self.tracker_period_filter.currentText() if hasattr(self, "tracker_period_filter") else "All time"
        now_local = datetime.now().astimezone()
        today_start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        created_after = created_before = None
        if period == "Today":
            created_after = today_start.astimezone(timezone.utc).isoformat()
        elif period == "Yesterday":
            created_after = (today_start - timedelta(days=1)).astimezone(timezone.utc).isoformat()
            created_before = today_start.astimezone(timezone.utc).isoformat()
        elif period == "Last 7 days":
            created_after = (now_local - timedelta(days=7)).astimezone(timezone.utc).isoformat()
        elif period == "Last 30 days":
            created_after = (now_local - timedelta(days=30)).astimezone(timezone.utc).isoformat()
        search = self.tracker_search.text().strip() if hasattr(self, "tracker_search") else ""
        minimum_probability = (self.tracker_min_probability.value() / 100.0) if hasattr(self, "tracker_min_probability") else 0.0
        rows = self.prediction_tracker.records(
            status=status, market=market, limit=2000, search=search,
            min_probability=minimum_probability, created_after=created_after,
            created_before=created_before,
        )
        self.tracker_table.setRowCount(len(rows))
        for row_index, record in enumerate(rows):
            saved = (record.get("created_at_utc") or "")[:16].replace("T", " ")
            kickoff = str(record.get("kickoff_utc") or "")[:16].replace("T", " ")
            values = [
                saved, kickoff, record.get("competition", ""),
                "{} vs {}".format(record.get("home_team", ""), record.get("away_team", "")),
                record.get("market_category", ""), record.get("selection", ""),
                "{:.1%}".format(float(record.get("probability") or 0)),
                record.get("reliability", ""),
                record.get("result_status", "PENDING") + (" • " + str(record.get("actual_value")) if record.get("actual_value") is not None else ""),
            ]
            for column, value in enumerate(values):
                self.tracker_table.setItem(row_index, column, QTableWidgetItem(str(value)))
        self.tracker_table.resizeColumnsToContents()
        self.tracker_table.setColumnWidth(3, 230)
        self.tracker_table.setColumnWidth(8, 150)

    def check_prediction_tracker_results(self):
        key = self.get_api_key()
        if not key:
            QMessageBox.information(self, "API key needed", "Set your API-Football key before checking tracker results.")
            return
        pending = self.prediction_tracker.pending_fixtures()
        if not pending:
            self.tracker_summary.setText("No pending market predictions need result checks.")
            return
        checked = settled = 0
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.tracker_check_button.setEnabled(False)
        try:
            for item in pending:
                fixture_id = int(item["fixture_id"])
                match = fetch_fixture_by_id(fixture_id, api_key=key)
                checked += 1
                if not match:
                    continue
                fixture = match.get("fixture") or {}
                status = (fixture.get("status") or {}).get("short")
                goals = match.get("goals") or {}
                home_goals, away_goals = goals.get("home"), goals.get("away")
                home_corners = away_corners = None
                if item.get("needs_corners") and status in {"FT", "AET", "PEN"}:
                    try:
                        stats = fetch_fixture_corner_statistics(fixture_id, api_key=key)
                        teams = match.get("teams") or {}
                        home_id = (teams.get("home") or {}).get("id")
                        away_id = (teams.get("away") or {}).get("id")
                        home_corners = stats.get(str(home_id), stats.get(home_id))
                        away_corners = stats.get(str(away_id), stats.get(away_id))
                    except (ApiFootballError, AttributeError, TypeError):
                        pass
                settled += self.prediction_tracker.settle_fixture(
                    fixture_id, status, home_goals, away_goals,
                    home_corners=home_corners, away_corners=away_corners,
                    result_payload=match,
                )
        except ApiFootballError as exc:
            self.tracker_summary.setText("Result check stopped: " + str(exc))
            QMessageBox.warning(self, "Tracker result check", str(exc))
        finally:
            QApplication.restoreOverrideCursor()
            self.tracker_check_button.setEnabled(True)
            self.update_api_status()
        self.refresh_prediction_tracker()
        self.tracker_summary.setText(
            self.tracker_summary.text() + " • Checked {} fixtures; settled {} market selections. Markets missing required statistics remain Pending.".format(checked, settled)
        )

    def refresh_history(self):
        if not hasattr(self, "table"): return
        rows = self.store.history(); self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            score = (f"{row[7]} - {row[8]}" if row[7] is not None and row[8] is not None else "—")
            record = row[9] or "—"
            if record != "—":
                record = json.loads(record)
                record = f"{record.get('correct', 0)}/{record.get('graded', 0)} markets"
            vals = [row[0].replace("T", " ")[:19], row[1], row[2], row[3],
                    f"{row[4]:.2f}", f"{row[5]:.2f}", row[6], score, record]
            for j, value in enumerate(vals): self.table.setItem(i, j, QTableWidgetItem(str(value)))
        self.refresh_performance()
        self.refresh_dashboard()

    def refresh_match_results(self):
        key = self.get_api_key()
        if not key:
            QMessageBox.information(self, "API key needed", "Set your API-Football key before checking results.")
            return
        pending = self.store.pending_predictions()
        if not pending:
            self.settlement_message.setText("No linked pending real-match predictions need checking.")
            return
        checked = settled = 0
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for prediction_id, fixture_id, markets_json in pending:
                match = fetch_fixture_by_id(fixture_id, api_key=key)
                checked += 1
                if not match:
                    continue
                status = ((match.get("fixture") or {}).get("status") or {}).get("short")
                if status not in {"FT", "AET", "PEN"}:
                    continue
                goals = match.get("goals") or {}
                home_goals, away_goals = goals.get("home"), goals.get("away")
                if home_goals is None or away_goals is None:
                    continue
                saved_markets = json.loads(markets_json)
                home_corners = away_corners = None
                if saved_markets.get("corners"):
                    try:
                        corner_stats = fetch_fixture_corner_statistics(fixture_id, api_key=key)
                        match_teams = match.get("teams") or {}
                        home_id = (match_teams.get("home") or {}).get("id")
                        away_id = (match_teams.get("away") or {}).get("id")
                        home_corners = corner_stats.get(str(home_id), corner_stats.get(home_id))
                        away_corners = corner_stats.get(str(away_id), corner_stats.get(away_id))
                    except ApiFootballError:
                        pass
                outcomes = settle_markets(
                    saved_markets, home_goals, away_goals,
                    home_corners=home_corners, away_corners=away_corners
                )
                self.store.settle_prediction(prediction_id, home_goals, away_goals, outcomes)
                settled += 1
        except ApiFootballError as exc:
            self.settlement_message.setText(str(exc))
            QMessageBox.warning(self, "Result check", str(exc))
            return
        except sqlite3.Error as exc:
            self.settlement_message.setText(f"Could not save a result: {exc}")
            QMessageBox.warning(self, "Result check", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.update_api_status()
        self.refresh_history()
        self.settlement_message.setText(
            f"Checked {checked} linked predictions; settled {settled}. "
            "Matches not yet finished remain Pending."
        )


def enable_text_selection(root):
    """Make every label in a window/dialog selectable with mouse and keyboard."""
    flags = (
        Qt.TextInteractionFlag.TextSelectableByMouse
        | Qt.TextInteractionFlag.TextSelectableByKeyboard
    )
    for label in root.findChildren(QLabel):
        label.setTextInteractionFlags(flags)


def enable_table_copy(table):
    """Allow selecting individual table cells and copying them with Ctrl+C."""
    def copy_selected_cells():
        indexes = table.selectedIndexes()
        if not indexes:
            return
        rows = {}
        for index in indexes:
            rows.setdefault(index.row(), {})[index.column()] = index.data() or ""
        text = "\\n".join(
            "\\t".join(rows[row].get(column, "") for column in range(table.columnCount()))
            for row in sorted(rows)
        )
        QApplication.clipboard().setText(text)

    shortcut = QShortcut(QKeySequence.StandardKey.Copy, table)
    shortcut.activated.connect(copy_selected_cells)
    table._copy_shortcut = shortcut


def main():
    app = QApplication(sys.argv); app.setApplicationName(APP_NAME)
    window = MainWindow(); window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
