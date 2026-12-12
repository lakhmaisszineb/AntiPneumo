"""SQLite persistence for experiments and their per-round metrics."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DB_PATH = ROOT / "data" / "antipneumo.sqlite3"
_lock = threading.RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize():
    with _lock, connect() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, status TEXT NOT NULL, current_round INTEGER NOT NULL DEFAULT 0,
                total_rounds INTEGER NOT NULL, started_at TEXT, finished_at TEXT,
                config_json TEXT NOT NULL, error TEXT, logs TEXT NOT NULL DEFAULT '',
                stop_requested INTEGER NOT NULL DEFAULT 0, test_metrics_json TEXT
            );
            CREATE TABLE IF NOT EXISTS round_metrics (
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                round_id INTEGER NOT NULL, metrics_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY (run_id, round_id)
            );
        """)


def create_run(run_id: str, total_rounds: int, config: dict):
    initialize()
    with _lock, connect() as db:
        db.execute("BEGIN IMMEDIATE")
        active = db.execute("SELECT run_id FROM runs WHERE status IN ('pending','running') LIMIT 1").fetchone()
        if active:
            raise RuntimeError(f"An experiment is already active: {active['run_id']}")
        db.execute("INSERT INTO runs(run_id,status,total_rounds,config_json,logs) VALUES(?,?,?,?,?)",
                   (run_id, "pending", total_rounds, json.dumps(config), ""))


def update_run(run_id: str, **values):
    allowed = {"status", "current_round", "started_at", "finished_at", "error", "logs", "test_metrics_json"}
    if set(values) - allowed:
        raise ValueError("Invalid run fields")
    if not values:
        return
    assignments = ",".join(f"{field}=?" for field in values)
    with _lock, connect() as db:
        db.execute(f"UPDATE runs SET {assignments} WHERE run_id=?", (*values.values(), run_id))


def append_log(run_id: str, message: str):
    with _lock, connect() as db:
        db.execute("UPDATE runs SET logs=logs || ? WHERE run_id=?", (message[-4000:] + "\n", run_id))


def save_round(run_id: str, round_id: int, metrics: dict):
    with _lock, connect() as db:
        db.execute("INSERT OR REPLACE INTO round_metrics(run_id,round_id,metrics_json,created_at) VALUES(?,?,?,?)",
                   (run_id, round_id, json.dumps(metrics), now()))
        db.execute("UPDATE runs SET current_round=? WHERE run_id=?", (round_id, run_id))


def request_stop(run_id: str):
    with _lock, connect() as db:
        cursor = db.execute("UPDATE runs SET stop_requested=1 WHERE run_id=? AND status IN ('pending','running')", (run_id,))
        return cursor.rowcount > 0


def stop_requested(run_id: str):
    with connect() as db:
        row = db.execute("SELECT stop_requested FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return bool(row and row[0])


def get_run(run_id: str):
    initialize()
    with connect() as db:
        row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        raw_test_metrics = result.pop("test_metrics_json")
        result["test_metrics"] = json.loads(raw_test_metrics) if raw_test_metrics else None
        result["stop_requested"] = bool(result["stop_requested"])
        result["metrics"] = [json.loads(item["metrics_json"]) for item in db.execute(
            "SELECT metrics_json FROM round_metrics WHERE run_id=? ORDER BY round_id", (run_id,))]
        return result


def list_runs(limit: int = 100):
    initialize()
    with connect() as db:
        ids = [row[0] for row in db.execute("SELECT run_id FROM runs ORDER BY rowid DESC LIMIT ?", (limit,))]
    return [get_run(run_id) for run_id in ids]


def run_summaries():
    return [{key: item[key] for key in ("run_id", "status", "current_round", "total_rounds", "started_at", "finished_at", "error")}
            for item in list_runs()]
