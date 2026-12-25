"""SQLite log of every inspection. The app shows each visitor only their own."""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "inspections.db"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source TEXT NOT NULL,
            visitor TEXT,
            filename TEXT NOT NULL,
            defects TEXT NOT NULL,
            threshold REAL NOT NULL,
            top_confidence REAL,
            verdict TEXT NOT NULL CHECK (verdict IN ('PASS', 'FAIL')),
            duration_ms REAL NOT NULL
        )"""
    )
    return conn


def _hash(visitor_id):
    """Store a hash, so the database never holds a usable visitor ID."""
    return hashlib.sha256(visitor_id.encode()).hexdigest() if visitor_id else None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_inspection(created_at, source, visitor_id, filename, defects, threshold, verdict, duration_ms):
    """Save one inspection and return its row id. Defects are stored as JSON."""
    top = max((d["confidence"] for d in defects), default=None)
    conn = _connect()
    try:
        with conn:
            return conn.execute(
                "INSERT INTO inspections (created_at, source, visitor, filename, defects, "
                "threshold, top_confidence, verdict, duration_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (created_at, source, _hash(visitor_id), filename, json.dumps(defects),
                 threshold, top, verdict, duration_ms),
            ).lastrowid
    finally:
        conn.close()


def get_history(visitor_id, limit=50):
    """Return one visitor's inspections, newest first."""
    if not visitor_id:
        return []
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, created_at, filename, defects, threshold, top_confidence, verdict "
            "FROM inspections WHERE visitor = ? ORDER BY id DESC LIMIT ?",
            (_hash(visitor_id), limit),
        ).fetchall()
        return [{**dict(row), "defects": json.loads(row["defects"])} for row in rows]
    finally:
        conn.close()
