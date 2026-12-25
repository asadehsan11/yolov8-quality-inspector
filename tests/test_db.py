"""Visitors only see their own inspections."""
import sqlite3

from src import db


def log(visitor, filename):
    return db.log_inspection(db.now(), "app", visitor, filename, [], 0.25, "PASS", 1.0)


def test_history_is_private_to_each_visitor():
    log("visitor-a", "a.png")
    log("visitor-b", "b.png")
    log(None, "from-the-api.png")
    assert [r["filename"] for r in db.get_history("visitor-a")] == ["a.png"]
    assert db.get_history("someone-else") == db.get_history("") == db.get_history(None) == []


def test_visitor_id_is_not_stored_in_plain_text():
    log("visitor-a", "a.png")
    conn = sqlite3.connect(db.DB_PATH)
    stored = conn.execute("SELECT visitor FROM inspections").fetchone()[0]
    conn.close()
    assert stored != "visitor-a"
