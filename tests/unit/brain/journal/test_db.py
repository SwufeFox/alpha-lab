"""Tests for database schema and connection."""
import sqlite3
from pathlib import Path
import pytest


def test_init_db_creates_tables(tmp_path):
    """init_db creates alphas, versions, correlations tables."""
    from alphalab.brain.journal.db import init_db

    db_path = tmp_path / "alphas.db"
    conn = init_db(db_path)

    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = [row[0] for row in cursor.fetchall()]

    assert "alphas" in tables
    assert "versions" in tables
    assert "correlations" in tables
    conn.close()


def test_init_db_idempotent(tmp_path):
    """init_db can be called multiple times safely."""
    from alphalab.brain.journal.db import init_db

    db_path = tmp_path / "alphas.db"
    conn1 = init_db(db_path)
    conn1.close()

    conn2 = init_db(db_path)
    cursor = conn2.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]
    assert len(tables) >= 3
    conn2.close()


def test_connect_db_enables_foreign_keys_without_ddl(tmp_path, monkeypatch):
    """connect_db and init_db(initialize=False) skip git check/DDL and enable foreign keys."""
    import alphalab.brain.journal.db as db_module

    db_path = tmp_path / "alphas.db"
    conn = db_module.init_db(db_path)
    conn.close()

    def fail_git_check(*_args, **_kwargs):
        raise AssertionError("refuse_inside_git should not be called when initialize=False")

    monkeypatch.setattr(db_module, "refuse_inside_git", fail_git_check)

    for fast_conn in (db_module.connect_db(db_path), db_module.init_db(db_path, initialize=False)):
        try:
            fk = fast_conn.execute("PRAGMA foreign_keys").fetchone()[0]
            assert fk == 1
        finally:
            fast_conn.close()

