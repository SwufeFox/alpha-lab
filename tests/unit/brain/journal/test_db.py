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


def test_init_db_creates_revision_table_index_and_triggers(tmp_path):
    """init_db creates journal_state, idx_alphas_status, and submitted revision triggers."""
    from alphalab.brain.journal.db import init_db

    db_path = tmp_path / "alphas.db"
    conn = init_db(db_path)
    try:
        row = conn.execute(
            "SELECT id, submitted_pnl_rev FROM journal_state"
        ).fetchall()
        assert row == [(1, 0)]

        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert "idx_alphas_status" in indexes

        triggers = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger'"
            ).fetchall()
        }
        assert {
            "trg_alphas_submitted_rev_insert",
            "trg_alphas_submitted_rev_update",
            "trg_alphas_submitted_rev_delete",
            "trg_versions_submitted_rev_insert",
            "trg_versions_submitted_rev_update",
            "trg_versions_submitted_rev_delete",
        }.issubset(triggers)
    finally:
        conn.close()


def test_init_db_migrates_legacy_database_without_data_loss(tmp_path):
    """init_db upgrades a pre-revision legacy DB missing submitted_version_id and installs triggers."""
    from alphalab.brain.journal.db import init_db

    db_path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(db_path)
    legacy.executescript(
        """
        CREATE TABLE alphas (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT,
            tags TEXT,
            status TEXT DEFAULT 'draft',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE versions (
            id TEXT PRIMARY KEY,
            alpha_id TEXT NOT NULL REFERENCES alphas(id),
            version_num INTEGER NOT NULL,
            expression TEXT NOT NULL,
            sharpe REAL,
            turnover REAL,
            fitness REAL,
            returns REAL,
            drawdown REAL,
            pnl_data TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(alpha_id, version_num)
        );
        INSERT INTO alphas (id, name, status) VALUES ('a1', 'Legacy Alpha', 'submitted');
        INSERT INTO versions (id, alpha_id, version_num, expression, sharpe, pnl_data)
            VALUES ('a1-v1', 'a1', 1, 'close', 1.4, '[{"date":"2024-01-02","ret":0.01}]');
        """
    )
    legacy.close()

    conn = init_db(db_path)
    try:
        assert conn.execute("SELECT name FROM alphas WHERE id = 'a1'").fetchone() == ("Legacy Alpha",)
        assert conn.execute("SELECT submitted_pnl_rev FROM journal_state WHERE id = 1").fetchone() == (0,)
        # Verify trigger fires after migration
        conn.execute("UPDATE versions SET sharpe = 2.0 WHERE id = 'a1-v1'")
        conn.commit()
        assert conn.execute("SELECT submitted_pnl_rev FROM journal_state WHERE id = 1").fetchone() == (1,)
    finally:
        conn.close()

    # Calling init_db again must not reset submitted_pnl_rev
    conn2 = init_db(db_path)
    try:
        assert conn2.execute("SELECT submitted_pnl_rev FROM journal_state WHERE id = 1").fetchone() == (1,)
    finally:
        conn2.close()


