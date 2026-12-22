"""Database schema and connection management."""
import os
import sqlite3
from pathlib import Path

from alphalab.utils.private import refuse_inside_git, sqlite_write_paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS alphas (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    tags TEXT,
    status TEXT DEFAULT 'draft',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    submitted_version_id TEXT
);

CREATE TABLE IF NOT EXISTS versions (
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
    universe TEXT,
    start_date TEXT,
    end_date TEXT,
    UNIQUE(alpha_id, version_num)
);

CREATE TABLE IF NOT EXISTS correlations (
    new_alpha_id TEXT NOT NULL,
    exist_alpha_id TEXT NOT NULL,
    corr REAL NOT NULL,
    new_sharpe REAL NOT NULL,
    exist_sharpe REAL NOT NULL,
    improvement REAL NOT NULL,
    passed INTEGER NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (new_alpha_id, exist_alpha_id)
);

CREATE INDEX IF NOT EXISTS idx_correlations_new ON correlations(new_alpha_id);
CREATE INDEX IF NOT EXISTS idx_correlations_exist ON correlations(exist_alpha_id);
CREATE INDEX IF NOT EXISTS idx_versions_alpha ON versions(alpha_id);
"""


def connect_db(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection to an initialized database with foreign keys enabled."""
    # SQLite treats an empty name as an anonymous database whose storage it chooses.
    name = os.fspath(db_path) or ":memory:"
    conn = sqlite3.connect(name)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | str, *, initialize: bool = True) -> sqlite3.Connection:
    """
    Initialize database with schema.

    Args:
        db_path: Path to SQLite database file
        initialize: When False, skip git-path check, DDL script, and schema inspection

    Returns:
        Open connection to database
    """
    if not initialize:
        return connect_db(db_path)
    # SQLite treats an empty name as an anonymous database whose storage it chooses.
    name = os.fspath(db_path) or ":memory:"
    if name != ":memory:":
        path = Path(name)
        refuse_inside_git(sqlite_write_paths(path), "the alpha journal")
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect_db(name)
    conn.executescript(SCHEMA)
    extensions = {
        "alphas": ("submitted_version_id",),
        "versions": ("universe", "start_date", "end_date"),
    }
    if any(not set(names).issubset(_columns(conn, table)) for table, names in extensions.items()):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            for table, names in extensions.items():
                present = _columns(conn, table)
                for name in names:
                    if name not in present:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} TEXT")
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
