"""Alpha repository for database operations."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from alphalab.brain.journal.db import connect_db, init_db
from alphalab.brain.journal.models import Alpha, Correlation, SubmittedPnl, Version

SubmittedFingerprint = tuple[str, int]


class AlphaRepository:
    """Repository for alpha CRUD operations."""

    def __init__(self, db_path: Path | str, *, initialize: bool = True):
        """
        Initialize repository.

        Args:
            db_path: Path to SQLite database file
            initialize: Run schema DDL and migration checks when True
        """
        self._conn = init_db(db_path) if initialize else connect_db(db_path)
        self._conn.row_factory = sqlite3.Row
        self._tx_start_changes: int | None = None

    def close(self):
        """Close database connection."""
        self._conn.close()

    @property
    def has_uncommitted_writes(self) -> bool:
        """True when this connection has uncommitted SQLite changes in an open transaction."""
        if not self._conn.in_transaction:
            return False
        if self._tx_start_changes is None:
            return True
        return self._conn.total_changes != self._tx_start_changes

    @contextmanager
    def writing(self):
        """Serialize an operation that reads and then writes the journal."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._tx_start_changes = self._conn.total_changes
            try:
                yield
            finally:
                self._tx_start_changes = None

    def create_alpha(self, alpha: Alpha) -> None:
        """Insert new alpha."""
        self._conn.execute(
            """
            INSERT INTO alphas (id, name, category, tags, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                alpha.id,
                alpha.name,
                alpha.category,
                json.dumps(alpha.tags),
                alpha.status,
            ),
        )
        self._conn.commit()

    def get_alpha(self, alpha_id: str) -> Alpha | None:
        """Get alpha by id."""
        row = self._conn.execute(
            "SELECT * FROM alphas WHERE id = ?", (alpha_id,)
        ).fetchone()

        if row is None:
            return None

        return self._alpha_from_row(row)

    @staticmethod
    def _alpha_from_row(row: sqlite3.Row) -> Alpha:
        return Alpha(
            id=row["id"],
            name=row["name"],
            category=row["category"],
            tags=json.loads(row["tags"]) if row["tags"] else [],
            status=row["status"],
        )

    def list_alphas(self) -> list[Alpha]:
        rows = self._conn.execute("SELECT * FROM alphas ORDER BY lower(name), id")
        return [self._alpha_from_row(row) for row in rows]

    def get_alpha_names(self) -> dict[str, str]:
        """Return a lightweight id-to-name mapping for all alphas."""
        rows = self._conn.execute("SELECT id, name FROM alphas")
        return {row[0]: row[1] for row in rows}

    def update_metadata(self, alpha_id: str, changes: dict) -> Alpha | None:
        fields = [name for name in ("name", "category", "tags") if name in changes]
        if not fields:
            return self.get_alpha(alpha_id)
        values = [json.dumps(changes[name]) if name == "tags" else changes[name] for name in fields]
        setters = ", ".join(f"{name} = ?" for name in fields)
        with self._conn:
            row = self._conn.execute(
                f"UPDATE alphas SET {setters}, updated_at = CURRENT_TIMESTAMP WHERE id = ? RETURNING *",
                (*values, alpha_id),
            ).fetchone()
        return None if row is None else self._alpha_from_row(row)

    def create_version(self, version: Version) -> None:
        """Insert new version."""
        self._conn.execute(
            """
            INSERT INTO versions (id, alpha_id, version_num, expression,
                                  sharpe, turnover, fitness, returns, drawdown, pnl_data,
                                  universe, start_date, end_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version.id,
                version.alpha_id,
                version.version_num,
                version.expression,
                version.sharpe,
                version.turnover,
                version.fitness,
                version.returns,
                version.drawdown,
                json.dumps(version.pnl_data) if version.pnl_data else None,
                version.universe,
                version.start_date,
                version.end_date,
            ),
        )
        self._conn.commit()

    def append_version(
        self, alpha_id: str, expression: str, universe: str, start_date: str, end_date: str,
    ) -> Version | None:
        """Assign the next number and insert under the same database write lock."""
        with self.writing():
            if self.get_alpha(alpha_id) is None:
                return None
            number = self._conn.execute(
                "SELECT COALESCE(MAX(version_num), 0) + 1 FROM versions WHERE alpha_id = ?", (alpha_id,),
            ).fetchone()[0]
            row = self._conn.execute(
                """INSERT INTO versions (id, alpha_id, version_num, expression, universe, start_date, end_date)
                   VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING *""",
                (f"{alpha_id}-v{number}", alpha_id, number, expression, universe, start_date, end_date),
            ).fetchone()
            return self._version_from_row(row)

    def list_versions(self, alpha_id: str, include_pnl: bool = True) -> list[Version]:
        if include_pnl:
            rows = self._conn.execute(
                "SELECT * FROM versions WHERE alpha_id = ? ORDER BY version_num DESC",
                (alpha_id,),
            )
            return [self._version_from_row(row) for row in rows]
        rows = self._conn.execute(
            """
            SELECT id, alpha_id, version_num, expression,
                   sharpe, turnover, fitness, returns, drawdown,
                   created_at, universe, start_date, end_date
            FROM versions
            WHERE alpha_id = ?
            ORDER BY version_num DESC
            """,
            (alpha_id,),
        )
        return [self._version_from_row(row, include_pnl=False) for row in rows]

    def latest_version(self, alpha_id: str, include_pnl: bool = True) -> Version | None:
        if include_pnl:
            row = self._conn.execute(
                "SELECT * FROM versions WHERE alpha_id = ? ORDER BY version_num DESC LIMIT 1",
                (alpha_id,),
            ).fetchone()
            return None if row is None else self._version_from_row(row)
        row = self._conn.execute(
            """
            SELECT id, alpha_id, version_num, expression,
                   sharpe, turnover, fitness, returns, drawdown,
                   created_at, universe, start_date, end_date
            FROM versions
            WHERE alpha_id = ?
            ORDER BY version_num DESC
            LIMIT 1
            """,
            (alpha_id,),
        ).fetchone()
        return None if row is None else self._version_from_row(row, include_pnl=False)

    def get_version(self, version_id: str) -> Version | None:
        """Get version by id."""
        row = self._conn.execute(
            "SELECT * FROM versions WHERE id = ?", (version_id,)
        ).fetchone()

        if row is None:
            return None

        return self._version_from_row(row)

    @staticmethod
    def _version_from_row(row: sqlite3.Row, *, include_pnl: bool = True) -> Version:
        return Version(
            id=row["id"],
            alpha_id=row["alpha_id"],
            version_num=row["version_num"],
            expression=row["expression"],
            sharpe=row["sharpe"],
            turnover=row["turnover"],
            fitness=row["fitness"],
            returns=row["returns"],
            drawdown=row["drawdown"],
            pnl_data=json.loads(row["pnl_data"]) if include_pnl and row["pnl_data"] else None,
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            universe=row["universe"],
            start_date=row["start_date"],
            end_date=row["end_date"],
        )

    def get_submitted(self) -> list[Version]:
        """Get the designated submitted versions, including submissions from earlier journals."""
        rows = self._conn.execute(
            """
            SELECT v.* FROM versions v
            JOIN alphas a ON v.alpha_id = a.id
            WHERE a.status = 'submitted'
              AND (a.submitted_version_id IS NULL OR v.id = a.submitted_version_id)
            ORDER BY v.created_at DESC
            """
        ).fetchall()

        return [self._version_from_row(row) for row in rows]

    def get_submitted_pnl(self) -> list[SubmittedPnl]:
        """Get lightweight submitted version projections for correlation indexing."""
        rows = self._conn.execute(
            """
            SELECT v.id, v.alpha_id, v.sharpe, v.pnl_data
            FROM versions v
            JOIN alphas a ON v.alpha_id = a.id
            WHERE a.status = 'submitted'
              AND (a.submitted_version_id IS NULL OR v.id = a.submitted_version_id)
            ORDER BY v.created_at DESC
            """
        ).fetchall()

        return [
            SubmittedPnl(
                id=row["id"],
                alpha_id=row["alpha_id"],
                sharpe=row["sharpe"],
                pnl_data=json.loads(row["pnl_data"]) if row["pnl_data"] else None,
            )
            for row in rows
        ]

    def get_submitted_fingerprint(
        self,
    ) -> SubmittedFingerprint:
        """Get the (epoch, revision) pair for submitted PnL state in O(1) time."""
        row = self._conn.execute(
            "SELECT epoch, submitted_pnl_rev FROM journal_state WHERE id = 1"
        ).fetchone()
        if row is None or not row[0]:
            raise RuntimeError("journal_state row is missing or uninitialized")
        return (str(row[0]), int(row[1]))

    def get_submitted_snapshot(
        self,
        cached_fingerprint: SubmittedFingerprint | None = None,
    ) -> tuple[SubmittedFingerprint, list[SubmittedPnl] | None]:
        """Read fingerprint and (on mismatch) submitted PnL from a single consistent SQLite snapshot."""
        started = not self._conn.in_transaction
        if started:
            self._conn.execute("BEGIN DEFERRED")
        try:
            fingerprint = self.get_submitted_fingerprint()
            if cached_fingerprint is not None and fingerprint == cached_fingerprint:
                return fingerprint, None
            return fingerprint, self.get_submitted_pnl()
        finally:
            if started and self._conn.in_transaction:
                self._conn.rollback()

    def record_submission(self, version: Version, correlations: list[Correlation]) -> None:
        """Store the evaluated version, correlation checks and submission status in a write transaction."""
        self._conn.execute(
            """UPDATE versions SET sharpe = ?, turnover = ?, fitness = ?, returns = ?, drawdown = ?, pnl_data = ?
               WHERE id = ?""",
            (version.sharpe, version.turnover, version.fitness, version.returns, version.drawdown,
             json.dumps(version.pnl_data, allow_nan=False), version.id),
        )
        self._conn.execute("DELETE FROM correlations WHERE new_alpha_id = ?", (version.id,))
        self._write_correlations(correlations)
        self._conn.execute(
            """UPDATE alphas SET status = 'submitted', submitted_version_id = ?, updated_at = CURRENT_TIMESTAMP
               WHERE id = ?""",
            (version.id, version.alpha_id),
        )

    def submit_alpha(self, alpha_id: str, correlations: list[Correlation]) -> None:
        """Mark alpha as submitted and insert correlations."""
        self._conn.execute(
            "UPDATE alphas SET status = 'submitted', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (alpha_id,),
        )
        self.insert_correlations(correlations)
        self._conn.commit()

    def insert_correlations(self, correlations: list[Correlation]) -> None:
        """Insert correlation records."""
        self._write_correlations(correlations)
        self._conn.commit()

    def _write_correlations(self, correlations: list[Correlation]) -> None:
        for c in correlations:
            self._conn.execute(
                """
                INSERT INTO correlations
                    (new_alpha_id, exist_alpha_id, corr, new_sharpe, exist_sharpe, improvement, passed)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c.new_alpha_id,
                    c.exist_alpha_id,
                    c.corr,
                    c.new_sharpe,
                    c.exist_sharpe,
                    c.improvement,
                    1 if c.passed else 0,
                ),
            )

    def get_correlations(self, version_id: str) -> list[Correlation]:
        """Get all correlations involving this version."""
        rows = self._conn.execute(
            """
            SELECT * FROM correlations
            WHERE new_alpha_id = ? OR exist_alpha_id = ?
            """,
            (version_id, version_id),
        ).fetchall()

        return [
            Correlation(
                new_alpha_id=r["new_alpha_id"],
                exist_alpha_id=r["exist_alpha_id"],
                corr=r["corr"],
                new_sharpe=r["new_sharpe"],
                exist_sharpe=r["exist_sharpe"],
                improvement=r["improvement"],
                passed=bool(r["passed"]),
            )
            for r in rows
        ]

    def _delete_alpha_rows(self, alpha_id: str) -> bool:
        self._conn.execute(
            """DELETE FROM correlations
               WHERE new_alpha_id IN (SELECT id FROM versions WHERE alpha_id = ?)
                  OR exist_alpha_id IN (SELECT id FROM versions WHERE alpha_id = ?)""",
            (alpha_id, alpha_id),
        )
        self._conn.execute("DELETE FROM versions WHERE alpha_id = ?", (alpha_id,))
        return self._conn.execute("DELETE FROM alphas WHERE id = ?", (alpha_id,)).rowcount != 0

    def delete_alpha(self, alpha_id: str) -> bool:
        """Delete alpha, versions and correlations as one operation."""
        if self._conn.in_transaction:
            return self._delete_alpha_rows(alpha_id)
        with self.writing():
            return self._delete_alpha_rows(alpha_id)
