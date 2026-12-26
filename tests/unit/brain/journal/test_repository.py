"""Tests for alpha repository."""
import json
import pytest


@pytest.fixture
def repo(tmp_path):
    """Create repository with temp database."""
    from alphalab.brain.journal.repository import AlphaRepository

    db_path = tmp_path / "alphas.db"
    return AlphaRepository(db_path)


def test_create_alpha(repo):
    """create_alpha inserts new alpha."""
    from alphalab.brain.journal.models import Alpha

    alpha = Alpha(id="test_01", name="Test Alpha")
    repo.create_alpha(alpha)

    result = repo.get_alpha("test_01")
    assert result is not None
    assert result.name == "Test Alpha"
    assert result.status == "draft"


def test_create_version(repo):
    """create_version inserts new version."""
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="test_01", name="Test"))

    version = Version(
        id="test_01-v1",
        alpha_id="test_01",
        version_num=1,
        expression="rank(close)",
        sharpe=1.5,
        pnl_data=[{"date": "2024-01-01", "ret": 0.01}],
    )
    repo.create_version(version)

    result = repo.get_version("test_01-v1")
    assert result is not None
    assert result.sharpe == 1.5
    assert result.pnl_data == [{"date": "2024-01-01", "ret": 0.01}]


def test_get_submitted_versions(repo):
    """get_submitted returns only submitted alphas."""
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
    repo.create_alpha(Alpha(id="b", name="B", status="draft"))

    repo.create_version(Version("a-v1", "a", 1, "x", sharpe=1.0, pnl_data=[]))
    repo.create_version(Version("b-v1", "b", 1, "y", sharpe=1.0, pnl_data=[]))

    submitted = repo.get_submitted()

    assert len(submitted) == 1
    assert submitted[0].id == "a-v1"


def test_submit_alpha(repo):
    """submit_alpha changes status and inserts correlations."""
    from alphalab.brain.journal.models import Alpha, Version, Correlation

    repo.create_alpha(Alpha(id="a", name="A"))
    repo.create_version(Version("a-v1", "a", 1, "x", sharpe=1.0, pnl_data=[]))

    correlations = [
        Correlation("a-v1", "exist-v1", 0.5, 1.0, 0.9, 11.1, True),
    ]
    repo.submit_alpha("a", correlations)

    alpha = repo.get_alpha("a")
    assert alpha.status == "submitted"

    corrs = repo.get_correlations("a-v1")
    assert len(corrs) == 1


def test_delete_alpha_cascades(repo):
    """delete_alpha removes alpha, versions, and correlations."""
    from alphalab.brain.journal.models import Alpha, Version, Correlation

    repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
    repo.create_version(Version("a-v1", "a", 1, "x", sharpe=1.0, pnl_data=[]))

    repo.create_alpha(Alpha(id="b", name="B", status="submitted"))
    repo.create_version(Version("b-v1", "b", 1, "y", sharpe=1.0, pnl_data=[]))

    # b was submitted after a
    correlations = [Correlation("b-v1", "a-v1", 0.5, 1.0, 0.9, 11.1, True)]
    repo.insert_correlations(correlations)

    # Delete a
    repo.delete_alpha("a")

    assert repo.get_alpha("a") is None
    assert repo.get_version("a-v1") is None
    # Correlation referencing a should be deleted
    assert len(repo.get_correlations("b-v1")) == 0


def test_list_versions_without_pnl_skips_json_loads(repo, monkeypatch):
    """list_versions(include_pnl=False) omits pnl_data and skips JSON parsing."""
    import alphalab.brain.journal.repository as repo_module
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="a", name="A"))
    repo.create_version(Version(
        id="a-v1", alpha_id="a", version_num=1, expression="close",
        sharpe=1.2, pnl_data=[{"date": "2024-01-02", "ret": 0.01}],
        universe="TOP3000", start_date="2024-01-02", end_date="2024-01-05",
    ))
    repo.create_version(Version(
        id="a-v2", alpha_id="a", version_num=2, expression="-close",
        sharpe=1.5, pnl_data=[{"date": "2024-01-02", "ret": -0.01}],
        universe="TOP3000", start_date="2024-01-02", end_date="2024-01-05",
    ))

    from types import SimpleNamespace

    loads_calls = 0
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal loads_calls
        loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )

    versions = repo.list_versions("a", include_pnl=False)
    assert loads_calls == 0
    assert [v.version_num for v in versions] == [2, 1]
    assert all(v.pnl_data is None for v in versions)
    assert versions[0].expression == "-close"
    assert versions[1].expression == "close"
    assert versions[0].universe == "TOP3000"

    full_versions = repo.list_versions("a")
    assert loads_calls == 2
    assert full_versions[0].pnl_data == [{"date": "2024-01-02", "ret": -0.01}]
    assert full_versions[1].pnl_data == [{"date": "2024-01-02", "ret": 0.01}]


def test_latest_version_without_pnl_skips_json_loads(repo, monkeypatch):
    """latest_version(include_pnl=False) omits pnl_data and skips JSON parsing."""
    from types import SimpleNamespace
    import alphalab.brain.journal.repository as repo_module
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="a", name="A"))
    repo.create_version(Version(
        id="a-v1", alpha_id="a", version_num=1, expression="close",
        sharpe=1.2, pnl_data=[{"date": "2024-01-02", "ret": 0.01}],
        universe="TOP3000", start_date="2024-01-02", end_date="2024-01-05",
    ))
    repo.create_version(Version(
        id="a-v2", alpha_id="a", version_num=2, expression="-close",
        sharpe=1.5, pnl_data=[{"date": "2024-01-02", "ret": -0.01}],
        universe="TOP3000", start_date="2024-01-02", end_date="2024-01-05",
    ))

    loads_calls = 0
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal loads_calls
        loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )

    latest = repo.latest_version("a", include_pnl=False)
    assert loads_calls == 0
    assert latest is not None
    assert latest.id == "a-v2"
    assert latest.version_num == 2
    assert latest.expression == "-close"
    assert latest.universe == "TOP3000"
    assert latest.pnl_data is None
    assert repo.latest_version("missing", include_pnl=False) is None

    full_latest = repo.latest_version("a")
    assert loads_calls == 1
    assert full_latest is not None
    assert full_latest.pnl_data == [{"date": "2024-01-02", "ret": -0.01}]


def test_get_submitted_pnl_returns_lightweight_submitted_records(repo):
    """get_submitted_pnl returns only submitted versions with id, alpha_id, sharpe, and pnl_data."""
    from alphalab.brain.journal.models import Alpha, SubmittedPnl, Version

    repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
    repo.create_alpha(Alpha(id="b", name="B", status="draft"))
    pnl = [{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": -0.02}]
    repo.create_version(Version("a-v1", "a", 1, "close", sharpe=1.7, pnl_data=pnl))
    repo.create_version(Version("b-v1", "b", 1, "-close", sharpe=2.0, pnl_data=pnl))

    rows = repo.get_submitted_pnl()
    assert rows == [SubmittedPnl(id="a-v1", alpha_id="a", sharpe=1.7, pnl_data=pnl)]


def test_get_submitted_fingerprint_skips_json_loads_and_detects_changes(repo, monkeypatch):
    """get_submitted_fingerprint uses monotonic SQLite revision counter without parsing pnl_data."""
    from types import SimpleNamespace
    import alphalab.brain.journal.repository as repo_module
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
    repo.create_version(Version(
        "a-v1", "a", 1, "close", sharpe=1.2,
        pnl_data=[{"date": "2024-01-02", "ret": 0.01}],
    ))

    loads_calls = 0
    orig_json = repo_module.json

    def tracking_loads(raw, *args, **kwargs):
        nonlocal loads_calls
        loads_calls += 1
        return orig_json.loads(raw, *args, **kwargs)

    monkeypatch.setattr(
        repo_module,
        "json",
        SimpleNamespace(loads=tracking_loads, dumps=orig_json.dumps),
    )

    fp1 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert isinstance(fp1, tuple) and isinstance(fp1[0], str) and fp1[0] and isinstance(fp1[1], int) and fp1[1] > 0

    # Adding another submitted alpha increments the monotonic revision
    repo.create_alpha(Alpha(id="b", name="B", status="submitted"))
    repo.create_version(Version(
        "b-v1", "b", 1, "-close", sharpe=1.5,
        pnl_data=[{"date": "2024-01-02", "ret": -0.01}],
    ))
    fp2 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp2 > fp1

    # Deleting a submitted alpha increments the monotonic revision
    repo.delete_alpha("b")
    fp3 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp3 > fp2

    # Updating sharpe or pnl_data via direct SQL increments the revision
    repo._conn.execute(
        "UPDATE versions SET sharpe = ?, pnl_data = ? WHERE id = ?",
        (2.5, json.dumps([{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": 0.02}]), "a-v1"),
    )
    repo._conn.commit()
    fp4 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp4 > fp3

    # Same-second equal-length pnl_data edit still increments the revision
    repo._conn.execute(
        "UPDATE versions SET pnl_data = ? WHERE id = ?",
        (json.dumps([{"date": "2024-01-02", "ret": 0.09}, {"date": "2024-01-03", "ret": 0.02}]), "a-v1"),
    )
    repo._conn.commit()
    fp5 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp5 > fp4

    # Updating alpha metadata (name/category/tags) does not spuriously invalidate the PnL revision
    repo.update_metadata("a", {"name": "Renamed A", "category": "momentum", "tags": ["momentum"]})
    before_fp6 = loads_calls
    fp6 = repo.get_submitted_fingerprint()
    assert loads_calls == before_fp6
    assert fp6 == fp5


def test_submitted_queries_explain_query_plan_uses_pk_and_status_index(repo):
    """get_submitted_fingerprint does a single-row PK lookup; get_submitted_pnl uses idx_alphas_status."""
    from alphalab.brain.journal.models import Alpha, Version

    repo.create_alpha(Alpha(id="a", name="A", status="submitted"))
    repo.create_version(Version(
        "a-v1", "a", 1, "close", sharpe=1.2,
        pnl_data=[{"date": "2024-01-02", "ret": 0.01}],
    ))

    # Capture SQL executed by get_submitted_fingerprint and verify its query plan
    executed: list[str] = []
    repo._conn.set_trace_callback(executed.append)
    try:
        repo.get_submitted_fingerprint()
    finally:
        repo._conn.set_trace_callback(None)

    assert len(executed) == 1
    fp_sql = executed[0]
    assert "pnl_data" not in fp_sql.lower()
    assert "versions" not in fp_sql.lower()

    fp_plan = [
        row["detail"]
        for row in repo._conn.execute(f"EXPLAIN QUERY PLAN {fp_sql}").fetchall()
    ]
    assert any(
        "SEARCH journal_state USING INTEGER PRIMARY KEY" in step for step in fp_plan
    ), f"Unexpected fingerprint query plan: {fp_plan}"
    assert not any("SCAN" in step or "versions" in step for step in fp_plan), (
        f"Fingerprint query must not scan tables or touch versions: {fp_plan}"
    )

    # Verify get_submitted_pnl uses idx_alphas_status rather than scanning versions
    pnl_executed: list[str] = []
    repo._conn.set_trace_callback(pnl_executed.append)
    try:
        repo.get_submitted_pnl()
    finally:
        repo._conn.set_trace_callback(None)

    assert len(pnl_executed) == 1
    pnl_plan = [
        row["detail"]
        for row in repo._conn.execute(f"EXPLAIN QUERY PLAN {pnl_executed[0]}").fetchall()
    ]
    assert any("idx_alphas_status" in step for step in pnl_plan), (
        f"Expected idx_alphas_status in get_submitted_pnl plan: {pnl_plan}"
    )
    assert not any("SCAN v" in step or "SCAN versions" in step for step in pnl_plan), (
        f"get_submitted_pnl should not full-scan versions: {pnl_plan}"
    )


def test_revision_ignores_draft_mutations_and_tracks_submitted_transitions(repo):
    """Draft edits do not bump submitted revision; submitting or changing submitted_version_id does."""
    from alphalab.brain.journal.models import Alpha, Version

    rev0 = repo.get_submitted_fingerprint()

    # Creating, versioning, editing metadata, and deleting a draft alpha do not bump revision
    repo.create_alpha(Alpha(id="draft1", name="Draft 1", status="draft"))
    repo.create_version(Version(
        "draft1-v1", "draft1", 1, "close", sharpe=1.0,
        pnl_data=[{"date": "2024-01-02", "ret": 0.01}],
    ))
    repo.update_metadata("draft1", {"name": "Draft 1 Renamed", "tags": ["x"]})
    repo.delete_alpha("draft1")
    assert repo.get_submitted_fingerprint() == rev0

    # Submitting a draft alpha bumps revision
    repo.create_alpha(Alpha(id="a", name="Alpha A", status="draft"))
    v1 = Version("a-v1", "a", 1, "close", sharpe=1.5, pnl_data=[{"date": "2024-01-02", "ret": 0.01}])
    repo.create_version(v1)
    assert repo.get_submitted_fingerprint() == rev0

    with repo.writing():
        repo.record_submission(v1, [])
    rev1 = repo.get_submitted_fingerprint()
    assert rev1 > rev0

    # Appending a new unsubmitted version to an already-submitted alpha with submitted_version_id set
    # does not bump revision until it is actually submitted
    v2 = Version("a-v2", "a", 2, "-close", sharpe=1.8, pnl_data=[{"date": "2024-01-02", "ret": -0.01}])
    repo.create_version(v2)
    assert repo.get_submitted_fingerprint() == rev1

    # Re-submitting with v2 updates submitted_version_id and bumps revision
    with repo.writing():
        repo.record_submission(v2, [])
    rev2 = repo.get_submitted_fingerprint()
    assert rev2 > rev1


def test_get_alpha_names_returns_lightweight_id_name_map(repo):
    """get_alpha_names returns {id: name} and reflects metadata renames."""
    from alphalab.brain.journal.models import Alpha

    repo.create_alpha(Alpha(id="a1", name="First", tags=["t1"]))
    repo.create_alpha(Alpha(id="a2", name="Second", category="momentum"))
    assert repo.get_alpha_names() == {"a1": "First", "a2": "Second"}

    repo.update_metadata("a1", {"name": "First Renamed"})
    assert repo.get_alpha_names() == {"a1": "First Renamed", "a2": "Second"}


def test_get_submitted_fingerprint_raises_if_journal_state_row_missing(repo):
    repo._conn.execute("DELETE FROM journal_state")
    repo._conn.commit()
    with pytest.raises(RuntimeError, match="journal_state"):
        repo.get_submitted_fingerprint()


def test_correlation_cache_invalidates_on_replaced_db_and_ignores_rolled_back_writes(tmp_path):
    from alphalab.brain.journal.models import Alpha, Version
    from alphalab.brain.journal.repository import AlphaRepository
    from alphalab.dashboard.app import SubmittedCorrelationCache

    db_path = tmp_path / "journal.db"
    cache = SubmittedCorrelationCache()

    repo1 = AlphaRepository(db_path)
    try:
        repo1.create_alpha(Alpha(id="a", name="A", status="submitted"))
        repo1.create_version(Version(
            "a-v1", "a", 1, "close", sharpe=1.2,
            pnl_data=[{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": 0.02}],
        ))
        idx1 = cache.get(repo1)
        assert idx1._alpha_ids == ("a",)
        fp1 = repo1.get_submitted_fingerprint()

        # An uncommitted write that rolls back must not poison the shared cache for a future commit at the same rev
        try:
            with repo1.writing():
                repo1._conn.execute(
                    "UPDATE versions SET sharpe = 9.9 WHERE id = 'a-v1'"
                )
                assert repo1.has_uncommitted_writes
                tentative = cache.get(repo1)
                assert float(tentative._sharpes[0]) == 9.9
                raise RuntimeError("abort")
        except RuntimeError:
            pass

        # A subsequent commit reaches the same rev as the rolled-back tx, with a different Sharpe
        repo1._conn.execute("UPDATE versions SET sharpe = 2.5 WHERE id = 'a-v1'")
        repo1._conn.commit()
        idx2 = cache.get(repo1)
        assert float(idx2._sharpes[0]) == 2.5
        fp_cached = repo1.get_submitted_fingerprint()
    finally:
        repo1.close()

    # Replacing the DB file with a new DB whose rev matches fp_cached[1] must still miss cache due to distinct epoch
    for suffix in ("", "-wal", "-shm"):
        p = tmp_path / f"journal.db{suffix}"
        if p.exists():
            p.unlink()

    repo2 = AlphaRepository(db_path)
    try:
        repo2.create_alpha(Alpha(id="c", name="C", status="submitted"))
        repo2.create_version(Version(
            "c-v1", "c", 1, "open", sharpe=2.0,
            pnl_data=[{"date": "2024-01-02", "ret": 0.03}, {"date": "2024-01-03", "ret": -0.01}],
        ))
        repo2._conn.execute("UPDATE versions SET sharpe = 3.0 WHERE id = 'c-v1'")
        repo2._conn.commit()
        fp2 = repo2.get_submitted_fingerprint()
        assert fp2[1] == fp_cached[1]
        assert fp2[0] != fp1[0]
        idx3 = cache.get(repo2)
        assert idx3._alpha_ids == ("c",)
        assert float(idx3._sharpes[0]) == 3.0
    finally:
        repo2.close()
