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
    """get_submitted_fingerprint avoids parsing pnl_data JSON and changes on mutations."""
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
    assert len(fp1) == 1
    assert fp1[0][0] == "a-v1"
    assert fp1[0][1] == "a"
    assert fp1[0][2] == 1.2
    assert isinstance(fp1[0][4], int) and fp1[0][4] > 0

    # Adding another submitted alpha changes the fingerprint
    repo.create_alpha(Alpha(id="b", name="B", status="submitted"))
    repo.create_version(Version(
        "b-v1", "b", 1, "-close", sharpe=1.5,
        pnl_data=[{"date": "2024-01-02", "ret": -0.01}],
    ))
    fp2 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp2 != fp1

    # Deleting a submitted alpha changes the fingerprint
    repo.delete_alpha("b")
    fp3 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp3 == fp1

    # Updating sharpe or pnl_data length changes the fingerprint
    repo._conn.execute(
        "UPDATE versions SET sharpe = ?, pnl_data = ? WHERE id = ?",
        (2.5, json.dumps([{"date": "2024-01-02", "ret": 0.01}, {"date": "2024-01-03", "ret": 0.02}]), "a-v1"),
    )
    repo._conn.commit()
    fp4 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp4 != fp1

    # Same-second equal-length pnl_data edit still changes the content digest
    repo._conn.execute(
        "UPDATE versions SET pnl_data = ? WHERE id = ?",
        (json.dumps([{"date": "2024-01-02", "ret": 0.09}, {"date": "2024-01-03", "ret": 0.02}]), "a-v1"),
    )
    repo._conn.commit()
    fp5 = repo.get_submitted_fingerprint()
    assert loads_calls == 0
    assert fp5[0][4] == fp4[0][4]
    assert fp5 != fp4

    # Updating alpha metadata (name/tags) does not spuriously invalidate the PnL fingerprint
    repo.update_metadata("a", {"name": "Renamed A", "tags": ["momentum"]})
    before_fp6 = loads_calls
    fp6 = repo.get_submitted_fingerprint()
    assert loads_calls == before_fp6
    assert fp6 == fp5



