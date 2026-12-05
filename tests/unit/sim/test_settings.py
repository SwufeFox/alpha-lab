from dataclasses import fields, replace
from itertools import product
from pathlib import Path

from alphalab.build.universe import UniverseRule
from alphalab.sim.settings import Conventions, SimSettings

BRAIN = {"instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0,
         "neutralization": "MARKET", "truncation": 0.08, "pasteurization": "ON", "unitHandling": "VERIFY",
         "nanHandling": "OFF", "maxTrade": "OFF", "maxPosition": "OFF", "language": "FASTEXPR",
         "visualization": False, "startDate": "2019-01-01", "endDate": "2023-12-31", "simulationMode": "FULL"}


def test_roundtrip_brain_json():
    s = SimSettings.from_brain(BRAIN)
    out = s.to_brain()
    assert set(out) == {"region", "universe", "delay", "decay", "neutralization", "truncation", "pasteurization",
                        "nanHandling", "unitHandling", "startDate", "endDate"}
    assert all(out[k] == BRAIN[k] for k in out)
    assert SimSettings.from_brain(out) == s
    assert s.key() == SimSettings.from_brain(out).key()
    assert s.key() != SimSettings(decay=3).key()


def test_key_without_dates():
    base = SimSettings()
    changes = {"region": "CHN", "universe": "TOP1000", "delay": 0, "decay": 3, "neutralization": "NONE",
               "truncation": 0.5, "pasteurization": "OFF", "nanHandling": "ON", "unitHandling": "OFF"}
    assert set(changes) == set(base.to_brain()) - {"startDate", "endDate"}
    for settings in (base, *(replace(base, **{field: value}) for field, value in changes.items())):
        windows = [replace(settings, startDate=start, endDate=end)
                   for start, end in product(("2017-01-01", "2018-01-01"), ("2021-12-31", "2022-12-31"))]
        assert {s.key(dates=False) for s in windows} == {settings.key(dates=False)}
        assert len({s.key() for s in windows}) == len(windows)
        if settings != base:
            assert settings.key(dates=False) != base.key(dates=False)


def test_ui_block_exact():
    assert SimSettings().ui_block() == (
        "Region: USA\nUniverse: TOP3000\nDelay: 1\nDecay: 0\nNeutralization: Market\nTruncation: 0.08\n"
        "Pasteurization: On\nNaN Handling: Off\nUnit Handling: Verify"
    )
    assert "Neutralization: Subindustry" in SimSettings(neutralization="SUBINDUSTRY").ui_block()
    assert "Neutralization: None" in SimSettings(neutralization="NONE").ui_block()


def test_conventions_yaml_roundtrip(tmp_path):
    c = Conventions(pnl_lag=2, pasteurize_inputs=False, execution_price="vwap",
                    truncation_mode="clip_before_neutralize",
                    universe_rule=UniverseRule(metric="cap", eligible_subtypes=frozenset({"COM", "ETF"})))
    p = tmp_path / "c.yaml"
    c.dump(p)
    assert Conventions.load(p) == c
    d = Conventions()
    d.dump(p)
    assert Conventions.load(p) == d
    assert Conventions().excluded_windows == (("2020-03-02", "2020-03-31"),)
    e = Conventions(universe_rule=UniverseRule(rebalance="daily", cap_gate=150.0, size_buffers=((3000, 0.05),),
                                               confirm=3, min_stay=10, require_close=True))
    e.dump(p)
    assert Conventions.load(p) == e


def test_committed_yaml_has_every_convention():
    import yaml

    committed = yaml.safe_load(Path("configs/sim_conventions.yaml").read_text(encoding="utf-8"))
    assert set(committed) == {f.name for f in fields(Conventions)}
    assert Conventions.load().pasteurize_inputs is True
    assert Conventions.load().execution == "vwap"
    assert Conventions.load().execution_price == "close"


def test_config_paths_resolve_from_any_cwd(tmp_path, monkeypatch):
    from alphalab.sim import alpha101, calibrate

    repo = Path(__file__).resolve().parents[3]
    expected = Conventions.load(repo / "configs" / "sim_conventions.yaml")
    decoy = tmp_path / "configs"
    decoy.mkdir()
    Conventions(booksize=123.0).dump(decoy / "sim_conventions.yaml")
    (decoy / "alpha101_brain.yaml").write_text("A001: close\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert Conventions.load() == expected
    assert len(alpha101.load_library()) == 101
    configs = repo / "configs"
    assert calibrate.CALIB_DIR == configs / "brain_calibration"
    assert calibrate.CONVENTIONS_PATH == configs / "sim_conventions.yaml"
    assert alpha101.LIBRARY_PATH == configs / "alpha101_brain.yaml"
