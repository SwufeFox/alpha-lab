import sys
from pathlib import Path
from unittest import mock

from alphalab import cli


def test_cli_dispatch_keeps_legacy_flags(monkeypatch):
    # legacy flag invocation -> legacy parser, new dispatcher untouched
    monkeypatch.setattr(sys, "argv", ["alab", "--master"])
    with mock.patch.object(cli, "_run_subcommand") as sub, \
         mock.patch.object(cli, "_build_master") as master, \
         mock.patch("alphalab.utils.logger.setup_logger"):
        cli.main()
    sub.assert_not_called()
    master.assert_called_once()

    # lake verify -> new parser, legacy handlers untouched
    monkeypatch.setattr(sys, "argv", ["alab", "lake", "verify"])
    with mock.patch.object(cli, "_build_master") as master, \
         mock.patch.object(cli, "_download") as download, \
         mock.patch("alphalab.lake.verify.cli_verify", return_value=0) as verify:
        code = cli.main()
    verify.assert_called_once()
    master.assert_not_called()
    download.assert_not_called()
    assert code == 0


def test_model51_benchmark_keeps_the_mirror_without_a_cache_cap(monkeypatch):
    monkeypatch.delenv("ALPHALAB_CACHE_GB", raising=False)
    from alphalab.lake.client import LakeClient

    client = mock.Mock()
    with mock.patch.object(LakeClient, "from_env", return_value=client), \
         mock.patch("alphalab.build.features_model51.build_benchmark_model51", return_value=[]) as build:
        args = ["build", "features", "--dataset", "model51", "--benchmark", "spy.parquet", "--years", "2020"]
        assert cli._run_subcommand(args) == 0
    build.assert_called_once_with(client, Path("spy.parquet"), range(2020, 2021), None)
    client.evict_mirrored.assert_not_called()
    client.prune.assert_not_called()
