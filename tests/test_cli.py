import sys
from unittest.mock import patch
import pytest

from src import main as cli


def test_cli_reads_config(tmp_path, monkeypatch):
    config = tmp_path / "config.ini"
    config.write_text(
        "[config]\n" "api_key = dummy-key\n" "model = test-model\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-pipeline",
            "data.csv",
            "clean missing values",
            "--config",
            str(config),
        ],
    )

    with patch.object(cli, "Orchestrator", autospec=True) as orchestrator:
        cli.main()

        orchestrator.assert_called_once_with(
            api_key="dummy-key",
            model="test-model",
        )
        orchestrator.return_value.preprocess.assert_called_once_with(
            file_path="data.csv",
            output_file_path="output.txt",
            user_request="clean missing values",
        )


def test_missing_config(tmp_path, monkeypatch, capsys):
    config = tmp_path / "missing.ini"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-pipeline",
            "data.csv",
            "clean missing values",
            "--config",
            str(config),
        ],
    )

    with patch.object(cli, "Orchestrator") as orchestrator:
        with pytest.raises(SystemExit) as error:
            cli.main()

        assert error.value.code == 2
        orchestrator.assert_not_called()

    assert f"config.ini not found at {config}" in capsys.readouterr().err
