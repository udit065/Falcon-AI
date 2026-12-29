import os

from pydantic import BaseModel

from falcon.core import config


class Example(BaseModel):
    period: int = 14


def test_config_file_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    assert config.load("example", Example).period == 14
    (tmp_path / "example.yaml").write_text("period: 21\n", encoding="utf-8")
    assert config.load("example", Example).period == 21


def test_env_file_fills_gaps_only(tmp_path, monkeypatch):
    monkeypatch.setenv("FALCON_A", "real")
    monkeypatch.delenv("FALCON_B", raising=False)
    monkeypatch.setenv("FALCON_C", "")
    file = tmp_path / ".env"
    file.write_text("# note\nFALCON_A=file\nFALCON_B='b=1'\nFALCON_EMPTY=\n", encoding="utf-8")
    config.load_env(file)
    assert os.environ["FALCON_A"] == "real" and os.environ["FALCON_B"] == "b=1"
    assert config.secret("FALCON_EMPTY") is None
    monkeypatch.delenv("FALCON_B")
