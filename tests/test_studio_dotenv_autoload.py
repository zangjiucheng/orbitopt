"""The Studio entry point loads ./.env without overriding the environment or crashing on a bad file."""

from orbitopt.viz.app import _load_dotenv_for_llm


def test_loads_missing_names_and_keeps_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=m1\nLLM_KIND=deepseek\n", encoding="utf-8")
    monkeypatch.setenv("LLM_KIND", "local")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    _load_dotenv_for_llm(env)
    import os
    assert os.environ["LLM_MODEL"] == "m1"
    assert os.environ["LLM_KIND"] == "local"


def test_missing_or_malformed_file_is_ignored(tmp_path):
    _load_dotenv_for_llm(tmp_path / "absent.env")
    bad = tmp_path / ".env"
    bad.write_text("not a pair\n", encoding="utf-8")
    _load_dotenv_for_llm(bad)
