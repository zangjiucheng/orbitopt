import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import r02_06_preflight as P  # noqa: E402


def _freeze(tmp_path, code="sha256:abc"):
    protocol = {"llm": {"provider": {"kind": "deepseek", "model": "deepseek-flash",
                                     "base_url": "https://api.deepseek.com"}}}
    doc = {"spec_version": "x", "spec_digest": "sha256:spec", "protocol": protocol,
           "protocol_digest": P.digest(protocol), "code_digest": code}
    doc["content_digest"] = P.digest(doc)
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(doc))
    launcher = tmp_path / "launcher.sh"
    launcher.write_text("export LLM_CAMPAIGN_MAX_CALLS=14210 LLM_CAMPAIGN_MAX_USD=5\n")
    return path, launcher


def _ready_env():
    return {"LLM_API_KEY": "secret", "LLM_KIND": "deepseek", "LLM_MODEL": "deepseek-flash"}


def test_ready_when_all_gates_pass(tmp_path):
    freeze, launcher = _freeze(tmp_path)
    report = P.check(env=_ready_env(), freeze_path=freeze, launcher=launcher, code_digest="sha256:abc")
    assert report["ready"] is True
    assert report["llm_api_key_present"] is True
    assert all(g["pass"] for g in report["gates"])


def test_blocked_without_llm_api_key(tmp_path):
    freeze, launcher = _freeze(tmp_path)
    env = _ready_env()
    del env["LLM_API_KEY"]
    report = P.check(env=env, freeze_path=freeze, launcher=launcher, code_digest="sha256:abc")
    assert report["ready"] is False
    assert {g["name"] for g in report["gates"] if not g["pass"]} == {"llm_api_key", "provider_is_frozen"}


def test_deepseek_api_key_is_not_a_substitute(tmp_path):
    freeze, launcher = _freeze(tmp_path)
    report = P.check(env={"DEEPSEEK_API_KEY": "secret", "LLM_KIND": "deepseek",
                          "LLM_MODEL": "deepseek-flash"},
                     freeze_path=freeze, launcher=launcher, code_digest="sha256:abc")
    assert report["ready"] is False
    assert report["llm_api_key_present"] is False


def test_blocked_on_moved_code_digest_and_nonfrozen_provider(tmp_path):
    freeze, launcher = _freeze(tmp_path)
    env = {"LLM_API_KEY": "secret", "LLM_KIND": "openai_compat",
           "LLM_MODEL": "muse-glimmer-1.5-30b", "LLM_BASE_URL": "http://host.docker.internal:8000/v1"}
    report = P.check(env=env, freeze_path=freeze, launcher=launcher, code_digest="sha256:moved")
    blocked = {g["name"] for g in report["gates"] if not g["pass"]}
    assert {"code_digest", "provider_is_frozen"} <= blocked


def test_local_provider_does_not_default_base_url_to_deepseek(tmp_path):
    freeze, launcher = _freeze(tmp_path)
    env = {"LLM_API_KEY": "secret", "LLM_KIND": "local", "LLM_MODEL": "llama3"}
    report = P.check(env=env, freeze_path=freeze, launcher=launcher, code_digest="sha256:abc")
    assert report["ready"] is False
    prov_gate = next(g for g in report["gates"] if g["name"] == "provider_is_frozen")
    assert prov_gate["pass"] is False
    assert "'base_url': None" in prov_gate["detail"]
    assert "base_url" in prov_gate["detail"].split("differing:")[-1]
