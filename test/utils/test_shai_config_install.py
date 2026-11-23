"""CAO-managed SHAI agent JSON: the shape SHAI will actually load.

Every expectation about *shape* here was checked against SHAI itself
(``shai list agent`` under an isolated ``XDG_CONFIG_HOME``), which deserializes
agent configs strictly:

- ``llm_provider`` needs ``provider``, ``env_vars``, ``model`` AND
  ``tool_method``; ``{}`` reports ``missing field `provider```.
- each ``tools.mcp`` entry is ``{"config": {"type": ..., ...}}``; the flat
  ``{"type": "stdio", "command": ...}`` form reports ``missing field `config```.
- ``McpConfig.type`` is ``stdio | http | sse``; ``streamable-http`` is an
  unknown variant.
"""

from __future__ import annotations

import json

import pytest

from cli_agent_orchestrator.models.agent_profile import McpServer
from cli_agent_orchestrator.utils import shai_config

_REQUIRED_LLM_KEYS = {"provider", "env_vars", "model", "tool_method"}


def _auth(tmp_path, providers, selected=0):
    path = tmp_path / "auth.config.json"
    path.write_text(
        json.dumps({"providers": providers, "selected_provider": selected, "mcp_configs": {}}),
        encoding="utf-8",
    )
    return path


class TestDefaultLlmProvider:
    def test_no_auth_file_falls_back_to_a_complete_default(self, tmp_path):
        block = shai_config.default_llm_provider(auth_file=tmp_path / "missing.json")
        assert block == shai_config.DEFAULT_LLM_PROVIDER
        assert set(block) == _REQUIRED_LLM_KEYS

    def test_mirrors_the_selected_provider_without_its_credentials(self, tmp_path):
        auth = _auth(
            tmp_path,
            [
                {
                    "provider": "ovhcloud",
                    "env_vars": {"OVH_API_KEY": "k0"},
                    "model": "m0",
                    "tool_method": "FunctionCall",
                },
                {
                    "provider": "openai",
                    "env_vars": {"OPENAI_API_KEY": "secret"},
                    "model": "m1",
                    "tool_method": "Structured",
                },
            ],
            selected=1,
        )
        block = shai_config.default_llm_provider(auth_file=auth)
        assert block == {
            "provider": "openai",
            "env_vars": {},
            "model": "m1",
            "tool_method": "Structured",
        }
        assert "secret" not in json.dumps(block)

    def test_profile_model_overrides(self, tmp_path):
        auth = _auth(tmp_path, [{"provider": "ovhcloud", "model": "m0"}])
        assert shai_config.default_llm_provider("pinned", auth_file=auth)["model"] == "pinned"
        missing = tmp_path / "none.json"
        assert shai_config.default_llm_provider("pinned", auth_file=missing)["model"] == "pinned"

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            "[]",
            '{"providers": [], "selected_provider": 0}',
            '{"providers": [{}], "selected_provider": 7}',
            '{"providers": "x"}',
        ],
    )
    def test_malformed_auth_file_falls_back(self, tmp_path, text):
        path = tmp_path / "auth.config.json"
        path.write_text(text, encoding="utf-8")
        block = shai_config.default_llm_provider(auth_file=path)
        assert set(block) == _REQUIRED_LLM_KEYS
        assert block["provider"] == "ovhcloud"


class TestToShaiMcpServers:
    def test_stdio_is_nested_under_config(self):
        servers, skipped = shai_config.to_shai_mcp_servers(
            {"cao-mcp-server": {"type": "stdio", "command": "cao-mcp-server", "args": ["-v"]}}
        )
        assert skipped == []
        assert servers == {
            "cao-mcp-server": {
                "config": {"type": "stdio", "command": "cao-mcp-server", "args": ["-v"]}
            }
        }

    def test_env_is_carried_by_an_env_wrapper(self):
        servers, _ = shai_config.to_shai_mcp_servers(
            {"s": {"command": "srv", "args": ["a"], "env": {"K": "V", "X": "1"}}}
        )
        assert servers["s"]["config"] == {
            "type": "stdio",
            "command": "env",
            "args": ["K=V", "X=1", "srv", "a"],
        }

    @pytest.mark.parametrize(
        ("cao_type", "shai_type"),
        [("streamable-http", "http"), ("http", "http"), ("sse", "sse"), (None, "http")],
    )
    def test_url_transports_use_shai_spelling(self, cao_type, shai_type):
        entry = {"url": "https://example.test/mcp"}
        if cao_type:
            entry["type"] = cao_type
        servers, skipped = shai_config.to_shai_mcp_servers({"r": entry})
        assert skipped == []
        assert servers["r"] == {"config": {"type": shai_type, "url": "https://example.test/mcp"}}

    def test_unexpressible_entries_are_skipped_not_half_written(self):
        servers, skipped = shai_config.to_shai_mcp_servers(
            {"empty": {}, "ws": {"type": "websocket", "url": "wss://x"}, "bad": "nope"}
        )
        assert servers == {}
        assert sorted(skipped) == ["bad", "empty", "ws"]

    def test_accepts_profile_model_entries(self):
        servers, _ = shai_config.to_shai_mcp_servers(
            {"cao-mcp-server": McpServer(type="stdio", command="cao-mcp-server", args=[])}
        )
        assert servers["cao-mcp-server"]["config"]["command"] == "cao-mcp-server"


class TestInstallManagedAgent:
    def test_omitted_llm_provider_is_complete(self, tmp_path, monkeypatch):
        monkeypatch.setattr(shai_config, "SHAI_USER_AUTH_FILE", tmp_path / "missing.json")
        path = shai_config.install_managed_agent("dev", agents_dir=tmp_path / "agents")
        written = json.loads(path.read_text(encoding="utf-8"))
        assert set(written["llm_provider"]) == _REQUIRED_LLM_KEYS

    def test_mcp_servers_are_layered_over_the_allowlist(self, tmp_path):
        path = shai_config.install_managed_agent(
            "dev",
            llm_provider=dict(shai_config.DEFAULT_LLM_PROVIDER),
            allowed_tools=["fs_read"],
            mcp_servers={"cao-mcp-server": {"command": "cao-mcp-server", "args": []}},
            agents_dir=tmp_path / "agents",
        )
        tools = json.loads(path.read_text(encoding="utf-8"))["tools"]
        assert tools["builtin"] == ["read"]
        assert "bash" in tools["builtin_excluded"]
        assert tools["mcp"] == {
            "cao-mcp-server": {"config": {"type": "stdio", "command": "cao-mcp-server", "args": []}}
        }
