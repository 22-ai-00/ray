"""Tests for optional per-turn refusal_fallback on stopped_refusal."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from freehand import cli
from freehand.assistant import providers as asst_providers
from repl_driver import wait_until
from test_ray_v020 import _count_user_messages, _start_hub_with_local, _write_hub_json


class _ScriptedChatServer:
    """Minimal OpenAI-compatible Chat Completions server that scripts normal replies and content_filter refusals."""

    def __init__(self, responses: list[dict[str, str]]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        srv_self = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8", "replace")
                try:
                    body = json.loads(raw) if raw else {}
                except ValueError:
                    body = {}
                srv_self.requests.append(body)
                idx = min(len(srv_self.requests) - 1, len(srv_self.responses) - 1)
                spec = srv_self.responses[idx]
                finish = spec.get("finish_reason", "stop")
                content = spec.get("content", "")
                model_name = body.get("model") or "m-test"
                chunks = [
                    {
                        "id": f"chatcmpl-{idx}",
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": content},
                            "finish_reason": None,
                        }],
                    },
                    {
                        "id": f"chatcmpl-{idx}",
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    },
                ]
                sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                encoded = sse.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_store_refusal_fallback_validation_pruning_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(tmp_path))
    store = asst_providers.ProviderStore(home_root=tmp_path)
    store.add_profile("primary", protocol="openai-chat", api_base="https://p.example/v1", model="m-p", activate=True)
    store.add_profile("qwen", protocol="openai-chat", api_base="https://q.example/v1", model="qwen4-abliterated-35b")

    # Default is unset (empty string).
    assert store.get_fallback_config()["refusal_fallback"] == ""
    assert store.readonly_summary()["refusal_fallback"] == ""
    # Ordinary failover classification for stopped_refusal stays False.
    assert asst_providers.classify_failover_error("stopped_refusal", "declined") == (False, "")

    with pytest.raises(asst_providers.ProviderNotFoundError):
        store.set_refusal_fallback("missing")

    # CLI set / list / clear
    assert cli.main(["provider", "fallback", "refusal", "qwen", "--json"]) == 0
    out_set = json.loads(capsys.readouterr().out)
    assert out_set["ok"] is True and out_set["refusal_fallback"] == "qwen"

    assert cli.main(["provider", "fallback", "list"]) == 0
    ls_out = capsys.readouterr().out
    assert "Refusal fallback (per-turn): qwen" in ls_out

    assert cli.main(["provider", "fallback", "refusal", "--clear", "--json"]) == 0
    out_clr = json.loads(capsys.readouterr().out)
    assert out_clr["ok"] is True and out_clr["refusal_fallback"] == ""

    # Removing the configured refusal_fallback profile clears it automatically.
    store.set_refusal_fallback("qwen")
    assert store.get_fallback_config()["refusal_fallback"] == "qwen"
    store.remove_profile("qwen")
    assert store.get_fallback_config()["refusal_fallback"] == ""


def test_unconfigured_refusal_fallback_preserves_default_stopped_refusal(tmp_path):
    refusing_primary = _ScriptedChatServer([{"content": "partial", "finish_reason": "content_filter"}])
    ok_fb = _ScriptedChatServer([{"content": "SHOULD_NOT_BE_CALLED", "finish_reason": "stop"}])
    httpd, hub, local, _store, base = _start_hub_with_local(tmp_path)
    try:
        _write_hub_json(base, hub.token)
        hub.providers.add_profile(
            "primary",
            protocol="openai-chat",
            api_base=refusing_primary.url,
            model="m-p",
            activate=True,
        )
        hub.providers.add_profile("fb1", protocol="openai-chat", api_base=ok_fb.url, model="m-fb")
        # Ordinary fallbacks configured, refusal_fallback NOT configured.
        hub.providers.set_fallbacks(["fb1"], cooldown_seconds=60)

        r1 = local.submit(
            {"text": "trigger refusal", "chat_id": "dm-rf-off", "sender_id": "owner-1"},
            wait=True,
            timeout=20,
        )
        assert r1["result"]["status"] == "started"
        assert len(refusing_primary.requests) == 1
        assert len(ok_fb.requests) == 0
        canon = hub.ensure_assistant_session()
        assert canon.agent.meta["status"] == "stopped_refusal"
        assert hub.fallback_state.status()["degraded"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()
        refusing_primary.close()
        ok_fb.close()


def test_configured_refusal_fallback_retries_once_and_restores_primary_next_turn(tmp_path):
    # Turn 1: primary refuses; Turn 2: primary answers normally.
    primary_srv = _ScriptedChatServer([
        {"content": "cut off", "finish_reason": "content_filter"},
        {"content": "PRIMARY_NEXT_TURN_OK", "finish_reason": "stop"},
    ])
    qwen_srv = _ScriptedChatServer([
        {"content": "QWEN_TEMP_FALLBACK_OK", "finish_reason": "stop"},
    ])
    httpd, hub, local, _store, base = _start_hub_with_local(tmp_path)
    try:
        _write_hub_json(base, hub.token)
        hub.providers.add_profile(
            "primary",
            protocol="openai-chat",
            api_base=primary_srv.url,
            model="m-p",
            activate=True,
        )
        hub.providers.add_profile("qwen", protocol="openai-chat", api_base=qwen_srv.url, model="qwen4-abliterated-35b")
        # Intentionally leave ordinary fallbacks EMPTY to verify refusal_fallback works standalone too.
        hub.providers.set_refusal_fallback("qwen")

        r1 = local.submit({"text": "turn one", "chat_id": "dm-rf-on", "sender_id": "owner-1"}, wait=True, timeout=20)
        assert r1["result"]["status"] == "started"
        finals1 = [m["text"] for m in r1["outbox"] if not m["progress"]]
        assert any("QWEN_TEMP_FALLBACK_OK" in t for t in finals1)
        assert all("cut off" not in t for t in finals1), f"leaked refused fragment: {finals1!r}"
        assert any("qwen" in t and ("临时降级" in t or "temporarily fell back" in t) for t in finals1)
        assert len(primary_srv.requests) == 1
        assert len(qwen_srv.requests) == 1

        canon = hub.ensure_assistant_session()
        assert _count_user_messages(canon.dir) == 1
        # Primary must NOT be degraded/cooled down, and live profile must be restored to primary.
        assert hub.fallback_state.status()["degraded"] is False
        assert hub.providers.readonly_summary()["active"] == "primary"
        assert canon.agent.cfg.get("profile_name") == "primary"

        # Turn 2 must go straight back to primary (not stick to qwen).
        r2 = local.submit({"text": "turn two", "chat_id": "dm-rf-on", "sender_id": "owner-1"}, wait=True, timeout=20)
        assert r2["result"]["status"] == "started"
        finals2 = [m["text"] for m in r2["outbox"] if not m["progress"]]
        assert any("PRIMARY_NEXT_TURN_OK" in t for t in finals2)
        assert len(primary_srv.requests) == 2
        assert len(qwen_srv.requests) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        primary_srv.close()
        qwen_srv.close()


def test_refusal_fallback_stops_cleanly_if_fallback_also_refuses(tmp_path):
    primary_srv = _ScriptedChatServer([{"content": "cut1", "finish_reason": "content_filter"}])
    qwen_srv = _ScriptedChatServer([{"content": "cut2", "finish_reason": "content_filter"}])
    httpd, hub, local, _store, base = _start_hub_with_local(tmp_path)
    try:
        _write_hub_json(base, hub.token)
        hub.providers.add_profile(
            "primary",
            protocol="openai-chat",
            api_base=primary_srv.url,
            model="m-p",
            activate=True,
        )
        hub.providers.add_profile("qwen", protocol="openai-chat", api_base=qwen_srv.url, model="qwen4-abliterated-35b")
        hub.providers.set_refusal_fallback("qwen")

        r1 = local.submit(
            {"text": "double refusal", "chat_id": "dm-rf-2", "sender_id": "owner-1"},
            wait=True,
            timeout=20,
        )
        assert r1["result"]["status"] == "started"
        assert len(primary_srv.requests) == 1
        assert len(qwen_srv.requests) == 1
        canon = hub.ensure_assistant_session()
        assert canon.agent.meta["status"] == "stopped_refusal"
        assert canon.agent.cfg.get("profile_name") == "primary"
        assert hub.fallback_state.status()["degraded"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()
        primary_srv.close()
        qwen_srv.close()


def test_unprofiled_canonical_session_restores_original_config_after_refusal_fallback(tmp_path):
    orig_srv = _ScriptedChatServer([
        {"content": "cut off", "finish_reason": "content_filter"},
        {"content": "UNPROFILED_NEXT_TURN_OK", "finish_reason": "stop"},
    ])
    qwen_srv = _ScriptedChatServer([
        {"content": "QWEN_TEMP_FALLBACK_OK", "finish_reason": "stop"},
    ])
    httpd, hub, local, _store, base = _start_hub_with_local(tmp_path)
    try:
        _write_hub_json(base, hub.token)
        hub.providers.add_profile("qwen", protocol="openai-chat", api_base=qwen_srv.url, model="qwen4-abliterated-35b")
        hub.providers.set_refusal_fallback("qwen")

        canon = hub.ensure_assistant_session()
        canon.apply_provider_profile({
            "provider": "openai-chat",
            "api_base": orig_srv.url,
            "model": "unprofiled-m",
            "profile_name": "",
            "request_extra": {"custom_opt": "keep"},
        })
        assert canon.agent.cfg.get("profile_name") == ""
        disk_before = json.loads((canon.dir / "config.json").read_text(encoding="utf-8"))
        assert disk_before.get("profile_name") == ""
        assert disk_before.get("api_base") == orig_srv.url
        assert disk_before.get("model") == "unprofiled-m"
        assert disk_before.get("request_extra") == {"custom_opt": "keep"}

        r1 = local.submit(
            {"text": "turn one", "chat_id": "dm-rf-unprof", "sender_id": "owner-1"},
            wait=True,
            timeout=20,
        )
        assert r1["result"]["status"] == "started"
        wait_until(
            lambda: (
                not canon.busy
                and not hub.gateway._deliveries
                and not any(t.name == "freehand-gw-deliver-local" and t.is_alive() for t in threading.enumerate())
            ),
            5.0,
            "turn 1 delivery should finish before turn 2",
        )
        finals1 = [m["text"] for m in r1["outbox"] if not m["progress"]]
        assert any("QWEN_TEMP_FALLBACK_OK" in t for t in finals1)
        assert all("cut off" not in t for t in finals1), f"leaked refused fragment: {finals1!r}"
        assert len(orig_srv.requests) == 1
        assert len(qwen_srv.requests) == 1

        assert canon.agent.cfg.get("profile_name") == ""
        assert canon.agent.cfg.get("provider") == "openai-chat"
        assert canon.agent.cfg.get("api_base") == orig_srv.url
        assert canon.agent.cfg.get("model") == "unprofiled-m"
        assert canon.agent.cfg.get("request_extra") == {"custom_opt": "keep"}
        disk_after = json.loads((canon.dir / "config.json").read_text(encoding="utf-8"))
        assert disk_after.get("profile_name") == ""
        assert disk_after.get("provider") == "openai-chat"
        assert disk_after.get("api_base") == orig_srv.url
        assert disk_after.get("model") == "unprofiled-m"
        assert disk_after.get("request_extra") == {"custom_opt": "keep"}

        r2 = local.submit(
            {"text": "turn two", "chat_id": "dm-rf-unprof", "sender_id": "owner-1"},
            wait=True,
            timeout=20,
        )
        assert r2["result"]["status"] == "started"
        finals2 = [m["text"] for m in r2["outbox"] if not m["progress"]]
        assert any("UNPROFILED_NEXT_TURN_OK" in t for t in finals2)
        assert len(orig_srv.requests) == 2
        assert len(qwen_srv.requests) == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        orig_srv.close()
        qwen_srv.close()
