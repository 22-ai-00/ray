"""Offline tests for Ray v0.2.28 Lane 3: /triage command, CLI --triage-model, doctor summary, and env isolation."""
from __future__ import annotations

import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest
from freehand import cli, daemon, server
from freehand.assistant import auth_wizard
from freehand.assistant import home as assistant_home
from freehand.assistant import providers as asst_providers
from freehand.gateway import commands
from freehand.gateway.adapters.local import LocalAdapter
from freehand.gateway.manager import GatewayManager
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import InboundMessage

_TRIAGE_ENV_KEYS = (
    "FREEHAND_TRIAGE_MODEL",
    "FREEHAND_TRIAGE_PROFILE",
    "FREEHAND_TRIAGE_TIMEOUT_S",
    "FREEHAND_PROACTIVE_CHECKIN_S",
)


def _msg(
    text: str,
    *,
    platform: str = "local",
    chat_id: str = "dm-1",
    sender_id: str = "owner-1",
    is_dm: bool = True,
    is_bot: bool = False,
    mentioned_bot: bool = False,
) -> InboundMessage:
    return InboundMessage(
        platform=platform,
        chat_id=chat_id,
        sender_id=sender_id,
        text=text,
        is_dm=is_dm,
        is_bot=is_bot,
        mentioned_bot=mentioned_bot,
    )


def _start_hub_with_local(tmp_path: Path):
    httpd, hub = server.make_server(tmp_path, 0, persistent=True)
    local = LocalAdapter()
    store = ChannelStore()
    store.allow_owner("local", "owner-1")
    gw = GatewayManager(hub, store=store, adapters={"local": local}, progress_interval_s=999.0)
    hub.gateway = gw
    gw.start()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, hub, local, store, gw


def _mock_healthy_doctor_deps(monkeypatch: pytest.MonkeyPatch, ray_home: Path, active: str = "fast-p") -> None:
    assistant_home.AssistantHome(ray_home).ensure()
    asst_providers.ProviderStore(home_root=ray_home).add_profile(
        active,
        preset="agy-sub",
        model="fast-model-v1",
        activate=True,
    )
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(ray_home))
    monkeypatch.setattr(
        daemon,
        "status",
        lambda: {"running": True, "pid": 4321, "url": "http://127.0.0.1:18790"},
    )
    monkeypatch.setattr(
        auth_wizard,
        "get_auth_status",
        lambda provider=None, home_root=None, timeout=3.0: {
            "ok": True,
            "active_profile": active,
            "providers": [],
        },
    )


def test_conftest_isolates_triage_env_vars():
    for key in _TRIAGE_ENV_KEYS:
        assert key not in os.environ


def test_triage_helpers_readonly_permissions_validation_and_env_precedence(tmp_path, monkeypatch):
    # Strictly read-only on a missing home directory.
    missing = tmp_path / "does-not-exist"
    cfg_default = commands.get_triage_config(home_root=missing)
    assert cfg_default == {
        "profile": "",
        "model": "",
        "follow_main": True,
        "timeout_s": 12.0,
        "proactive_checkin_s": 180.0,
        "proactive_checkin_enabled": True,
        "source": "default",
        "env_overrides": [],
    }
    assert not missing.exists()

    # Seed unrelated keys and saved profile.
    home = tmp_path / "ray-home"
    home.mkdir()
    target = home / "assistant.json"
    assistant_home.atomic_write_json(target, {"keep_me": "yes", "language": "zh"}, mode=0o600)
    asst_providers.ProviderStore(home_root=home).add_profile(
        "fast-sub",
        protocol="openai-chat",
        api_base="https://api.example.test/v1",
        model="fast-model-v1",
        activate=True,
    )

    # Binding saved profile matches case-insensitively and clears model.
    r1 = commands.set_triage_model("FAST-SUB", home_root=home)
    assert r1["kind"] == "profile"
    assert r1["profile"] == "fast-sub"
    assert r1["model"] == ""
    assert r1["profile_model"] == "fast-model-v1"
    assert r1["triage"]["source"] == "config"
    assert r1["triage"]["follow_main"] is False
    if sys.platform != "win32":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600

    # Timeout and checkin preserve unrelated keys and each other.
    assert commands.set_triage_timeout("18.5", home_root=home) == 18.5
    assert commands.set_triage_checkin("off", home_root=home) == 0.0
    disk = json.loads(target.read_text(encoding="utf-8"))
    assert disk["keep_me"] == "yes"
    assert disk["language"] == "zh"
    assert disk["triage"] == {
        "profile": "fast-sub",
        "model": "",
        "timeout_s": 18.5,
        "proactive_checkin_s": 0.0,
    }
    assert commands.get_triage_config(home_root=home)["proactive_checkin_enabled"] is False

    # Direct model ID clears profile while keeping timeout_s and proactive_checkin_s.
    r2 = commands.set_triage_model("mini-flash-2", home_root=home)
    assert r2["kind"] == "model"
    assert r2["profile"] == ""
    assert r2["model"] == "mini-flash-2"
    disk2 = json.loads(target.read_text(encoding="utf-8"))
    assert disk2["triage"]["timeout_s"] == 18.5
    assert disk2["triage"]["proactive_checkin_s"] == 0.0

    # clear_triage_model drops only profile/model while preserving timing knobs.
    cleared = commands.clear_triage_model(home_root=home)
    assert cleared["follow_main"] is True
    assert cleared["timeout_s"] == 18.5
    assert cleared["proactive_checkin_s"] == 0.0

    # Env overrides win over saved config; invalid env vars are ignored cleanly.
    monkeypatch.setenv("FREEHAND_TRIAGE_PROFILE", "env-prof")
    monkeypatch.setenv("FREEHAND_TRIAGE_MODEL", "env-model")
    monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "25")
    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "120")
    env_cfg = commands.get_triage_config(home_root=home)
    assert env_cfg["source"] == "env"
    assert env_cfg["profile"] == "env-prof"
    assert env_cfg["model"] == "env-model"
    assert env_cfg["timeout_s"] == 25.0
    assert env_cfg["proactive_checkin_s"] == 120.0
    assert env_cfg["env_overrides"] == sorted(_TRIAGE_ENV_KEYS)

    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "off")
    assert commands.get_triage_config(home_root=home)["proactive_checkin_s"] == 0.0
    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "0")
    assert commands.get_triage_config(home_root=home)["proactive_checkin_s"] == 0.0

    monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "not-a-number")
    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "5")
    monkeypatch.delenv("FREEHAND_TRIAGE_PROFILE")
    monkeypatch.delenv("FREEHAND_TRIAGE_MODEL")
    fallback_cfg = commands.get_triage_config(home_root=home)
    assert fallback_cfg["source"] == "config"
    assert fallback_cfg["timeout_s"] == 18.5
    assert fallback_cfg["proactive_checkin_s"] == 0.0
    assert fallback_cfg["env_overrides"] == []

    # Reset removes assistant.json["triage"] and preserves unrelated fields.
    reset_cfg = commands.reset_triage_config(home_root=home)
    assert reset_cfg["source"] == "default"
    disk3 = json.loads(target.read_text(encoding="utf-8"))
    assert "triage" not in disk3 and disk3["keep_me"] == "yes"

    # Corrupt / non-dict / out-of-range assistant.json values fall back safely.
    target.write_text("{not-valid-json", encoding="utf-8")
    assert commands.get_triage_config(home_root=home)["source"] == "default"
    assistant_home.atomic_write_json(
        target,
        {"triage": {"timeout_s": True, "proactive_checkin_s": 1801}},
        mode=0o600,
    )
    safe_cfg = commands.get_triage_config(home_root=home)
    assert safe_cfg["timeout_s"] == 12.0
    assert safe_cfg["proactive_checkin_s"] == 180.0
    assert safe_cfg["source"] == "default"

    # Checkin=0 alone still marks source="config".
    assistant_home.atomic_write_json(target, {"triage": {"proactive_checkin_s": 0}}, mode=0o600)
    zero_cfg = commands.get_triage_config(home_root=home)
    assert zero_cfg["source"] == "config"
    assert zero_cfg["proactive_checkin_s"] == 0.0
    assert zero_cfg["proactive_checkin_enabled"] is False


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_gateway_triage_commands_help_and_validation(tmp_path, monkeypatch, lang):
    monkeypatch.setenv("RAY_LANG", lang)
    httpd, hub, local, _store, _gw = _start_hub_with_local(tmp_path)
    try:
        hub.providers.add_profile(
            "fast-p",
            protocol="openai-chat",
            api_base="https://api.example.test/v1",
            model="fast-model-v1",
            activate=True,
        )
        t_path = assistant_home.state_path()
        assistant_home.atomic_write_json(t_path, {"keep_flag": True}, mode=0o600)

        def send(text: str) -> str:
            res = local.submit(
                {"text": text, "chat_id": "dm-t", "sender_id": "owner-1"},
                wait=True,
                timeout=10,
            )
            return str(res["outbox"][-1]["text"])

        # /help and /help config mention /triage.
        assert "/triage" in send("/help")
        help_cfg = send("/help config")
        assert "/triage" in help_cfg and "FREEHAND_TRIAGE_MODEL" in help_cfg

        # Default view, status alias, and @botname stripping.
        d_txt = send("/triage")
        if lang == "zh":
            assert "跟随主模型" in d_txt and "12s" in d_txt and "180s" in d_txt
        else:
            assert "following main model" in d_txt and "12s" in d_txt and "180s" in d_txt
        assert "12s" in send("/triage status")
        assert "12s" in send("/triage@mybot")

        # Profile match writes profile and clears model.
        r_prof = send("/triage model FAST-P")
        assert "fast-p" in r_prof and "fast-model-v1" in r_prof
        assert json.loads(t_path.read_text(encoding="utf-8"))["triage"] == {
            "profile": "fast-p",
            "model": "",
        }

        # Direct model ID writes model and clears profile.
        r_mod = send("/triage model gpt-mini-demo")
        assert "gpt-mini-demo" in r_mod
        assert json.loads(t_path.read_text(encoding="utf-8"))["triage"] == {
            "profile": "",
            "model": "gpt-mini-demo",
        }

        # Valid timeout boundaries.
        for raw, expected in (("3", 3.0), ("12.5", 12.5), ("45", 45.0)):
            out = send(f"/triage timeout {raw}")
            assert f"{expected:g}s" in out
            assert json.loads(t_path.read_text(encoding="utf-8"))["triage"]["timeout_s"] == expected

        # Invalid timeout values leave assistant.json untouched and show usage.
        before_to = t_path.read_text(encoding="utf-8")
        for bad in ("", "2.9", "0", "-1", "45.1", "nan", "inf", "abc", "10 20"):
            reply = send(f"/triage timeout {bad}".strip())
            assert "/triage timeout" in reply
            assert t_path.read_text(encoding="utf-8") == before_to

        # Valid checkin boundaries.
        for raw, expected in (
            ("off", 0.0),
            ("0", 0.0),
            ("0.0", 0.0),
            ("15", 15.0),
            ("90.5", 90.5),
            ("1800", 1800.0),
        ):
            out = send(f"/triage checkin {raw}")
            if expected == 0.0:
                assert ("已关闭" in out) if lang == "zh" else ("disabled" in out)
            else:
                assert f"{expected:g}s" in out
            assert json.loads(t_path.read_text(encoding="utf-8"))["triage"]["proactive_checkin_s"] == expected

        # Invalid checkin values leave assistant.json untouched.
        before_ci = t_path.read_text(encoding="utf-8")
        for bad in ("", "14.9", "-1", "1800.1", "nan", "inf", "abc", "30 60"):
            reply = send(f"/triage checkin {bad}".strip())
            assert "/triage checkin" in reply
            assert t_path.read_text(encoding="utf-8") == before_ci

        # Invalid model/subcommand/reset extra args never corrupt assistant.json.
        before_misc = t_path.read_text(encoding="utf-8")
        for bad_cmd in ("/triage model", "/triage model a b", "/triage bogus", "/triage reset extra"):
            reply = send(bad_cmd)
            assert "/triage" in reply
            assert t_path.read_text(encoding="utf-8") == before_misc

        # Env override notices appear on status and mutating commands.
        monkeypatch.setenv("FREEHAND_TRIAGE_MODEL", "env-override-m")
        monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "20")
        monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "90")
        env_status = send("/triage")
        assert "FREEHAND_TRIAGE_MODEL" in env_status
        assert "FREEHAND_TRIAGE_TIMEOUT_S" in env_status
        assert "FREEHAND_PROACTIVE_CHECKIN_S" in env_status
        assert "FREEHAND_TRIAGE_MODEL" in send("/triage model fast-p")
        assert "FREEHAND_TRIAGE_TIMEOUT_S" in send("/triage timeout 15")
        assert "FREEHAND_PROACTIVE_CHECKIN_S" in send("/triage checkin 60")

        # Unknown profile saved in config renders gracefully.
        monkeypatch.delenv("FREEHAND_TRIAGE_MODEL")
        assistant_home.atomic_write_json(
            t_path,
            {"keep_flag": True, "triage": {"profile": "missing-prof"}},
            mode=0o600,
        )
        miss_txt = send("/triage")
        assert "missing-prof" in miss_txt
        assert ("未找到" in miss_txt) if lang == "zh" else ("not found" in miss_txt)

        # Reset clears triage key while preserving unrelated keys.
        r_rst = send("/triage reset")
        assert "FREEHAND_TRIAGE_TIMEOUT_S" in r_rst
        after_rst = json.loads(t_path.read_text(encoding="utf-8"))
        assert "triage" not in after_rst and after_rst["keep_flag"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gateway_triage_owner_only_and_bot_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_LANG", "en")
    httpd, _hub, _local, store, gw = _start_hub_with_local(tmp_path)
    try:
        t_path = assistant_home.state_path()
        assistant_home.atomic_write_json(t_path, {"keep_flag": True}, mode=0o600)
        before = t_path.read_text(encoding="utf-8")

        # Non-owner denied at GatewayManager gate.
        denied = gw.handle_inbound(_msg("/triage model hijack", sender_id="user-2", is_dm=True))
        assert denied["status"] == "denied"
        assert t_path.read_text(encoding="utf-8") == before

        # Unlisted peer bot denied at GatewayManager gate; allowlisted peer bot command ignored.
        unlisted_bot = gw.handle_inbound(
            _msg("/triage model hijack", sender_id="bot-9", is_dm=False, is_bot=True, mentioned_bot=True)
        )
        assert unlisted_bot["status"] == "denied"
        assert t_path.read_text(encoding="utf-8") == before

        store.set_adapter_config("local", {"peer_bot_open_ids": ["bot-2"]})
        ignored = gw.handle_inbound(
            _msg("/triage model hijack", sender_id="bot-2", is_dm=False, is_bot=True, mentioned_bot=True)
        )
        assert ignored["status"] == "ignored"
        assert ignored["reason"] == "peer_bot_command_ignored"
        assert t_path.read_text(encoding="utf-8") == before

        # Defense-in-depth inside commands.handle_command directly.
        r_non_owner = commands.handle_command(gw, _msg("/triage model hijack", sender_id="user-2"))
        assert r_non_owner is not None and "owner-only" in r_non_owner
        assert t_path.read_text(encoding="utf-8") == before

        r_bot = commands.handle_command(gw, _msg("/triage reset", sender_id="owner-1", is_bot=True))
        assert r_bot is not None and "owner-only" in r_bot
        assert t_path.read_text(encoding="utf-8") == before

        assert store.is_owner("local", "owner-1")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cli_model_triage_flags_and_doctor_summary(tmp_path, monkeypatch, capsys):
    ray_home = tmp_path / "ray-cli"
    _mock_healthy_doctor_deps(monkeypatch, ray_home, active="fast-p")

    # --help shows both flags in zh and en.
    for lang in ("zh", "en"):
        monkeypatch.setenv("RAY_LANG", lang)
        with pytest.raises(SystemExit) as exc:
            cli.main(["model", "--help"])
        assert exc.value.code == 0
        help_out = capsys.readouterr().out
        assert "--triage-model" in help_out and "--clear-triage-model" in help_out

    # Fail test if interactive wizard is mistakenly triggered for standalone triage flags.
    with monkeypatch.context() as mp:
        mp.setattr(
            auth_wizard,
            "run_model_picker",
            lambda **_kw: (_ for _ in ()).throw(AssertionError("picker should not run")),
        )

        t_path = ray_home / "assistant.json"
        assistant_home.atomic_write_json(t_path, {"keep_flag": "ok"}, mode=0o600)

        # Set by saved profile (--json).
        mp.setenv("RAY_LANG", "en")
        assert cli.main(["model", "--triage-model", "FAST-P", "--json"]) == 0
        out_prof = json.loads(capsys.readouterr().out)
        assert out_prof["ok"] is True and out_prof["action"] == "set" and out_prof["kind"] == "profile"
        assert out_prof["triage"]["profile"] == "fast-p"
        assert out_prof["triage"]["model"] == ""

        # Set by model ID (zh plain text).
        mp.setenv("RAY_LANG", "zh")
        assert cli.main(["model", "--triage-model", "demo-mini-2"]) == 0
        txt_zh = capsys.readouterr().out
        assert "demo-mini-2" in txt_zh and "快轨分流模型" in txt_zh
        assert json.loads(t_path.read_text(encoding="utf-8"))["keep_flag"] == "ok"

        # Set by model ID (en plain text) + env override note.
        mp.setenv("RAY_LANG", "en")
        mp.setenv("FREEHAND_TRIAGE_MODEL", "env-mini")
        assert cli.main(["model", "--triage-model", "demo-mini-3"]) == 0
        txt_en = capsys.readouterr().out
        assert "demo-mini-3" in txt_en and "FREEHAND_TRIAGE_MODEL" in txt_en
        mp.delenv("FREEHAND_TRIAGE_MODEL")

        # --clear-triage-model preserves timeout_s and proactive_checkin_s.
        commands.set_triage_timeout(20, home_root=ray_home)
        commands.set_triage_checkin(90, home_root=ray_home)
        assert cli.main(["model", "--clear-triage-model", "--json"]) == 0
        out_clr = json.loads(capsys.readouterr().out)
        assert out_clr["ok"] is True and out_clr["action"] == "clear"
        assert out_clr["triage"]["follow_main"] is True
        assert out_clr["triage"]["timeout_s"] == 20.0
        assert out_clr["triage"]["proactive_checkin_s"] == 90.0

        # Reset timing keys and confirm clear removes empty triage object (plain zh/en).
        commands.reset_triage_config(home_root=ray_home)
        commands.set_triage_model("demo-mini-4", home_root=ray_home)
        mp.setenv("RAY_LANG", "zh")
        assert cli.main(["model", "--clear-triage-model"]) == 0
        assert "恢复跟随主模型" in capsys.readouterr().out
        assert "triage" not in json.loads(t_path.read_text(encoding="utf-8"))

        # Conflicting or invalid flags return 1 without modifying assistant.json.
        before = t_path.read_text(encoding="utf-8")
        mp.setenv("RAY_LANG", "en")
        assert cli.main(["model", "--triage-model", "x", "--clear-triage-model", "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["ok"] is False
        assert cli.main(["model", "--triage-model", "   ", "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["ok"] is False
        assert cli.main(["model", "--triage-model", "bad model"]) == 1
        assert "Invalid" in capsys.readouterr().err
        assert t_path.read_text(encoding="utf-8") == before

    # Combined main-model flags + --triage-model succeeds.
    monkeypatch.setenv("RAY_LANG", "en")
    assert cli.main([
        "model",
        "--provider", "custom",
        "--protocol", "openai-chat",
        "--api-base", "https://relay.example.test/v1",
        "--model", "main-demo-1",
        "--profile", "main-custom",
        "--triage-model", "fast-p",
        "--json",
    ]) == 0
    combo = json.loads(capsys.readouterr().out)
    assert combo["ok"] is True
    assert combo["profile"]["name"] == "main-custom"
    assert combo["triage"]["profile"] == "fast-p"

    # ray doctor --json and text output: config, env override, checkin off, redaction, non-blocking.
    commands.set_triage_checkin("off", home_root=ray_home)
    assert cli.main(["doctor", "--home", str(ray_home), "--json"]) == 0
    rep_cfg = json.loads(capsys.readouterr().out)
    assert rep_cfg["ok"] is True and rep_cfg["issues"] == [] and rep_cfg["warnings"] == []
    assert rep_cfg["triage"] == {
        "profile": "fast-p",
        "model": "",
        "follow_main": False,
        "timeout_s": 12.0,
        "proactive_checkin_s": 0.0,
        "proactive_checkin_enabled": False,
        "source": "config",
        "env_overrides": [],
    }
    assert cli.main(["doctor", "--home", str(ray_home)]) == 0
    doc_txt = capsys.readouterr().out
    assert "triage" in doc_txt and "profile=fast-p" in doc_txt and "checkin=off" in doc_txt

    # Malformed config, unknown profile, invalid env vars, and secret-like env value stay non-blocking & redacted.
    assistant_home.atomic_write_json(
        t_path,
        {"triage": {"profile": "unknown-prof", "timeout_s": "oops", "proactive_checkin_s": -9}},
        mode=0o600,
    )
    fake_tok = "demo_fake_tok_12345"
    monkeypatch.setenv("FREEHAND_TRIAGE_MODEL", "Bearer " + fake_tok)
    monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "999")
    assert cli.main(["doctor", "--home", str(ray_home), "--json"]) == 0
    raw_env_rep = capsys.readouterr().out
    assert fake_tok not in raw_env_rep
    rep_env = json.loads(raw_env_rep)
    assert rep_env["ok"] is True and rep_env["issues"] == [] and rep_env["warnings"] == []
    assert rep_env["triage"]["source"] == "env"
    assert rep_env["triage"]["model"] == "Bearer <redacted>"
    assert rep_env["triage"]["timeout_s"] == 12.0
    assert rep_env["triage"]["proactive_checkin_s"] == 180.0
    assert rep_env["triage"]["env_overrides"] == ["FREEHAND_TRIAGE_MODEL"]

    # Missing home stays read-only and returns default triage summary without crashing.
    monkeypatch.delenv("FREEHAND_TRIAGE_MODEL", raising=False)
    monkeypatch.delenv("FREEHAND_TRIAGE_TIMEOUT_S", raising=False)
    absent_home = tmp_path / "never-created-home"
    assert cli.main(["doctor", "--home", str(absent_home), "--json"]) == 1
    rep_miss = json.loads(capsys.readouterr().out)
    assert rep_miss["triage"]["source"] == "default"
    assert rep_miss["triage"]["follow_main"] is True
    assert not absent_home.exists()
