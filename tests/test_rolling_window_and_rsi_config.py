"""Regression tests for window-aware rolling rollover, model window metadata/hints, and rsi.max_turns."""
from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from freehand import cli, daemon, session
from freehand.assistant import auth_wizard, episodes, lifecycle, rolling
from freehand.assistant import home as assistant_home
from freehand.assistant import providers as asst_providers
from freehand.assistant import rsi as rsi_mod
from freehand.runtime import auth


class _MetadataModelsServer:
    """Loopback fake /models endpoint returning varied window metadata fields."""

    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = entries
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                body = json.dumps({"data": parent.entries}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _fake_auth_status() -> dict[str, Any]:
    return {
        "ok": True,
        "active_profile": "",
        "providers": [
            {
                "id": "agy-sub",
                "label": "Antigravity CLI (ACP)",
                "kind": "subscription",
                "installed": False,
                "authenticated": False,
                "active": False,
                "badge": "x",
                "status": "missing",
                "detail": "missing",
            },
        ],
    }


def _make_canonical_with_items(
    items: list[dict[str, Any]],
    *,
    model: str = "self-hosted-131k",
    context_window: int | None = None,
    last_context_tokens: int = 0,
    edited_pending: bool = False,
) -> tuple[Path, SimpleNamespace]:
    d = assistant_home.ensure_canonical_session(reset=True)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    cfg["provider"] = "openai-chat"
    cfg["model"] = model
    cfg["context_window"] = context_window
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "transcript.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    meta = {
        "turn": 3,
        "t0": 1_700_000_000.0,
        "last_context_tokens": last_context_tokens,
        "compaction_usage": {"tokens": last_context_tokens},
        "transcript_edit_pending": edited_pending,
    }
    (d / ".state").mkdir(parents=True, exist_ok=True)
    (d / ".state" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    agent = SimpleNamespace(
        cfg=dict(cfg),
        items=list(items),
        meta=dict(meta),
        transcript_sha="",
        saved_len=len(items),
        saved_bytes=0,
        edited_pending=edited_pending,
        request_ends=[1],
        context_est=None,
    )
    ctrl = SimpleNamespace(dir=d, agent=agent, fresh=False)
    return d, ctrl


def test_effective_max_tokens_clamps_across_window_tiers():
    cfg = rolling.RollingConfig(enabled=True, max_tokens=140_000, keep_turns=4)
    # Invalid / missing / bool context windows keep default 140k unchanged.
    for bad in (None, 0, -1, True, False):
        assert rolling.effective_max_tokens(cfg, context_window=bad) == 140_000
    # Standard and self-hosted windows stay strictly below window - reserve_tokens.
    assert rolling.effective_max_tokens(cfg, context_window=131_072) == 110_592
    assert rolling.effective_max_tokens(cfg, context_window=131_072) < 131_072 - 16_384
    assert rolling.effective_max_tokens(cfg, context_window=128_000) == 107_520
    assert rolling.effective_max_tokens(cfg, context_window=128_000) < 128_000 - 16_384
    assert rolling.effective_max_tokens(cfg, context_window=200_000) == 140_000
    # Small windows clamp to 70% with floor 1024 (while always staying < context_window).
    assert rolling.effective_max_tokens(cfg, context_window=8_192) == 5_734
    assert rolling.effective_max_tokens(cfg, context_window=16_384) == 11_468
    assert rolling.effective_max_tokens(cfg, context_window=1_000) == 700
    assert rolling.effective_max_tokens(cfg, context_window=1_000) < 1_000
    # Smaller user-configured rolling.max_tokens and custom compaction.reserve_tokens are honored.
    assert rolling.effective_max_tokens(rolling.RollingConfig(max_tokens=50_000), context_window=131_072) == 50_000
    session.save_setting("compaction", {"enabled": True, "reserve_tokens": 32_768})
    assert rolling.effective_max_tokens(cfg, context_window=131_072) == 94_208
    # Explicit reserve_tokens overrides config.json.
    assert rolling.effective_max_tokens(cfg, context_window=131_072, reserve_tokens=8_192) == 118_784


def test_should_rollover_and_maybe_rollover_use_observed_tokens_and_reset_stale_count():
    items = [
        {"role": "user", "content": "中文一" * 100},
        {"role": "assistant", "content": "回复一" * 50},
        {"role": "user", "content": "中文二" * 100},
        {"role": "assistant", "content": "回复二" * 50},
        {"role": "user", "content": "中文三" * 100},
        {"role": "assistant", "content": "回复三" * 50},
    ]
    cfg = rolling.RollingConfig(enabled=True, max_tokens=140_000, keep_turns=2)
    # chars/4 estimate is tiny, yet observed_tokens exceeds clamped limit for 131_072 (110_592).
    assert rolling.should_rollover(items, {}, config=cfg, context_window=131_072, observed_tokens=110_591) == (
        False,
        "",
    )
    assert rolling.should_rollover(items, {}, config=cfg, context_window=131_072, observed_tokens=True) == (
        False,
        "",
    )
    assert rolling.should_rollover(items, {}, config=cfg, context_window=131_072, observed_tokens=111_000) == (
        True,
        "threshold",
    )

    d, ctrl = _make_canonical_with_items(items, context_window=131_072, last_context_tokens=112_000)
    res_no = rolling.maybe_rollover(d, config=cfg, context_window=131_072, observed_tokens=50_000)
    assert res_no["rolled"] is False
    assert res_no["effective_max_tokens"] == 110_592
    assert res_no["clamped"] is True

    # Token scaling shrinks kept tail so post-rollover context fits below clamped limit.
    res_yes = rolling.maybe_rollover(ctrl, config=cfg, context_window=131_072, observed_tokens=112_000)
    assert res_yes["rolled"] is True
    assert res_yes["reason"] == "threshold"
    assert res_yes["effective_max_tokens"] == 110_592
    assert res_yes["clamped"] is True
    assert ctrl.agent.meta["last_context_tokens"] == 0
    assert "compaction_usage" not in ctrl.agent.meta
    disk_meta = json.loads((d / ".state" / "meta.json").read_text(encoding="utf-8"))
    assert disk_meta["last_context_tokens"] == 0
    assert "compaction_usage" not in disk_meta
    # Second immediate check does not double-roll using stale pre-rollover tokens.
    assert lifecycle.before_turn(ctrl) is None


def test_lifecycle_resolves_models_json_window_and_heals_context_full_without_corrupting_episodes(monkeypatch):
    # Register 131072 window in ~/.freehand/models.json while leaving session config.json context_window=None.
    asst_providers.merge_models_json_metadata({"my-131k-model": {"context_window": 131_072}}, overwrite=True)
    items = [
        {"role": "user", "content": "alpha question"},
        {"role": "assistant", "content": "alpha answer"},
        {"role": "user", "content": "beta question"},
        {"role": "assistant", "content": "beta answer"},
        {"role": "user", "content": "gamma overflow request"},
    ]
    d, ctrl = _make_canonical_with_items(
        items,
        model="my-131k-model",
        context_window=None,
        last_context_tokens=129_000,
    )
    assert lifecycle._resolve_controller_context_window(ctrl) == 131_072
    assert lifecycle._observed_context_tokens(ctrl) == 129_000

    # edited_pending ignores stale last_context_tokens.
    ctrl.agent.edited_pending = True
    assert lifecycle._observed_context_tokens(ctrl) is None
    ctrl.agent.edited_pending = False
    ctrl.agent.meta["transcript_edit_pending"] = False

    savor_calls: list[bool] = []
    commit_calls: list[bool] = []
    monkeypatch.setattr(lifecycle, "_record_savoring_turn", lambda *a, **kw: savor_calls.append(True))
    monkeypatch.setattr(
        assistant_home.AssistantHome,
        "commit_turn",
        lambda self, *a, **kw: commit_calls.append(True) or {"committed": True},
    )

    # When rolling is disabled, context_full does NOT roll.
    monkeypatch.setenv("FREEHAND_ROLLING_ENABLED", "0")
    assert lifecycle.after_turn(ctrl, status="context_full", summary="context full error") == {}
    assert rolling.load_epoch_state(d)["epoch_id"] == 1

    # When rolling is enabled, context_full performs lossless overflow rollover, skips episode/commit/savoring.
    monkeypatch.setenv("FREEHAND_ROLLING_ENABLED", "1")
    out = lifecycle.after_turn(ctrl, status="context_full", summary="the context no longer fits")
    assert out["rollover"]["rolled"] is True
    assert out["rollover"]["reason"] == "overflow"
    assert rolling.load_epoch_state(d)["epoch_id"] == 2
    assert not savor_calls
    assert not commit_calls

    ep_store = episodes.EpisodeStore()
    assert ep_store.stats()["episodes"] == 2  # alpha + beta only, NOT unanswered gamma or error summary
    all_user_texts = [r["user_text"] for r in ep_store.recent(limit=10)]
    all_asst_texts = [r["assistant_text"] for r in ep_store.recent(limit=10)]
    assert "gamma overflow request" not in all_user_texts
    assert not any("no longer fits" in t for t in all_asst_texts)
    # Full pre-rollover transcript (including gamma) is preserved verbatim in immutable epoch snapshot JSON.
    snap = json.loads(Path(out["rollover"]["snapshot"]).read_text(encoding="utf-8"))
    assert snap["items"] == items

    # Normal completed turn with models.json window + observed_tokens triggers threshold rollover via after_turn.
    items_ok = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "r1"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "r2"},
    ]
    d2, ctrl2 = _make_canonical_with_items(
        items_ok,
        model="my-131k-model",
        context_window=None,
        last_context_tokens=115_000,
    )
    out2 = lifecycle.after_turn(ctrl2, status="replied", summary="r2")
    assert out2["rollover"]["rolled"] is True
    assert out2["rollover"]["reason"] == "threshold"
    assert out2["rollover"]["effective_max_tokens"] == 110_592
    assert rolling.load_epoch_state(d2)["epoch_id"] == 2


def test_probe_endpoint_models_metadata_and_non_overwriting_merge(tmp_path, monkeypatch):
    srv = _MetadataModelsServer([
        {"id": "vllm-131k", "max_model_len": 131_072, "max_output_tokens": 8_192},
        {"id": "openrouter-like", "context_length": 65_536, "top_provider": {"max_completion_tokens": 4_096}},
        {"id": "nested-top", "top_provider": {"context_length": 200_000}},
        {"id": "cw-field", "context_window": 32_768},
        {"id": "bad-fields", "context_window": True, "context_length": 0, "max_model_len": -100},
    ])
    try:
        # Backward compatible default return type is list[str].
        names_only = auth_wizard.probe_endpoint_models(f"{srv.url}/v1", timeout=2.0)
        assert names_only == ["vllm-131k", "openrouter-like", "nested-top", "cw-field", "bad-fields"]

        names, meta = auth_wizard.probe_endpoint_models(f"{srv.url}/v1", timeout=2.0, include_metadata=True)
        assert names == names_only
        assert meta["vllm-131k"] == {"context_window": 131_072, "max_output_tokens": 8_192}
        assert meta["openrouter-like"] == {"context_window": 65_536, "max_output_tokens": 4_096}
        assert meta["nested-top"] == {"context_window": 200_000}
        assert meta["cw-field"] == {"context_window": 32_768}
        assert "bad-fields" not in meta

        # Pre-seed user-configured window & pricing for vllm-131k; probe merge must NOT overwrite them.
        models_path = auth.home() / "models.json"
        models_path.parent.mkdir(parents=True, exist_ok=True)
        models_path.write_text(
            json.dumps({
                "models": {
                    "vllm-131k": {
                        "context_window": 99_999,
                        "pricing": {"input": 1e-6, "cached_input": 0.0, "cache_write": 1e-6, "output": 2e-6},
                    }
                }
            }),
            encoding="utf-8",
        )
        monkeypatch.setenv("RAY_LANG", "en")
        monkeypatch.setattr(
            auth_wizard,
            "get_auth_status",
            lambda provider=None, home_root=None, timeout=5.0: _fake_auth_status(),
        )
        answers = iter(["", "1", f"{srv.url}/v1", "1", "my-vllm"])
        res = auth_wizard.run_model_picker(
            home_root=tmp_path / "ray-home",
            input_fn=lambda _p: next(answers),
            secret_fn=lambda _p: "",
            output_fn=lambda _s: None,
        )
        assert res["ok"] is True
        saved = json.loads(models_path.read_text(encoding="utf-8"))["models"]
        assert saved["vllm-131k"]["context_window"] == 99_999
        assert saved["vllm-131k"]["max_output_tokens"] == 8_192
        assert saved["vllm-131k"]["pricing"]["input"] == 1e-6
        assert saved["openrouter-like"]["context_window"] == 65_536
        assert saved["cw-field"]["context_window"] == 32_768
    finally:
        srv.close()


def test_cli_model_context_window_and_bilingual_non_blocking_notices(tmp_path, monkeypatch, capsys):
    # Pre-seed pricing on my-131k and an unrelated model entry.
    models_path = auth.home() / "models.json"
    models_path.parent.mkdir(parents=True, exist_ok=True)
    models_path.write_text(
        json.dumps({
            "models": {
                "other-model": {"context_window": 4096},
                "my-131k": {"pricing": {"input": 1e-6, "cached_input": 0.0, "cache_write": 1e-6, "output": 2e-6}},
            }
        }),
        encoding="utf-8",
    )

    # 1) Unregistered custom model emits bilingual non-blocking warnings in ray model (text & JSON).
    for lang, needle in (("zh", "未登记 context_window"), ("en", "no registered context_window")):
        monkeypatch.setenv("RAY_LANG", lang)
        assert cli.main([
            "model", "--provider", "custom",
            "--api-base", "https://custom.example/v1",
            "--model", f"unreg-{lang}",
            "--profile", f"unreg-{lang}",
            "--json",
        ]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["warnings"] and needle in payload["warnings"][0]

        assert cli.main([
            "model", "--provider", "custom",
            "--api-base", "https://custom.example/v1",
            "--model", f"unreg-{lang}",
            "--profile", f"unreg-{lang}",
        ]) == 0
        text_out = capsys.readouterr().out
        assert needle in text_out

    # 2) Invalid --context-window fails cleanly without touching models.json.
    for bad in ("0", "-5", "abc", "12.5"):
        assert cli.main([
            "model", "--provider", "custom",
            "--api-base", "https://custom.example/v1",
            "--model", "my-131k",
            "--context-window", bad,
            "--json",
        ]) == 1
        err_json = json.loads(capsys.readouterr().out)
        assert err_json["ok"] is False and "context-window" in err_json["error"]

    # 3) Explicit --context-window merges into models.json while preserving pricing & other models, and clears warning.
    monkeypatch.setenv("RAY_LANG", "en")
    assert cli.main([
        "model", "--provider", "custom",
        "--api-base", "https://custom.example/v1",
        "--model", "my-131k",
        "--profile", "my-131k-prof",
        "--context-window", "131072",
        "--json",
    ]) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True
    assert "warnings" not in ok_payload
    saved = json.loads(models_path.read_text(encoding="utf-8"))["models"]
    assert saved["my-131k"]["context_window"] == 131_072
    assert saved["my-131k"]["pricing"]["output"] == 2e-6
    assert saved["other-model"]["context_window"] == 4096

    # 4) Updating ONLY --context-window on an active custom profile preserves existing literal api_key.
    store = asst_providers.ProviderStore()
    store.add_profile(
        "keyed-custom",
        preset="custom",
        protocol="openai-chat",
        api_base="https://keyed.example/v1",
        model="keyed-unreg",
        api_key="demo-secret-token-value",
        activate=True,
    )
    assert cli.main(["model", "--context-window", "65536", "--json"]) == 0
    upd_payload = json.loads(capsys.readouterr().out)
    assert upd_payload["ok"] is True
    assert upd_payload["profile"]["has_api_key"] is True
    assert json.loads(models_path.read_text(encoding="utf-8"))["models"]["keyed-unreg"]["context_window"] == 65_536

    # 5) Subscription profiles (agy-sub) never emit missing-window warnings.
    assert cli.main(["model", "--provider", "agy", "--model", "gemini-4-neon", "--json"]) == 0
    agy_payload = json.loads(capsys.readouterr().out)
    assert agy_payload["ok"] is True and "warnings" not in agy_payload

    # 6) ray doctor reports non-blocking warning while staying ok=True / issues==[] / exit 0.
    ray_home = tmp_path / "ray-doc"
    assistant_home.AssistantHome(ray_home).ensure()
    asst_providers.ProviderStore(home_root=ray_home).add_profile(
        "custom-doc",
        preset="custom",
        protocol="openai-chat",
        api_base="https://doc.example/v1",
        model="doc-unreg-model",
        auth="none",
        activate=True,
    )
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(ray_home))
    monkeypatch.setattr(daemon, "status", lambda: {"running": True, "pid": 1234, "url": "http://127.0.0.1:18790"})
    monkeypatch.setattr(
        auth_wizard,
        "get_auth_status",
        lambda provider=None, home_root=None, timeout=3.0: {
            "ok": True,
            "active_profile": "custom-doc",
            "providers": [],
        },
    )
    for lang, needle in (("zh", "未登记 context_window"), ("en", "no registered context_window")):
        monkeypatch.setenv("RAY_LANG", lang)
        assert cli.main(["doctor", "--home", str(ray_home), "--json"]) == 0
        rep = json.loads(capsys.readouterr().out)
        assert rep["ok"] is True
        assert rep["issues"] == []
        assert len(rep["warnings"]) == 1 and needle in rep["warnings"][0]

        assert cli.main(["doctor", "--home", str(ray_home)]) == 0
        doc_txt = capsys.readouterr().out
        assert "model_window" in doc_txt and needle in doc_txt

    # Subscription active profile in doctor emits zero warnings.
    asst_providers.ProviderStore(home_root=ray_home).add_profile(
        "agy-doc",
        preset="agy-sub",
        model="agy-sub/default",
        activate=True,
    )
    monkeypatch.setattr(
        auth_wizard,
        "get_auth_status",
        lambda provider=None, home_root=None, timeout=3.0: {
            "ok": True,
            "active_profile": "agy-doc",
            "providers": [],
        },
    )
    assert cli.main(["doctor", "--home", str(ray_home), "--json"]) == 0
    rep_agy = json.loads(capsys.readouterr().out)
    assert rep_agy["ok"] is True and rep_agy["warnings"] == []


def test_rsi_max_turns_config_priority_and_validation(tmp_path, monkeypatch):
    root = tmp_path / "ray-rsi"
    root.mkdir(parents=True)
    # Default 20 when unset.
    assert rsi_mod.load_rsi_max_turns(root) == 20

    # assistant.json["rsi"]["max_turns"] respected.
    (root / "assistant.json").write_text(json.dumps({"rsi": {"max_turns": 35}}), encoding="utf-8")
    assert rsi_mod.load_rsi_max_turns(root) == 35

    # Invalid values in assistant.json fall back safely to 20.
    for bad in (True, False, 0, -5, 3.5, "12", None):
        (root / "assistant.json").write_text(json.dumps({"rsi": {"max_turns": bad}}), encoding="utf-8")
        assert rsi_mod.load_rsi_max_turns(root) == 20

    # FREEHAND_RSI_MAX_TURNS overrides valid assistant.json value; invalid env falls back to config.
    (root / "assistant.json").write_text(json.dumps({"rsi": {"max_turns": 35}}), encoding="utf-8")
    monkeypatch.setenv("FREEHAND_RSI_MAX_TURNS", "42")
    assert rsi_mod.load_rsi_max_turns(root) == 42
    for bad_env in ("0", "-3", "true", "false", "12.5", "abc"):
        monkeypatch.setenv("FREEHAND_RSI_MAX_TURNS", bad_env)
        assert rsi_mod.load_rsi_max_turns(root) == 35
    monkeypatch.delenv("FREEHAND_RSI_MAX_TURNS", raising=False)

    # Setup minimal git repo & fake hub capturing worker spawn max_turns.
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    (repo / "a.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@local", "commit", "-m", "init"],
        cwd=repo, check=True, capture_output=True,
    )

    spawned: list[dict[str, Any]] = []

    class FakeWorkers:
        def spawn(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
            spawned.append(kwargs)
            return {"id": f"w-{len(spawned)}"}

    fake_hub = SimpleNamespace(workers=FakeWorkers(), gateway=None)
    rm = rsi_mod.RsiManager(fake_hub, db_path=root / "rsi.sqlite")

    # Explicit invalid max_turns must raise RsiError (ValueError) BEFORE worktree creation.
    for bad_arg in (0, -1, True, False, 2.5, "10"):
        with pytest.raises(rsi_mod.RsiError, match="positive integer"):
            rm.run_experiment("bad turns", repo_path=repo, max_turns=bad_arg)  # type: ignore[arg-type]
    assert not spawned
    assert not (root / "rsi-worktrees").exists()

    # Manual run with max_turns=None honors assistant.json["rsi"]["max_turns"]=35.
    rm.run_experiment("manual uses config", repo_path=repo, source="manual")
    assert spawned[-1]["max_turns"] == 35

    # Autonomous run with max_turns=None honors env override FREEHAND_RSI_MAX_TURNS=42 (clamped by budget).
    monkeypatch.setenv("FREEHAND_RSI_MAX_TURNS", "42")
    rm.run_experiment("auto uses env", repo_path=repo, source="reflection")
    assert spawned[-1]["max_turns"] == 42

    # Explicit valid max_turns=7 overrides both config and env.
    rm.run_experiment("explicit override", repo_path=repo, source="owner:gateway", max_turns=7)
    assert spawned[-1]["max_turns"] == 7
