"""Offline tests for Ray v0.2.28 Wave 1 Lane 1 triage enhancements."""
from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from fake_providers import FakeChat
from freehand.assistant import home as assistant_home
from freehand.assistant import providers as asst_providers
from freehand.gateway import triage


def _synth_token() -> str:
    return "".join(["s", "k", "-", "test", "0000", "1111", "2222"])


@pytest.fixture(autouse=True)
def _clear_triage_env(monkeypatch):
    for key in (
        "FREEHAND_TRIAGE_PROFILE",
        "FREEHAND_TRIAGE_MODEL",
        "FREEHAND_TRIAGE_TIMEOUT_S",
        "FREEHAND_PROACTIVE_CHECKIN_S",
    ):
        monkeypatch.delenv(key, raising=False)


def test_load_triage_config_defaults_validation_env_and_readonly(tmp_path, monkeypatch):
    root = tmp_path / "ray-cfg"
    # Read-only when directory and assistant.json do not exist.
    assert triage.load_triage_config(root) == {
        "profile": "",
        "model": "",
        "timeout_s": 12.0,
        "proactive_checkin_s": 180.0,
    }
    assert not root.exists()

    root.mkdir()
    cfg_path = root / "assistant.json"
    cfg_path.write_text("{not valid json", encoding="utf-8")
    assert triage.load_triage_config(root)["timeout_s"] == 12.0

    cfg_path.write_text(
        json.dumps({
            "triage": {
                "profile": " fast-prof ",
                "model": " fast-model ",
                "timeout_s": 22.5,
                "proactive_checkin_s": 60,
            },
        }),
        encoding="utf-8",
    )
    assert triage.load_triage_config(root) == {
        "profile": "fast-prof",
        "model": "fast-model",
        "timeout_s": 22.5,
        "proactive_checkin_s": 60.0,
    }

    # Invalid types and out-of-range values fall back safely to defaults.
    for bad_timeout in (True, False, None, "", "abc", "nan", "inf", -1, 0, 2.9, 45.1):
        cfg_path.write_text(json.dumps({"triage": {"timeout_s": bad_timeout}}), encoding="utf-8")
        assert triage.load_triage_config(root)["timeout_s"] == 12.0

    for bad_checkin in (True, False, None, "", "abc", "nan", "inf", -5, 5.0, 14.9, 1800.1):
        cfg_path.write_text(json.dumps({"triage": {"proactive_checkin_s": bad_checkin}}), encoding="utf-8")
        assert triage.load_triage_config(root)["proactive_checkin_s"] == 180.0

    # Zero disables proactive check-ins; boundary values 3.0 / 45.0 / 15.0 / 1800.0 are valid.
    cfg_path.write_text(
        json.dumps({"triage": {"timeout_s": 3.0, "proactive_checkin_s": 0}}),
        encoding="utf-8",
    )
    assert triage.load_triage_config(root)["timeout_s"] == 3.0
    assert triage.load_triage_config(root)["proactive_checkin_s"] == 0.0

    cfg_path.write_text(
        json.dumps({"triage": {"timeout_s": 45.0, "proactive_checkin_s": 1800.0}}),
        encoding="utf-8",
    )
    assert triage.load_triage_config(root)["timeout_s"] == 45.0
    assert triage.load_triage_config(root)["proactive_checkin_s"] == 1800.0

    # Env overrides valid file values; invalid env values retain validated file values.
    cfg_path.write_text(
        json.dumps({
            "triage": {
                "profile": "file-prof",
                "model": "file-model",
                "timeout_s": 20.0,
                "proactive_checkin_s": 90.0,
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("FREEHAND_TRIAGE_PROFILE", "env-prof")
    monkeypatch.setenv("FREEHAND_TRIAGE_MODEL", "env-model")
    monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "18.5")
    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "15")
    assert triage.load_triage_config(root) == {
        "profile": "env-prof",
        "model": "env-model",
        "timeout_s": 18.5,
        "proactive_checkin_s": 15.0,
    }

    monkeypatch.setenv("FREEHAND_TRIAGE_PROFILE", "bad\nprofile")
    monkeypatch.setenv("FREEHAND_TRIAGE_MODEL", "   ")
    monkeypatch.setenv("FREEHAND_TRIAGE_TIMEOUT_S", "999")
    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "5")
    assert triage.load_triage_config(root) == {
        "profile": "file-prof",
        "model": "file-model",
        "timeout_s": 20.0,
        "proactive_checkin_s": 90.0,
    }

    monkeypatch.setenv("FREEHAND_PROACTIVE_CHECKIN_S", "0")
    assert triage.load_triage_config(root)["proactive_checkin_s"] == 0.0


def test_load_persona_cue_strips_markdown_redacts_and_fails_quietly(tmp_path):
    missing = tmp_path / "missing-home"
    assert triage.load_persona_cue(missing) == ""

    dir_as_file = tmp_path / "dir-home"
    (dir_as_file / "SELF.md").mkdir(parents=True)
    assert triage.load_persona_cue(dir_as_file) == ""

    root = tmp_path / "ray-persona"
    root.mkdir()
    self_md = root / "SELF.md"
    self_md.write_text(assistant_home.DEFAULT_SELF_MD, encoding="utf-8")
    cue = triage.load_persona_cue(root)
    assert "Ray" in cue
    assert "# SELF" not in cue
    assert "核心品质" not in cue
    assert len(cue) <= 400

    secret = _synth_token()
    noisy = (
        "---\nname: Ray\n---\n"
        "# Heading\n"
        "<!-- secret\ncomment -->\n"
        "```python\nprint('ignore me')\n```\n"
        "---\n"
        f"> Crisp human tone with token {secret} and calm clarity.\n"
        "Second line of opening paragraph.\n\n"
        "## Next Section\n"
        "Should not appear here.\n"
    )
    self_md.write_text(noisy, encoding="utf-8")
    parsed = triage.load_persona_cue(root, max_chars=200)
    assert "Crisp human tone" in parsed
    assert "Second line of opening paragraph." in parsed
    assert "ignore me" not in parsed
    assert "comment" not in parsed
    assert "Next Section" not in parsed
    assert "Should not appear" not in parsed
    assert secret not in parsed
    assert len(parsed) <= 200

    assert len(triage.load_persona_cue(root, max_chars=12)) == 12
    assert len(triage.load_persona_cue(root, max_chars=1)) == 1
    assert triage.load_persona_cue(root, max_chars=0) == ""
    assert triage.load_persona_cue(root, max_chars=-5) == ""


def test_fast_profile_routing_and_seamless_main_fallback(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="freehand.gateway.triage")
    store = asst_providers.ProviderStore()
    fake_key = _synth_token()

    # 1. Fast profile succeeds -> main server is never called, tools=[].
    fast_ok = FakeChat([{"content": '{"route":"quick_reply","ack":"","reply":"fast reply"}'}])
    main_unused = FakeChat([{"content": '{"route":"defer","ack":"main","reply":""}'}])
    try:
        store.add_profile(
            "fast-ok",
            protocol="openai-chat",
            api_base=fast_ok.url,
            model="fast-mini",
            api_key=fake_key,
        )
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-ok",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_unused.url,
                "auth": "none",
            }),
        )
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Explain backoff briefly",
            triage_config={"profile": "fast-ok", "timeout_s": 8.0},
        )
        assert out == {"route": "quick_reply", "ack": "", "reply": "fast reply"}
        assert len(fast_ok.requests) == 1
        assert fast_ok.requests[0].get("model") == "fast-mini"
        assert fast_ok.requests[0].get("tools") == []
        assert len(main_unused.requests) == 0
    finally:
        fast_ok.close()
        main_unused.close()

    # 2. Fast profile HTTP 500 -> falls back seamlessly to main server; key redacted in logs.
    caplog.clear()
    fast_err = FakeChat([("error", 500, {"error": {"message": f"boom {fake_key}"}})])
    main_ok = FakeChat([{"content": '{"route":"steer","ack":"got it","reply":""}'}])
    try:
        store.add_profile(
            "fast-err",
            protocol="openai-chat",
            api_base=fast_err.url,
            model="fast-mini",
            api_key=fake_key,
        )
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-err",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_ok.url,
                "auth": "none",
            }),
        )
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Also update the changelog note",
            triage_config={"profile": "fast-err", "timeout_s": 8.0},
        )
        assert out == {"route": "steer", "ack": "got it", "reply": ""}
        assert len(fast_err.requests) == 1
        assert len(main_ok.requests) == 1
        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert "fast_fallback" in joined
        assert fake_key not in joined
    finally:
        fast_err.close()
        main_ok.close()

    # 3. Fast profile malformed JSON -> falls back seamlessly to main server.
    fast_bad_json = FakeChat([{"content": "definitely not json"}])
    main_json_ok = FakeChat([{"content": '{"route":"defer","ack":"later","reply":""}'}])
    try:
        store.add_profile(
            "fast-bad",
            protocol="openai-chat",
            api_base=fast_bad_json.url,
            model="fast-mini",
        )
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-bad",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_json_ok.url,
                "auth": "none",
            }),
        )
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Refactor the log shipper next",
            triage_config={"profile": "fast-bad", "timeout_s": 8.0},
        )
        assert out == {"route": "defer", "ack": "later", "reply": ""}
        assert len(fast_bad_json.requests) == 1
        assert len(main_json_ok.requests) == 1
    finally:
        fast_bad_json.close()
        main_json_ok.close()

    # 4. Fast profile timeout -> cancels fast call and falls back to main within budget.
    release = threading.Event()

    def _slow_reply(_body):
        release.wait(timeout=3.0)
        return {"content": '{"route":"defer","ack":"late","reply":""}'}

    fast_slow = FakeChat([_slow_reply])
    main_fast = FakeChat([{"content": '{"route":"quick_reply","ack":"","reply":"main saved it"}'}])
    try:
        store.add_profile(
            "fast-slow",
            protocol="openai-chat",
            api_base=fast_slow.url,
            model="fast-mini",
        )
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-slow",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_fast.url,
                "auth": "none",
            }),
        )
        t0 = time.monotonic()
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Can you clarify the retry cap?",
            timeout_s=0.6,
            triage_config={"profile": "fast-slow"},
        )
        assert out == {"route": "quick_reply", "ack": "", "reply": "main saved it"}
        assert (time.monotonic() - t0) < 2.0
        assert len(main_fast.requests) == 1
    finally:
        release.set()
        fast_slow.close()
        main_fast.close()

    # 5. Missing profile -> logs warning and falls back to main without crashing.
    caplog.clear()
    main_missing = FakeChat([{"content": '{"route":"steer","ack":"ok","reply":""}'}])
    try:
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-miss",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_missing.url,
                "auth": "none",
            }),
        )
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Keep logs concise",
            triage_config={"profile": "does-not-exist", "timeout_s": 6.0},
        )
        assert out == {"route": "steer", "ack": "ok", "reply": ""}
        assert len(main_missing.requests) == 1
        assert any("fast_profile_error" in r.getMessage() for r in caplog.records)
    finally:
        main_missing.close()

    # 6. Model override without profile tries overridden model first, then base model.
    override_srv = FakeChat([
        ("error", 500, {"error": {"message": "override down"}}),
        {"content": '{"route":"quick_reply","ack":"","reply":"base ok"}'},
    ])
    try:
        ctrl = SimpleNamespace(
            dir=tmp_path / "sess-ov",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "base-model",
                "api_base": override_srv.url,
                "auth": "none",
            }),
        )
        out = triage.classify_and_maybe_reply(
            ctrl,
            "Is this endpoint idempotent?",
            triage_config={"model": "fast-override", "timeout_s": 6.0},
        )
        assert out == {"route": "quick_reply", "ack": "", "reply": "base ok"}
        assert [req.get("model") for req in override_srv.requests] == ["fast-override", "base-model"]
    finally:
        override_srv.close()


def test_build_live_status_reply_with_workers_and_compat(monkeypatch):
    monkeypatch.setenv("RAY_LANG", "zh")
    plain = triage.build_live_status_reply(
        "进展怎么样",
        active_turn_text="排查网关重连",
        active_tool_count=2,
        elapsed_s=25.0,
    )
    assert "排查网关重连" not in plain
    assert "已执行" not in plain
    assert "「" not in plain
    assert plain == triage.synthesize_status_reply(
        "进展怎么样",
        active_turn_text="排查网关重连",
        active_tool_count=2,
        elapsed_s=25.0,
    )

    now = time.time()
    # One running worker + terminal worker (must be ignored); keeps step info, avoids prompt echo.
    one_zh = triage.build_live_status_reply(
        "进展怎么样",
        active_turn_text="修日志格式",
        active_recent_steps=["pytest -q tests/test_a.py"],
        elapsed_s=18.0,
        active_workers=[
            {"id": "w-1", "title": "全量构建", "status": "running", "elapsed_s": 42.0},
            {"id": "w-done", "title": "已完成旧任务", "status": "completed", "elapsed_s": 99.0},
        ],
    )
    assert "修日志格式" not in one_zh
    assert "pytest -q tests/test_a.py" in one_zh
    assert "全量构建" in one_zh
    assert "运行中" in one_zh
    assert "已完成旧任务" not in one_zh
    assert "已执行" not in one_zh

    # Two workers (running + queued via started_at) and non-repeating via recent_conversation.
    two_zh = triage.build_live_status_reply(
        "还在跑吗",
        active_turn_text="修日志格式",
        elapsed_s=30.0,
        active_workers=[
            {"id": "w-1", "title": "全量构建", "status": "running", "started_at": now - 65.0},
            {"id": "w-2", "title": "数据导出", "status": "queued"},
        ],
    )
    assert "修日志格式" not in two_zh
    assert "全量构建" in two_zh and "数据导出" in two_zh and "排队中" in two_zh
    two_zh_alt = triage.build_live_status_reply(
        "还在跑吗",
        active_turn_text="修日志格式",
        elapsed_s=30.0,
        active_workers=[
            {"id": "w-1", "title": "全量构建", "status": "running", "started_at": now - 65.0},
            {"id": "w-2", "title": "数据导出", "status": "queued"},
        ],
        recent_conversation=[{"role": "assistant", "text": two_zh}],
    )
    assert two_zh_alt != two_zh

    # Three+ workers in English without echoing raw active_turn_text or tool counters.
    monkeypatch.setenv("RAY_LANG", "en")
    three_en = triage.build_live_status_reply(
        "any updates?",
        active_turn_text="Refactor retry logic",
        active_tool_count=1,
        elapsed_s=40.0,
        active_workers=[
            {"id": "w-1", "title": "nightly build", "status": "running", "elapsed_s": 75.0},
            {"id": "w-2", "title": "csv export", "status": "queued"},
            {"id": "w-3", "title": "doc sync", "status": "running", "elapsed_s": 12.0},
        ],
    )
    assert "Refactor retry logic" not in three_en
    assert "tool step" not in three_en
    assert "nightly build" in three_en
    assert "csv export" in three_en
    assert "1 other background worker" in three_en


def test_is_natural_interrupt_request_precision():
    positives = (
        "先停一下",
        "别跑了，听我说",
        "算了先停下",
        "停一下",
        "先停下",
        "暂停一下",
        "先暂停",
        "别做了",
        "算了别跑了",
        "先别管这个了",
        "停掉吧",
        "打住",
        "先停一下，听我说",
        "能先停一下吗",
        "hold on, stop that",
        "pause please",
        "please pause",
        "stop please",
        "stop that",
        "stop it",
        "stop and listen",
        "wait, stop and listen to me",
        "never mind, stop",
        "cancel that",
        "abort please",
        "can you pause for a second?",
        "hold on, listen to me",
        "wait, listen to me",
    )
    negatives = (
        "检查为什么服务停了",
        "修一下暂停按钮",
        "帮我给播放器加一个暂停功能",
        "先别推送，继续改代码",
        "你在干什么",
        "怎么停下来了",
        "别加任务里",
        "先别合并",
        "Fix the pause button",
        "Check why the service stopped",
        "hold on, let me paste logs",
        "don't stop running the tests",
        "stop adding my questions to the task",
        "what are you doing?",
        "wait",
        "hold on",
        "pause button is broken",
        "",
    )
    for phrase in positives:
        assert triage.is_natural_interrupt_request(phrase) is True, f"expected True for {phrase!r}"
    for phrase in negatives:
        assert triage.is_natural_interrupt_request(phrase) is False, f"expected False for {phrase!r}"


def test_build_proactive_checkin_message_bilingual_and_redacted(monkeypatch):
    secret = _synth_token()
    banned = ("跟你说一声", "还在推进（约", "已做 ", "已跑 ", "这一步已跑", "Quick heads-up", "step(s) in")

    monkeypatch.setenv("RAY_LANG", "zh")
    zh_retry = triage.build_proactive_checkin_message(
        f"升级网关 {secret}",
        elapsed_s=195.0,
        retrying=True,
        doing="Check if ZSpace mounted",
        tool_name="bash",
        tool_count=4,
    )
    zh_first = triage.build_proactive_checkin_message(
        "帮我装 rclone 配极空间同步",
        elapsed_s=185.0,
        step_elapsed_s=25.0,
        doing="Install rclone package",
        tool_name="bash",
        tool_count=4,
    )
    zh_second = triage.build_proactive_checkin_message(
        "帮我装 rclone 配极空间同步",
        elapsed_s=220.0,
        step_elapsed_s=20.0,
        doing="Install rclone package",
        tool_count=5,
        checkin_index=2,
    )
    zh_stalled = triage.build_proactive_checkin_message(
        "跑回归测试",
        elapsed_s=620.0,
        step_elapsed_s=190.0,
    )
    assert "重试" in zh_retry
    assert zh_first != zh_retry and zh_second != zh_first and zh_second != zh_retry
    assert zh_stalled == zh_second
    for text in (zh_retry, zh_first, zh_second, zh_stalled):
        assert secret not in text
        assert "升级网关" not in text and "rclone" not in text and "跑回归测试" not in text
        assert "Check if ZSpace" not in text and "Install rclone" not in text and "bash" not in text
        assert "约 " not in text
        assert not any(tok in text for tok in banned)

    monkeypatch.setenv("RAY_LANG", "en")
    en_retry = triage.build_proactive_checkin_message(
        "deploy checks", elapsed_s=190.0, retrying=True, doing="git status"
    )
    en_first = triage.build_proactive_checkin_message(
        "audit logs", elapsed_s=185.0, step_elapsed_s=22.0, tool_name="bash", tool_count=3
    )
    en_second = triage.build_proactive_checkin_message(
        "audit logs", elapsed_s=650.0, step_elapsed_s=190.0, tool_name="bash", tool_count=6, checkin_index=2
    )
    assert "retrying" in en_retry.lower()
    assert en_first != en_retry and en_second != en_first and en_second != en_retry
    for text in (en_retry, en_first, en_second):
        assert "deploy checks" not in text and "audit logs" not in text
        assert "git status" not in text and "bash" not in text
        assert "~" not in text
        assert not any(tok in text for tok in banned)

    # Explicit lang overrides RAY_LANG.
    forced_zh = triage.build_proactive_checkin_message("audit logs", elapsed_s=185.0, lang="zh")
    assert forced_zh == zh_first
    forced_en = triage.build_proactive_checkin_message("整理周报", elapsed_s=185.0, lang="en")
    assert forced_en == en_first


def test_generate_proactive_checkin_message_llm_persona_and_filters(tmp_path, monkeypatch):
    root = tmp_path / "ci-home"
    root.mkdir()
    monkeypatch.setenv("FREEHAND_ASSISTANT_HOME", str(root))
    (root / "SELF.md").write_text("# SELF\n\n我是说话利落的伙伴 Ray。\n", encoding="utf-8")
    store = asst_providers.ProviderStore()
    fake_key = _synth_token()
    seen_sys_zh: list[str] = []

    # 1. Fast profile via FakeChat with SELF.md persona cue (zh and en), main untouched, tools=[].
    fast_zh = FakeChat([
        {"content": "正在帮你装 rclone 和配极空间同步工具，弄好马上发你。"},
    ])
    fast_en = FakeChat([
        {"content": "Still setting up rclone and the backup script — I'll send it over as soon as it's ready."},
    ])
    main_unused = FakeChat([{"content": "unused"}])
    try:
        store.add_profile("ci-zh", protocol="openai-chat", api_base=fast_zh.url, model="mini-zh", api_key=fake_key)
        store.add_profile("ci-en", protocol="openai-chat", api_base=fast_en.url, model="mini-en", api_key=fake_key)
        ctrl = SimpleNamespace(
            dir=tmp_path / "ci-sess",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_unused.url,
                "auth": "none",
            }),
        )

        monkeypatch.setenv("RAY_LANG", "zh")
        got_zh = triage.generate_proactive_checkin_message(
            ctrl,
            "帮我把极空间自动备份脚本部署好",
            elapsed_s=190.0,
            doing="Install rclone package",
            triage_config={"profile": "ci-zh", "timeout_s": 12.0},
        )
        assert got_zh == "正在帮你装 rclone 和配极空间同步工具，弄好马上发你。"
        assert len(fast_zh.requests) == 1
        assert fast_zh.requests[0].get("model") == "mini-zh"
        assert fast_zh.requests[0].get("tools") == []
        seen_sys_zh.append(json.dumps(fast_zh.requests[0], ensure_ascii=False))
        assert "说话利落的伙伴 Ray" in seen_sys_zh[0]
        assert "SKIP" in seen_sys_zh[0]
        assert "第二次提醒" not in seen_sys_zh[0]
        assert len(main_unused.requests) == 0

        monkeypatch.setenv("RAY_LANG", "en")
        got_en = triage.generate_proactive_checkin_message(
            ctrl,
            "Set up automated nightly backup to NAS",
            elapsed_s=190.0,
            doing="Install rclone package",
            triage_config={"profile": "ci-en", "timeout_s": 12.0},
        )
        assert got_en == "Still setting up rclone and the backup script — I'll send it over as soon as it's ready."
        assert len(fast_en.requests) == 1
        assert fast_en.requests[0].get("model") == "mini-en"
        assert fast_en.requests[0].get("tools") == []
        seen_sys_en = json.dumps(fast_en.requests[0], ensure_ascii=False)
        assert "SKIP" in seen_sys_en
        assert "second/stalled" not in seen_sys_en
        assert len(main_unused.requests) == 0
    finally:
        fast_zh.close()
        fast_en.close()
        main_unused.close()

    # 1b. Fast profile returning SKIP returns "" immediately without calling main fallback server.
    fast_skip = FakeChat([{"content": '"SKIP."'}])
    main_skip_unused = FakeChat([{"content": "不该调用主模型。"}])
    try:
        store.add_profile("ci-skip", protocol="openai-chat", api_base=fast_skip.url, model="mini-s", api_key=fake_key)
        ctrl_skip = SimpleNamespace(
            dir=tmp_path / "ci-skip-sess",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": main_skip_unused.url,
                "auth": "none",
            }),
        )
        assert triage.generate_proactive_checkin_message(
            ctrl_skip,
            "整理一下日志",
            elapsed_s=200.0,
            lang="zh",
            triage_config={"profile": "ci-skip", "timeout_s": 8.0},
        ) == ""
        assert len(fast_skip.requests) == 1
        assert len(main_skip_unused.requests) == 0
    finally:
        fast_skip.close()
        main_skip_unused.close()

    # 2. Strip <think>, markdown fences, and outer quotes.
    ctrl_r = SimpleNamespace(dir=tmp_path / "ci-runner", agent=None)
    monkeypatch.setenv("RAY_LANG", "zh")
    wrapped = (
        '<think>先想想怎么说得自然一点</think>\n'
        '```\n“正在跑备份脚本并核对目录，弄好马上发你。”\n```'
    )
    assert triage.generate_proactive_checkin_message(
        ctrl_r, "配置自动备份", runner=lambda _p: wrapped
    ) == "正在跑备份脚本并核对目录，弄好马上发你。"

    # 2b. AI SKIP variants all return "" cleanly (never treated as rejection or canned fallback).
    skip_variants = (
        "SKIP",
        "skip",
        "SKIP.",
        '"SKIP."',
        '"SKIP".',
        "SKIP!",
        "SKIP。",
        "[SKIP]",
        "SKIP: almost done",
        "<think>快收尾了</think>\nSKIP",
        "```\nSKIP.\n```",
    )
    for variant in skip_variants:
        assert triage.generate_proactive_checkin_message(
            ctrl_r, "配置自动备份", lang="zh", runner=lambda _p, v=variant: v
        ) == "", f"expected '' for SKIP variant {variant!r}"

    # 3. Post-filter rejections stay silent ("") instead of sending a canned fallback template.
    bad_zh_outputs = (
        "",
        "   ",
        "<think>只有思考没有正文</think>",
        "好" * 165,
        "跟你说一声，这边还在处理。",
        "还在推进（约 3 分钟），稍等。",
        "已做 4 步，马上好。",
        "这一步已跑 2 分钟，继续盯着。",
        "「帮我配置极空间和云盘的增量同步任务」还在处理中。",
        "还在忙帮我配置极空间和云盘的增量同步任务这件事，弄完发你。",
        "正在 Check if ZSpace...，稍等一会儿。",
        "正在跑 Install rclone...，弄好马上发你。",
        "正在跑 pytest -q tests/test_a.py，稍等。",
        "正在处理 Check if ZSpace 挂载状态，弄好发你。",
        "正在跑 ZSpace mount 检查，稍等一会儿。",
        "Still working on it right now.",
        f"正在用 {fake_key} 调用接口，稍等。",
        '{"route":"quick_reply","reply":"正在处理"}',
    )
    for bad in bad_zh_outputs:
        res = triage.generate_proactive_checkin_message(
            ctrl_r,
            "帮我配置极空间和云盘的增量同步任务",
            doing="ZSpace mount check",
            lang="zh",
            runner=lambda _p, b=bad: b,
        )
        assert res == "", f"expected '' for {bad!r}, got {res!r}"

    bad_en_outputs = (
        "Quick heads-up — still moving along.",
        "2 step(s) in, still running.",
        'Still working on "Please configure automated nightly backups to remote storage".',
        "Still trying to configure automated nightly backups to remote right now.",
        "正在帮你处理，弄好马上发你。",
        'Still running "Install rclone package for sync" — almost done.',
    )
    for bad in bad_en_outputs:
        res = triage.generate_proactive_checkin_message(
            ctrl_r,
            "Please configure automated nightly backups to remote storage",
            doing="Install rclone package for sync",
            lang="en",
            runner=lambda _p, b=bad: b,
        )
        assert res == "", f"expected '' for {bad!r}, got {res!r}"

    # 3b. Unavailable client (agent=None, no profile/model) returns "".
    assert triage.generate_proactive_checkin_message(
        ctrl_r, "备份任务", lang="zh", triage_config={"profile": "", "model": ""}
    ) == ""

    # 4. Timeout and HTTP 500 error stay silent ("") within budget.
    release = threading.Event()

    def _slow_ci(_p: str) -> str:
        release.wait(timeout=2.0)
        return "太晚了不该出现。"

    t0 = time.monotonic()
    timed = triage.generate_proactive_checkin_message(
        ctrl_r, "备份任务", lang="zh", timeout_s=0.1, runner=_slow_ci
    )
    release.set()
    assert (time.monotonic() - t0) < 1.0
    assert timed == ""

    err_srv = FakeChat([("error", 500, {"error": {"message": "boom"}})])
    try:
        err_ctrl = SimpleNamespace(
            dir=tmp_path / "ci-err",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "main-heavy",
                "api_base": err_srv.url,
                "auth": "none",
            }),
        )
        err_res = triage.generate_proactive_checkin_message(err_ctrl, "备份任务", lang="zh", timeout_s=2.0)
        assert err_res == ""
    finally:
        err_srv.close()


def test_six_way_routing_validation_prompts_and_peer_bot_redlines(tmp_path, monkeypatch):
    monkeypatch.setenv("RAY_LANG", "zh")
    ctrl = SimpleNamespace(
        dir=tmp_path / "sess-6",
        agent=SimpleNamespace(cfg={"provider": "openai-chat", "model": "m"}),
    )
    active_workers = [
        {"id": "w-alpha", "title": "日志归档", "status": "running", "elapsed_s": 35.0},
        {"id": "w-done", "title": "旧任务", "status": "completed", "elapsed_s": 10.0},
    ]
    seen_prompts: list[str] = []

    def _capture(reply: str):
        def _runner(prompt: str) -> str:
            seen_prompts.append(prompt)
            return reply
        return _runner

    # Legacy 3-route exact dict compatibility.
    for raw, expected in (
        ('{"route":"quick_reply","ack":"","reply":"可直接答"}', {"route": "quick_reply", "ack": "", "reply": "可直接答"}),
        ('{"route":"steer","ack":"好嘞","reply":""}', {"route": "steer", "ack": "好嘞", "reply": ""}),
        ('{"route":"defer","ack":"稍后","reply":""}', {"route": "defer", "ack": "稍后", "reply": ""}),
        ('{"route":"interrupt","ack":"先停","reply":""}', {"route": "interrupt", "ack": "先停", "reply": ""}),
    ):
        res = triage.classify_and_maybe_reply(
            ctrl,
            "test",
            active_workers=active_workers,
            persona_cue="语气像可靠伙伴",
            recent_conversation=[{"role": "user", "text": "上一句"}, {"role": "assistant", "text": "上一答"}],
            runner=_capture(raw),
        )
        assert res == expected
        assert set(res.keys()) == {"route", "ack", "reply"}

    assert "w-alpha" in seen_prompts[0]
    assert "w-done" not in seen_prompts[0]
    assert "上一句" in seen_prompts[0] and "上一答" in seen_prompts[0]

    # System prompt carries persona cue and 宁合勿拆 guidance in zh & en.
    sys_zh, _usr_zh = triage._build_triage_prompts(
        "开个任务", persona_cue="语气沉稳", active_workers=active_workers
    )
    assert "宁合勿拆" in sys_zh and "语气沉稳" in sys_zh
    monkeypatch.setenv("RAY_LANG", "en")
    sys_en, _usr_en = triage._build_triage_prompts(
        "start a task", persona_cue="Calm concise partner", active_workers=active_workers
    )
    assert "prefer consolidating over splitting" in sys_en and "Calm concise partner" in sys_en

    # steer_worker valid ID succeeds; unknown/terminal ID, empty message, or no workers downgrade to defer.
    monkeypatch.setenv("RAY_LANG", "zh")
    sw_ok = triage.classify_and_maybe_reply(
        ctrl,
        "让日志归档只扫最近三天",
        active_workers=active_workers,
        runner=_capture(
            '{"route":"steer_worker","ack":"已转达","target_worker_id":"w-alpha","worker_message":"只扫最近3天"}'
        ),
    )
    assert sw_ok == {
        "route": "steer_worker",
        "ack": "已转达",
        "reply": "",
        "target_worker_id": "w-alpha",
        "worker_message": "只扫最近3天",
    }

    for bad_json, workers_arg in (
        ('{"route":"steer_worker","ack":"stale","target_worker_id":"w-ghost","worker_message":"do x"}', active_workers),
        ('{"route":"steer_worker","ack":"stale","target_worker_id":"w-done","worker_message":"do x"}', active_workers),
        ('{"route":"steer_worker","ack":"stale","target_worker_id":"w-alpha","worker_message":"  "}', active_workers),
        ('{"route":"steer_worker","ack":"stale","target_worker_id":"w-alpha","worker_message":"do x"}', []),
    ):
        downgraded = triage.classify_and_maybe_reply(
            ctrl,
            "补充给后台任务",
            active_workers=workers_arg,
            runner=_capture(bad_json),
        )
        assert downgraded["route"] == "defer"
        assert downgraded["ack"] != "stale"
        assert set(downgraded.keys()) == {"route", "ack", "reply"}

    # spawn_worker valid payload succeeds; missing title or prompt downgrades to defer.
    sp_ok = triage.classify_and_maybe_reply(
        ctrl,
        "顺便单独去调研一下某新方案",
        active_workers=active_workers,
        runner=_capture(
            '{"route":"spawn_worker","ack":"另开后台跑","worker_title":"方案调研","worker_prompt":"独立调研并输出总结"}'
        ),
    )
    assert sp_ok == {
        "route": "spawn_worker",
        "ack": "另开后台跑",
        "reply": "",
        "worker_title": "方案调研",
        "worker_prompt": "独立调研并输出总结",
    }
    for bad_spawn in (
        '{"route":"spawn_worker","ack":"bad","worker_title":"","worker_prompt":"brief"}',
        '{"route":"spawn_worker","ack":"bad","worker_title":"Title","worker_prompt":"   "}',
    ):
        downgraded = triage.classify_and_maybe_reply(ctrl, "单独开任务", runner=_capture(bad_spawn))
        assert downgraded["route"] == "defer"
        assert downgraded["ack"] != "bad"

    # Deterministic interrupt fast path (runner=None, not peer bot).
    fast_int = triage.classify_and_maybe_reply(ctrl, "先停一下，听我说", active_turn_text="分析日志")
    assert fast_int["route"] == "interrupt"
    assert "分析日志" in fast_int["ack"]

    # Peer bot redline: blocks LLM-returned interrupt / steer_worker / spawn_worker AND fast paths.
    for blocked in (
        '{"route":"interrupt","ack":"stop","reply":""}',
        '{"route":"steer_worker","ack":"s","target_worker_id":"w-alpha","worker_message":"hi"}',
        '{"route":"spawn_worker","ack":"s","worker_title":"T","worker_prompt":"P"}',
    ):
        res_bot = triage.classify_and_maybe_reply(
            ctrl,
            "stop that",
            is_peer_bot=True,
            active_workers=active_workers,
            runner=_capture(blocked),
        )
        assert res_bot == {"route": "defer", "ack": "", "reply": ""}

    assert triage.fallback_busy_decision("先停一下", is_peer_bot=True) == {
        "route": "defer",
        "ack": "",
        "reply": "",
    }
    fb_int = triage.fallback_busy_decision("先停一下", active_turn_text="排查配置")
    assert fb_int["route"] == "interrupt" and "排查配置" in fb_int["ack"]

    # Peer bot sending pure interrupt/status with runner=None must not hit human fast path.
    srv = FakeChat([
        {"content": '{"route":"interrupt","ack":"nope","reply":""}'},
        {"content": '{"route":"defer","ack":"ok","reply":""}'},
    ])
    try:
        bot_ctrl = SimpleNamespace(
            dir=tmp_path / "sess-bot",
            agent=SimpleNamespace(cfg={
                "provider": "openai-chat",
                "model": "mock-chat",
                "api_base": srv.url,
                "auth": "none",
            }),
        )
        r1 = triage.classify_and_maybe_reply(bot_ctrl, "先停一下", is_peer_bot=True)
        assert r1 == {"route": "defer", "ack": "", "reply": ""}
        assert len(srv.requests) == 1
        r2 = triage.classify_and_maybe_reply(bot_ctrl, "你在干什么", is_peer_bot=True)
        assert r2 == {"route": "defer", "ack": "ok", "reply": ""}
        assert len(srv.requests) == 2
    finally:
        srv.close()


def test_default_new_acks_bilingual_and_non_repeating(monkeypatch):
    monkeypatch.setenv("RAY_LANG", "zh")
    i1 = triage.default_interrupt_ack("先停一下", active_turn_text="日志清理")
    i2 = triage.default_interrupt_ack("先停一下", active_turn_text="日志清理", previous_reply=i1)
    assert i1 != i2 and "日志清理" in i1

    sw1 = triage.default_steer_worker_ack("改一下", worker_title="数据导出", worker_id="w-1")
    sw2 = triage.default_steer_worker_ack("改一下", worker_title="数据导出", worker_id="w-1", previous_reply=sw1)
    assert sw1 != sw2 and "数据导出" in sw1

    sp1 = triage.default_spawn_worker_ack("调研", worker_title="新框架调研")
    sp2 = triage.default_spawn_worker_ack("调研", worker_title="新框架调研", previous_reply=sp1)
    assert sp1 != sp2 and "新框架调研" in sp1

    monkeypatch.setenv("RAY_LANG", "en")
    ei1 = triage.default_interrupt_ack("pause please", active_turn_text="log cleanup")
    ei2 = triage.default_interrupt_ack("pause please", active_turn_text="log cleanup", previous_reply=ei1)
    assert ei1 != ei2 and "log cleanup" in ei1

    esw1 = triage.default_steer_worker_ack("tweak it", worker_title="csv export", worker_id="w-1")
    esw2 = triage.default_steer_worker_ack("tweak it", worker_title="csv export", worker_id="w-1", previous_reply=esw1)
    assert esw1 != esw2 and "csv export" in esw1

    esp1 = triage.default_spawn_worker_ack("research", worker_title="doc audit")
    esp2 = triage.default_spawn_worker_ack("research", worker_title="doc audit", previous_reply=esp1)
    assert esp1 != esp2 and "doc audit" in esp1


def test_parse_triage_json_supports_aliases_and_worker_fields():
    sw = triage._parse_triage_json(
        '```json\n{"route":"steer_worker","ack":"ok","worker_id":"w-2","message":"narrow scope"}\n```'
    )
    assert sw == {
        "route": "steer_worker",
        "ack": "ok",
        "reply": "",
        "target_worker_id": "w-2",
        "worker_message": "narrow scope",
    }
    sp = triage._parse_triage_json(
        '{"route":"spawn_worker","ack":"ok","title":"Audit","prompt":"Check cache keys"}'
    )
    assert sp == {
        "route": "spawn_worker",
        "ack": "ok",
        "reply": "",
        "worker_title": "Audit",
        "worker_prompt": "Check cache keys",
    }
    ans = triage._parse_triage_json('{"route":"answer_now","ack":"","reply":"Sure."}')
    assert ans == {"route": "quick_reply", "ack": "", "reply": "Sure."}
    assert triage._parse_triage_json('{"route":"interrupt","ack":"Stopping.","reply":""}') == {
        "route": "interrupt",
        "ack": "Stopping.",
        "reply": "",
    }
