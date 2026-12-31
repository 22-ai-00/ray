"""Tests for Ray v0.2.28 Wave 1 Lane 2: control.py snapshots/telemetry/side-note guard & home.py updates."""
from __future__ import annotations

import json
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fake_providers import FakeChat
from freehand import session
from freehand.assistant import episodes as assistant_episodes
from freehand.assistant import home as assistant_home
from freehand.assistant import rolling
from freehand.control import Controller
from repl_driver import wait_until

_ANTI_REPEAT_ZH = (
    "以下侧通道对话已在上一轮执行期间实时答复给用户，仅用于维持主脑连续记忆；"
    "除非仍有未决事项或用户明确要求展开，否则不要在主回复里重复回答"
)
_LONG_RUNNING_KEYS = frozenset({
    "busy",
    "elapsed_s",
    "step_elapsed_s",
    "idle_s",
    "tool_name",
    "doing",
    "retrying",
    "tool_count",
    "recent_steps",
    "active_turn_text",
    "reasoning_summary",
})


def _make_controller(tmp_path: Path, name: str = "sess", *, provider: str = "openai-chat") -> Controller:
    sdir = tmp_path / name
    sdir.mkdir(parents=True, exist_ok=True)
    cfg = {"provider": provider, "model": "mock-m", "auth": "none"}
    (sdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (sdir / "prompt.md").write_text("hi", encoding="utf-8")
    return Controller(sdir, tmp_path)


# ---- 1. Side-channel writeback anti-double-reply --------------------------------------------------------------- #


def test_side_exchange_flushes_single_wrapped_note_with_anti_repeat_guidance(tmp_path):
    ctrl = _make_controller(tmp_path, "side_wrap")
    try:
        ctrl.agent.items = [{"role": "user", "content": "Run full suite"}]
        ctrl.record_side_exchange("", "   ", source="gateway:feishu")
        assert ctrl._pending_side_notes == []

        ctrl.record_side_exchange("What step are you on?", "Running unit tests now.", source="gateway:feishu")
        ctrl.record_side_exchange("Still running?", "Yep, wrapping up shortly.", source="gateway:feishu")

        # Mid-turn calls must not mutate transcript items prior to flush.
        assert len(ctrl.agent.items) == 1
        assert len(ctrl.recent_side_exchanges) == 2
        snap = ctrl.busy_context_snapshot()
        assert len(snap["recent_side_exchanges"]) == 2
        assert snap["recent_side_exchanges"][0]["route"] == "quick_reply"

        ep_store = assistant_episodes.EpisodeStore(assistant_home.episodes_db_path())
        recs = [e for e in ep_store.recent(limit=10, session_id=ctrl.dir.name) if e["epoch_id"] == 0]
        assert len(recs) == 2

        ctrl._flush_pending_side_notes()
        assert len(ctrl.agent.items) == 2
        flushed = ctrl.agent.items[-1]["content"]
        assert flushed.startswith("[harness] [Side Q&A handled while busy]")
        assert _ANTI_REPEAT_ZH in flushed
        assert "What step are you on?" in flushed
        assert "Running unit tests now." in flushed
        assert "Still running?" in flushed
        assert "Yep, wrapping up shortly." in flushed

        # Wrapped note must be excluded from rolling turn splits and recent_conversation_snapshot.
        spans, has_open = rolling.split_turns(ctrl.agent.items)
        assert not has_open and len(spans) == 1
        recent = ctrl.recent_conversation_snapshot(max_turns=3)
        assert recent == [{"role": "user", "text": "Run full suite"}]

        # Repeated flush is a no-op.
        ctrl._flush_pending_side_notes()
        assert len(ctrl.agent.items) == 2
    finally:
        ctrl.close()


def test_side_exchange_real_fakechat_turn_flushes_only_after_turn(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def _slow(_body: Any) -> dict[str, Any]:
        entered.set()
        release.wait(timeout=5.0)
        return {"content": "MAIN_DONE"}

    srv = FakeChat([_slow])
    sdir = session.create(tmp_path, interactive=True)
    cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    cfg.update({"provider": "openai-chat", "model": "mock-chat", "api_base": srv.url, "auth": "none"})
    (sdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ctrl = Controller(sdir, tmp_path)
    try:
        assert ctrl.send("Execute heavy task", source="gateway:feishu") == "started"
        assert entered.wait(timeout=5.0)
        ctrl.record_side_exchange("你在忙啥", "正在跑主任务", source="gateway:feishu")
        assert not any("[Side Q&A handled while busy]" in json.dumps(it, ensure_ascii=False)
                       for it in ctrl.agent.items)
        assert ctrl.busy_context_snapshot()["recent_side_exchanges"][0]["user"] == "你在忙啥"

        release.set()
        wait_until(lambda: not ctrl.busy, timeout=10.0)
        matches = [
            it for it in ctrl.agent.items
            if "[Side Q&A handled while busy]" in json.dumps(it, ensure_ascii=False)
        ]
        assert len(matches) == 1
        assert _ANTI_REPEAT_ZH in json.dumps(matches[0], ensure_ascii=False)
        assert ctrl.recent_conversation_snapshot(max_turns=3) == [
            {"role": "user", "text": "Execute heavy task"},
            {"role": "assistant", "text": "MAIN_DONE"},
        ]
    finally:
        release.set()
        ctrl.close()
        srv.close()


# ---- 2. recent_conversation_snapshot() ------------------------------------------------------------------------- #


def test_recent_conversation_snapshot_all_provider_shapes_and_filtering(tmp_path):
    ctrl = _make_controller(tmp_path, "snap_shapes")
    try:
        # OpenAI Responses shape
        ctrl.agent.items = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<context>sys</context>\nTurn 1 question"}],
            },
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hidden thought"}]},
            {"type": "function_call", "name": "bash", "call_id": "c1", "arguments": '{"command":"ls"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "a.py"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Working on turn 1..."}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Turn 1 final"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "[harness] internal note"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "[Side Q&A handled while busy] skip me"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<rolling-epoch-handoff>prior epoch"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": "<recalled-memory>old fact</recalled-memory>\n[channel: feishu] Turn 2 question",
                }],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Turn 2 final"}],
            },
        ]
        assert ctrl.recent_conversation_snapshot(max_turns=3) == [
            {"role": "user", "text": "Turn 1 question"},
            {"role": "assistant", "text": "Turn 1 final"},
            {"role": "user", "text": "Turn 2 question"},
            {"role": "assistant", "text": "Turn 2 final"},
        ]
        assert ctrl.recent_conversation_snapshot(max_turns=1) == [
            {"role": "user", "text": "Turn 2 question"},
            {"role": "assistant", "text": "Turn 2 final"},
        ]

        # OpenAI Chat shape
        ctrl.agent.items = [
            {"role": "user", "content": "Chat Q1"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "tool out"},
            {"role": "assistant", "content": "Chat draft"},
            {"role": "assistant", "content": "Chat A1"},
            {"role": "user", "content": "[channel: dm] Chat Q2"},
            {"role": "assistant", "content": "Chat A2"},
            {"role": "user", "content": "Chat Q3"},
            {"role": "assistant", "content": "Chat A3"},
            {"role": "user", "content": "Chat Q4"},
            {"role": "assistant", "content": "Chat A4"},
        ]
        assert ctrl.recent_conversation_snapshot(max_turns=2) == [
            {"role": "user", "text": "Chat Q3"},
            {"role": "assistant", "text": "Chat A3"},
            {"role": "user", "text": "Chat Q4"},
            {"role": "assistant", "text": "Chat A4"},
        ]

        # Anthropic shape
        ctrl.agent.items = [
            {"role": "user", "content": [{"type": "text", "text": "Claude Q1"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "private chain"},
                    {"type": "tool_use", "id": "tu1", "name": "bash", "input": {"command": "pwd"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "/work"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Claude A1"}]},
        ]
        assert ctrl.recent_conversation_snapshot(max_turns=3) == [
            {"role": "user", "text": "Claude Q1"},
            {"role": "assistant", "text": "Claude A1"},
        ]
    finally:
        ctrl.close()


def test_recent_conversation_snapshot_truncation_redaction_errors_and_concurrency(tmp_path):
    ctrl = _make_controller(tmp_path, "snap_edges")
    try:
        secret_hdr = ("Bea" + "rer ") + ("z" * 16)
        ctrl.agent.items = [
            {"role": "user", "content": f"Check auth {secret_hdr} and " + ("word " * 80)},
            {"role": "assistant", "content": "A" * 300},
        ]
        for limit in (1, 20, 240):
            res = ctrl.recent_conversation_snapshot(max_turns=3, max_chars_per_msg=limit)
            assert len(res) == 2
            assert all(len(entry["text"]) <= limit for entry in res)
        redacted = ctrl.recent_conversation_snapshot(max_turns=3, max_chars_per_msg=240)
        assert ("z" * 16) not in redacted[0]["text"]
        assert "<redacted>" in redacted[0]["text"]

        assert ctrl.recent_conversation_snapshot(max_turns=0) == []
        assert ctrl.recent_conversation_snapshot(max_turns=-2) == []
        assert ctrl.recent_conversation_snapshot(max_chars_per_msg=0) == []
        ctrl.agent.items = []
        assert ctrl.recent_conversation_snapshot() == []

        # Exception-safe fallback when agent.items raises.
        class _BrokenAgent:
            @property
            def items(self):
                raise RuntimeError("boom")

        ctrl.agent = _BrokenAgent()  # type: ignore[assignment]
        assert ctrl.recent_conversation_snapshot() == []
    finally:
        ctrl.close()

    # Concurrent read/mutate safety.
    ctrl2 = _make_controller(tmp_path, "snap_conc")
    errors: list[BaseException] = []
    stop = threading.Event()

    def _writer() -> None:
        try:
            for i in range(150):
                with ctrl2.lock:
                    ctrl2.agent.items.append({"role": "user", "content": f"Q{i}"})
                    ctrl2.agent.items.append({"role": "assistant", "content": f"A{i}"})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            stop.set()

    def _reader() -> None:
        try:
            while not stop.is_set():
                snap = ctrl2.recent_conversation_snapshot(max_turns=3, max_chars_per_msg=60)
                assert isinstance(snap, list)
                assert len(snap) <= 6
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        wt = threading.Thread(target=_writer)
        rt = threading.Thread(target=_reader)
        wt.start()
        rt.start()
        wt.join(timeout=5.0)
        rt.join(timeout=5.0)
        assert not errors
    finally:
        ctrl2.close()


# ---- 3. Long-running telemetry & long_running_snapshot() ------------------------------------------------------- #


def test_long_running_snapshot_event_lifecycle_and_concurrency(tmp_path):
    ctrl = _make_controller(tmp_path, "telemetry")
    try:
        idle = ctrl.long_running_snapshot()
        assert set(idle.keys()) == _LONG_RUNNING_KEYS
        assert idle["busy"] is False
        assert idle["elapsed_s"] == 0.0
        assert idle["step_elapsed_s"] == 0.0
        assert idle["idle_s"] == 0.0
        assert idle["tool_name"] == ""
        assert idle["doing"] is None
        assert idle["retrying"] is False
        assert idle["tool_count"] == 0
        assert idle["recent_steps"] == []
        assert idle["active_turn_text"] == ""
        assert idle["reasoning_summary"] == ""

        # Simulate an active turn.
        now = time.time()
        with ctrl.lock:
            ctrl.busy = True
            ctrl.asked_at = now - 5.0
            ctrl.last_activity_at = now - 3.0
            ctrl.active_turn_text = "Syncing dataset"

        ctrl.emit({"type": "reasoning", "delta": "Checking schema"})
        after_reason = ctrl.long_running_snapshot()
        assert ctrl.last_activity_at > now - 1.0
        assert after_reason["idle_s"] < 1.0
        assert "Checking schema" in after_reason["reasoning_summary"]

        ctrl.emit({"type": "tool_start", "name": "bash", "args": {"description": "Count rows"}})
        during_tool = ctrl.long_running_snapshot()
        assert during_tool["busy"] is True
        assert during_tool["elapsed_s"] >= 4.5
        assert during_tool["tool_name"] == "bash"
        assert ctrl.current_tool_name == "bash"
        assert ctrl.current_tool_started_at > 0.0
        assert during_tool["step_elapsed_s"] >= 0.0
        assert during_tool["tool_count"] == 1
        assert during_tool["doing"]["kind"] == "command"
        assert during_tool["recent_steps"] == ["Count rows"]

        prev_act = ctrl.last_activity_at
        time.sleep(0.02)
        ctrl.emit({"type": "tool_output", "delta": "42\n"})
        assert ctrl.last_activity_at > prev_act

        prev_act = ctrl.last_activity_at
        time.sleep(0.02)
        ctrl.emit({"type": "text", "delta": "Halfway done"})
        assert ctrl.last_activity_at > prev_act

        # tool_end must clear current_tool_* even if active_recent_steps is empty.
        with ctrl.lock:
            ctrl.active_recent_steps.clear()
        ctrl.emit({"type": "tool_end", "name": "bash", "ok": True, "status": "0.1s", "output": "42"})
        after_tool = ctrl.long_running_snapshot()
        assert after_tool["tool_name"] == ""
        assert ctrl.current_tool_name == ""
        assert ctrl.current_tool_started_at == 0.0
        assert after_tool["step_elapsed_s"] == 0.0

        # Retry lifecycle updates retrying + last_activity_at.
        prev_act = ctrl.last_activity_at
        time.sleep(0.02)
        ctrl.emit({"type": "retry", "attempt": 1, "reason": "timeout"})
        retrying = ctrl.long_running_snapshot()
        assert retrying["retrying"] is True
        assert ctrl.last_activity_at > prev_act
        ctrl.emit({"type": "retry_end"})
        assert ctrl.long_running_snapshot()["retrying"] is False

        # interrupt clears active tool fields cleanly.
        ctrl.emit({"type": "tool_start", "name": "apply_patch", "args": {"description": "Edit file"}})
        assert ctrl.current_tool_name == "apply_patch"
        ctrl.emit({"type": "interrupt"})
        assert ctrl.current_tool_name == ""
        assert ctrl.current_tool_started_at == 0.0

        # turn_end clears active tool fields cleanly.
        ctrl.emit({"type": "tool_start", "name": "bash", "args": {"command": "echo ok"}})
        ctrl.emit({"type": "turn_end", "status": "replied", "summary": ""})
        assert ctrl.current_tool_name == ""
        assert ctrl.current_tool_started_at == 0.0

        # Concurrent emit + long_running_snapshot reads stay consistent.
        errs: list[BaseException] = []
        done = threading.Event()

        def _emitter() -> None:
            try:
                for i in range(60):
                    ctrl.emit({"type": "tool_start", "name": "bash", "args": {"description": f"step {i}"}})
                    ctrl.emit({"type": "text", "delta": "x"})
                    ctrl.emit({"type": "tool_end", "name": "bash", "ok": True, "status": "ok", "output": ""})
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)
            finally:
                done.set()

        def _poller() -> None:
            try:
                while not done.is_set():
                    s = ctrl.long_running_snapshot()
                    assert set(s.keys()) == _LONG_RUNNING_KEYS
                    assert s["elapsed_s"] >= 0.0 and s["step_elapsed_s"] >= 0.0 and s["idle_s"] >= 0.0
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        et = threading.Thread(target=_emitter)
        pt = threading.Thread(target=_poller)
        et.start()
        pt.start()
        et.join(timeout=5.0)
        pt.join(timeout=5.0)
        assert not errs
    finally:
        ctrl.close()


def test_long_running_snapshot_real_fakechat_bash_turn(tmp_path):
    tool_seen = threading.Event()
    srv = FakeChat([
        {"tool_calls": [("bash", {"command": "sleep 0.25 && echo TELEM_OK", "description": "Slow check"})]},
        {"content": "DONE_TELEM"},
    ])
    sdir = session.create(tmp_path, interactive=True)
    cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    cfg.update({"provider": "openai-chat", "model": "mock-chat", "api_base": srv.url, "auth": "none"})
    (sdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ctrl = Controller(sdir, tmp_path)
    seen_snap: dict[str, Any] = {}

    def _listener(ev: dict[str, Any]) -> None:
        if ev.get("type") == "tool_start" and not seen_snap:
            seen_snap.update(ctrl.long_running_snapshot())
            tool_seen.set()

    ctrl.listeners.append(_listener)
    try:
        assert ctrl.send("Run slow check") == "started"
        assert tool_seen.wait(timeout=5.0)
        assert seen_snap["busy"] is True
        assert seen_snap["tool_name"] == "bash"
        assert seen_snap["tool_count"] == 1
        assert seen_snap["active_turn_text"] == "Run slow check"
        assert seen_snap["recent_steps"] == ["Slow check"]

        wait_until(lambda: not ctrl.busy, timeout=10.0)
        end = ctrl.long_running_snapshot()
        assert end["busy"] is False
        assert end["tool_name"] == ""
        assert end["elapsed_s"] == 0.0
        assert end["step_elapsed_s"] == 0.0
        assert end["idle_s"] == 0.0
        assert ctrl.last_activity_at == 0.0
        assert ctrl.current_tool_name == ""
        assert ctrl.current_tool_started_at == 0.0
    finally:
        ctrl.close()
        srv.close()


# ---- 4. home.py DEFAULT_SELF_MD guidance & non-overwrite ------------------------------------------------------- #


def test_default_self_md_offload_guidance_budget_and_non_overwrite(tmp_path):
    zh = assistant_home.DEFAULT_SELF_MD
    en = assistant_home.DEFAULT_SELF_MD_EN
    for prefix in ("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8."):
        assert f"\n{prefix} " in zh
        assert f"\n{prefix} " in en
    assert "轻脑常驻、重活下沉后台" in zh
    assert "ray worker spawn" in zh
    assert "拒绝客服模板腔" in zh
    assert "Stay Light in Foreground, Offload Heavy Work" in en
    assert "ray worker spawn" in en
    assert "without canned boilerplate" in en

    for lang_name, content in (("zh", zh), ("en", en)):
        root = tmp_path / f"home-{lang_name}"
        home = assistant_home.AssistantHome(root)
        home.bootstrap()
        home.self_path.write_text(content, encoding="utf-8")
        budget = home.context_budget_status()
        assert budget["any_clipped"] is False
        assert budget["near_limit_files"] == []
        assert budget["files"]["SELF.md"]["chars"] < assistant_home.DEFAULT_MAX_FILE_CHARS

    # Existing custom SELF.md is never overwritten by bootstrap().
    custom_root = tmp_path / "home-custom"
    custom_home = assistant_home.AssistantHome(custom_root)
    custom_home.bootstrap()
    custom_text = "# SELF — Custom Owner Persona\nKeep this untouched.\n"
    custom_home.self_path.write_text(custom_text, encoding="utf-8")
    custom_home.bootstrap()
    assert custom_home.self_path.read_text(encoding="utf-8") == custom_text


# ---- 5. home.py read_triage_settings() & update_triage_settings() ---------------------------------------------- #


def test_triage_settings_read_update_clamp_clear_and_validation(tmp_path):
    missing_root = tmp_path / "missing-home"
    assert assistant_home.read_triage_settings(missing_root) == {
        "profile": "",
        "model": "",
        "timeout_s": 12.0,
        "proactive_checkin_s": 180.0,
    }
    assert not missing_root.exists()

    root = tmp_path / "ray-home"
    root.mkdir(parents=True)
    cfg_path = root / "assistant.json"
    cfg_path.write_text(json.dumps({
        "canonical_session_id": "sess-keep",
        "display_mode": "clean",
        "quiet_until": 123.0,
        "triage": {"extra_keep": "yes"},
    }), encoding="utf-8")

    updated = assistant_home.update_triage_settings(
        {
            "profile": " fast-prof ",
            "model": " mini-m ",
            "timeout_s": 20.5,
            "proactive_checkin_s": 90,
        },
        home_root=root,
    )
    assert updated == {
        "profile": "fast-prof",
        "model": "mini-m",
        "timeout_s": 20.5,
        "proactive_checkin_s": 90.0,
    }
    assert assistant_home.read_triage_settings(root) == updated
    mode = stat.S_IMODE(cfg_path.stat().st_mode)
    assert mode == 0o600
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["canonical_session_id"] == "sess-keep"
    assert raw["display_mode"] == "clean"
    assert raw["quiet_until"] == 123.0
    assert raw["triage"]["extra_keep"] == "yes"

    # Clamping bounds.
    assert assistant_home.update_triage_settings({"timeout_s": 0.5}, home_root=root)["timeout_s"] == 3.0
    assert assistant_home.update_triage_settings({"timeout_s": 999.0}, home_root=root)["timeout_s"] == 45.0
    assert assistant_home.update_triage_settings({"proactive_checkin_s": 5}, home_root=root)[
        "proactive_checkin_s"
    ] == 15.0
    assert assistant_home.update_triage_settings({"proactive_checkin_s": 2400}, home_root=root)[
        "proactive_checkin_s"
    ] == 1800.0
    for off_val in (0, -3, False, "off", "disabled", "none", "false"):
        assert assistant_home.update_triage_settings({"proactive_checkin_s": off_val}, home_root=root)[
            "proactive_checkin_s"
        ] == 0.0

    # Clearing keys resets defaults; removing all keys drops empty "triage" object.
    assistant_home.update_triage_settings({"profile": "", "model": None}, home_root=root)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "profile" not in raw["triage"] and "model" not in raw["triage"]
    assert raw["triage"]["timeout_s"] == 45.0
    assert raw["triage"]["proactive_checkin_s"] == 0.0

    raw.pop("triage", None)
    cfg_path.write_text(json.dumps({**raw, "triage": {"profile": "p1", "timeout_s": 9.0}}), encoding="utf-8")
    cleared = assistant_home.update_triage_settings({"profile": None, "timeout_s": ""}, home_root=root)
    assert cleared == {"profile": "", "model": "", "timeout_s": 12.0, "proactive_checkin_s": 180.0}
    assert "triage" not in json.loads(cfg_path.read_text(encoding="utf-8"))

    # Corrupt persisted values normalize safely on read.
    cfg_path.write_text(json.dumps({
        "canonical_session_id": "sess-keep",
        "triage": {"profile": 42, "model": ["x"], "timeout_s": "bad", "proactive_checkin_s": True},
    }), encoding="utf-8")
    assert assistant_home.read_triage_settings(root) == {
        "profile": "",
        "model": "",
        "timeout_s": 12.0,
        "proactive_checkin_s": 180.0,
    }

    # Invalid update payloads raise ValueError without modifying assistant.json.
    before = cfg_path.read_text(encoding="utf-8")
    for bad_update in (
        "not-a-dict",
        {"profile": True},
        {"model": False},
        {"timeout_s": "abc"},
        {"timeout_s": True},
        {"timeout_s": float("inf")},
        {"timeout_s": float("nan")},
        {"proactive_checkin_s": "abc"},
        {"proactive_checkin_s": True},
        {"proactive_checkin_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            assistant_home.update_triage_settings(bad_update, home_root=root)  # type: ignore[arg-type]
    assert cfg_path.read_text(encoding="utf-8") == before


def test_side_exchange_helper_handles_broken_agent_safely(tmp_path):
    ctrl = _make_controller(tmp_path, "side_err")
    try:
        ctrl.record_side_exchange("q", "a", source="gateway:feishu")

        def _boom(_t: str) -> None:
            raise RuntimeError("boom")

        ctrl.agent = SimpleNamespace(append_note=_boom)  # type: ignore[assignment]
        ctrl._flush_pending_side_notes()
        assert ctrl._pending_side_notes == []
    finally:
        ctrl.close()


def test_await_turn_reply_semantics_and_cleanup():
    import threading
    from freehand.control import await_turn_reply

    class _FakeCtrl:
        def __init__(self, events=None, *, busy=True, raise_on_send=False):
            self.lock = threading.RLock()
            self.listeners = []
            self.busy = busy
            self._events = list(events or ())
            self._raise_on_send = raise_on_send
            self.sent_kwargs = None

        def send(self, prompt, **kwargs):
            self.sent_kwargs = {"prompt": prompt, **kwargs}
            if self._raise_on_send:
                raise RuntimeError("send failed")
            for ev in self._events:
                with self.lock:
                    for fn in list(self.listeners):
                        fn(ev)

    # 1. Multi-step turn returns final step text, status, and turn_end event, and detaches listener.
    c1 = _FakeCtrl([
        {"type": "user", "source": "s1"},
        {"type": "text", "delta": "draft "},
        {"type": "model_call"},
        {"type": "text", "delta": "final "},
        {"type": "text", "delta": "answer"},
        {"type": "turn_end", "source": "s1", "status": "replied", "summary": "ignored", "failover_notice": "n"},
    ])
    r1 = await_turn_reply(c1, "hi", source="s1", mode="queue", origin={"platform": "feishu", "chat_id": "c"})
    assert r1.status == "replied"
    assert r1.reply == "final answer"
    assert r1.turn_end is not None and r1.turn_end["failover_notice"] == "n"
    assert c1.sent_kwargs == {"prompt": "hi", "mode": "queue", "source": "s1",
                              "origin": {"platform": "feishu", "chat_id": "c"}}
    assert c1.listeners == []

    # 2. Fallback to turn_end summary when no text was emitted.
    c2 = _FakeCtrl([
        {"type": "user", "source": "s2"},
        {"type": "turn_end", "source": "s2", "status": "done", "summary": "summary-only"},
    ])
    r2 = await_turn_reply(c2, "run", source="s2")
    assert r2.status == "done" and r2.reply == "summary-only" and r2.summary == "summary-only"
    assert c2.listeners == []

    # 3. Idle breaks cleanly and detaches listener.
    c3 = _FakeCtrl([{"type": "idle"}])
    r3 = await_turn_reply(c3, "run", source="s3")
    assert r3.status == "" and r3.reply == "" and r3.turn_end is None
    assert c3.listeners == []

    # 4. stop_check and timeout_s break cleanly and detach listener.
    c4 = _FakeCtrl([], busy=True)
    r4 = await_turn_reply(c4, "run", source="s4", stop_check=lambda: True)
    assert r4.status == "" and r4.turn_end is None and c4.listeners == []
    r5 = await_turn_reply(c4, "run", source="s5", timeout_s=0.05, poll_timeout_s=0.05)
    assert r5.status == "" and r5.turn_end is None and c4.listeners == []

    # 5. Exception in controller.send() still detaches listener.
    c6 = _FakeCtrl(raise_on_send=True)
    with pytest.raises(RuntimeError, match="send failed"):
        await_turn_reply(c6, "run", source="s6")
    assert c6.listeners == []
