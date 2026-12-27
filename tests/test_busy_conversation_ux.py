"""Regression tests for natural, non-robotic busy-turn conversations."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fake_providers import FakeChat
from freehand.assistant import sub_bridge
from freehand.control import Controller
from freehand.gateway import triage
from freehand.gateway.manager import GatewayManager, _DeliveryStream
from freehand.gateway.security import ChannelStore
from freehand.gateway.types import InboundMessage, OutboundMessage
from repl_driver import wait_until

_OLD_BOILERPLATE = "👌 收到，已补充进当前任务（正在执行中，下一步会按此处理）。"


class _FakeAdapter:
    def __init__(self, platform: str = "feishu", *, live_turn_card: bool = True) -> None:
        self.platform = platform
        self.max_message_chars = 3800
        self.supports_edit = True
        self.supports_live_turn_card = live_turn_card
        self.thinking_emoji = "Typing"
        self.lock = threading.Lock()
        self.sent: list[OutboundMessage] = []
        self.cards_created: list[dict[str, Any]] = []
        self.cards_updated: list[dict[str, Any]] = []
        self.unreactions: list[tuple[str, str, str, str]] = []
        self._seq = 0

    def start(self, _on_message) -> None:
        return None

    def stop(self) -> None:
        return None

    def send(self, msg: OutboundMessage) -> str:
        with self.lock:
            self._seq += 1
            self.sent.append(msg)
            return f"out-{self._seq}"

    def edit(self, _chat_id: str, _message_id: str, _text: str) -> bool:
        return True

    def delete(self, _chat_id: str, _message_id: str) -> bool:
        return True

    def react(self, _chat_id: str, _message_id: str, _emoji: str) -> bool:
        return True

    def last_reaction_id(self, msg_id: str, _emoji: str = "") -> str:
        return f"rid-{msg_id}"

    def unreact(self, chat_id: str, message_id: str, emoji: str = "", reaction_id: str = "") -> bool:
        with self.lock:
            self.unreactions.append((chat_id, message_id, emoji, reaction_id))
        return True

    def create_turn_card(self, _chat_id: str, initial_text: str = "", **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            self._seq += 1
            handle = {"message_id": f"card-{self._seq}", "mode": "cardkit"}
            self.cards_created.append({"handle": handle, "initial_text": initial_text, **kwargs})
            return handle

    def update_turn_card(self, handle: dict[str, Any], live_md: str, **kwargs: Any) -> bool:
        with self.lock:
            self.cards_updated.append({"handle": handle, "live_md": live_md, **kwargs})
        return True

    def finalize_cot_card(self, handle: dict[str, Any], **kwargs: Any) -> bool:
        with self.lock:
            self.cards_updated.append({"handle": handle, "final": True, **kwargs})
        return True

    def status(self) -> dict[str, str]:
        return {"platform": self.platform, "state": "connected"}


class _FakeController:
    def __init__(self, sdir: Path, *, busy: bool = True, tool_count: int = 2) -> None:
        self.dir = sdir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.listeners: list[Any] = []
        self.busy = busy
        self.retry: dict[str, Any] | None = None
        self.asked_at = time.time() - 18.0
        self.active_turn_text = "整理网关重连与卡片更新日志"
        self.active_tool_count = tool_count
        self.active_recent_steps = ["pytest -q tests/test_gateway.py [ok]"]
        self.active_reasoning_summary = "正在核对重连超时与状态卡片刷新时机"
        self.doing: dict[str, Any] | None = {"kind": "command", "text": "pytest -q tests/test_gateway.py"}
        self.recent_side_exchanges: list[dict[str, str]] = []
        self.agent = SimpleNamespace(cfg={"provider": "openai-chat", "model": "mock-m"})
        self.sent_calls: list[dict[str, Any]] = []
        self.side_exchanges: list[tuple[str, str, str]] = []
        self.send_outcome = "queued" if busy else "started"

    def send(
        self,
        text: str,
        images: list[tuple[str, bytes]] | None = None,
        mode: str = "steer",
        *,
        source: str = "",
        origin: dict[str, str] | None = None,
    ) -> str:
        with self.lock:
            self.sent_calls.append({
                "text": text,
                "images": list(images or []),
                "mode": mode,
                "source": source,
                "origin": dict(origin) if origin else None,
            })
        return self.send_outcome

    def record_side_exchange(self, user_text: str, reply_text: str, *, source: str = "") -> None:
        with self.lock:
            self.side_exchanges.append((user_text, reply_text, source))
            self.recent_side_exchanges.append({"user": user_text, "reply": reply_text, "route": "quick_reply"})

    def busy_context_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "turn_text": self.active_turn_text,
                "tool_count": self.active_tool_count,
                "recent_steps": list(self.active_recent_steps),
                "doing": dict(self.doing) if self.doing else None,
                "reasoning": self.active_reasoning_summary,
                "draft_text": "",
                "recent_side_exchanges": [dict(x) for x in self.recent_side_exchanges[-5:]],
                "asked_at": self.asked_at,
            }


class _StubHub:
    def __init__(self, ctrl: Any) -> None:
        self.controllers = {ctrl.dir.name: ctrl}
        self._ctrl = ctrl

    def ensure_assistant_session(self) -> Any:
        return self._ctrl

    def controller(self, _sid: str) -> Any:
        return self._ctrl

    def expand(self, _ctrl: Any, text: str) -> str:
        return text


def _setup_busy_gw(
    tmp_path: Path,
    monkeypatch,
    *,
    lang: str = "zh",
    triage_fn: Any = None,
    busy: bool = True,
    tool_count: int = 2,
):
    monkeypatch.setenv("RAY_LANG", lang)
    sdir = tmp_path / f"sess_{lang}"
    ctrl = _FakeController(sdir, busy=busy, tool_count=tool_count)
    adapter = _FakeAdapter("feishu", live_turn_card=True)
    store = ChannelStore(tmp_path / "ch.json")
    store.allow_owner("feishu", "ou_owner")
    store.set_adapter_config("feishu", {"bot_open_id": "ou_self", "peer_bot_open_ids": ["ou_peer"]})
    store.bind_chat("feishu", "oc_group", "canonical")
    gw = GatewayManager(_StubHub(ctrl), store=store, adapters={"feishu": adapter}, triage_fn=triage_fn)
    key = (sdir.name, "feishu", "oc_dm")
    stream = _DeliveryStream(gw, key, ctrl, adapter, "oc_dm", "om_init")
    stream.started_at = time.monotonic() - 18.0
    gw._deliveries[key] = stream
    stream.start()
    return gw, ctrl, adapter, stream


def _cot_texts(adapter: _FakeAdapter) -> str:
    return "\n".join(str(c.get("process_md") or "") for c in (adapter.cards_created + adapter.cards_updated))


def test_screenshot_repro_two_messages_with_failing_triage(tmp_path, monkeypatch):
    def _boom(*_a, **_kw):
        raise RuntimeError("triage upstream down")

    gw, ctrl, adapter, _stream = _setup_busy_gw(tmp_path, monkeypatch, lang="zh", triage_fn=_boom)
    try:
        r1 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="你在干什么", message_id="om_1",
        ))
        assert r1["status"] == "triaging"
        wait_until(lambda: len(adapter.sent) == 1, timeout=3.0)
        reply1 = adapter.sent[0].text
        assert reply1 != _OLD_BOILERPLATE
        assert "已补充进当前任务" not in reply1
        assert "整理网关重连" in reply1 or "pytest" in reply1
        assert ctrl.sent_calls == []
        assert "已听取补充" not in _cot_texts(adapter)

        r2 = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="我问你在干什么，你给我加到任务里干啥？", message_id="om_2",
        ))
        assert r2["status"] == "triaging"
        wait_until(lambda: len(adapter.sent) == 2, timeout=3.0)
        reply2 = adapter.sent[1].text
        assert reply2 != _OLD_BOILERPLATE
        assert reply2 != reply1
        assert "已补充进当前任务" not in reply2
        assert "不会加进任务" in reply2 or "塞进当前任务" in reply2
        assert ctrl.sent_calls == []
        assert "已听取补充" not in _cot_texts(adapter)
    finally:
        gw.stop()


def test_status_query_fast_path_retrying_and_under_4s(tmp_path, monkeypatch):
    gw, ctrl, adapter, stream = _setup_busy_gw(tmp_path, monkeypatch, lang="zh", triage_fn=None, tool_count=0)
    ctrl.asked_at = time.time() - 1.0
    stream.started_at = time.monotonic() - 1.0
    ctrl.retry = {"attempt": 2, "reason": "timeout"}
    ctrl.agent = SimpleNamespace(cfg={"provider": "openai-chat", "model": "mock", "api_base": "http://127.0.0.1:9"})
    try:
        res = gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="你在干什么", message_id="om_fast",
        ))
        assert res["status"] == "triaging"
        wait_until(lambda: len(adapter.sent) == 1, timeout=3.0)
        assert "重试模型连接" in adapter.sent[0].text
        assert ctrl.sent_calls == []
        assert "已听取补充" not in _cot_texts(adapter)
    finally:
        gw.stop()


def test_post_llm_guard_blocks_confused_steer_on_status_and_complaint(tmp_path, monkeypatch):
    gw, ctrl, adapter, _stream = _setup_busy_gw(
        tmp_path,
        monkeypatch,
        lang="zh",
        triage_fn=lambda *_a, **_kw: {"route": "steer", "ack": _OLD_BOILERPLATE, "reply": ""},
    )
    try:
        for idx, text in enumerate(("到哪一步了？", "我问你在干什么，你给我加到任务里干啥？"), start=1):
            res = gw.handle_inbound(InboundMessage(
                platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
                text=text, message_id=f"om_g{idx}",
            ))
            assert res["status"] == "triaging"
            wait_until(lambda n=idx: len(adapter.sent) == n, timeout=3.0)
        assert ctrl.sent_calls == []
        assert adapter.sent[0].text != adapter.sent[1].text
        assert _OLD_BOILERPLATE not in (adapter.sent[0].text, adapter.sent[1].text)
        assert "已听取补充" not in _cot_texts(adapter)
    finally:
        gw.stop()


def test_consecutive_busy_exchanges_pass_history_and_vary_replies(tmp_path, monkeypatch):
    seen_histories: list[list[dict[str, str]]] = []

    def _triage(_ctrl, _text, **kw):
        seen_histories.append(list(kw.get("recent_side_exchanges") or []))
        return None

    gw, ctrl, adapter, _stream = _setup_busy_gw(tmp_path, monkeypatch, lang="zh", triage_fn=_triage)
    try:
        for idx, msg in enumerate(("进展怎么样？", "还在跑吗？", "到底好了没？"), start=1):
            gw.handle_inbound(InboundMessage(
                platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
                text=msg, message_id=f"om_c{idx}",
            ))
            wait_until(lambda n=idx: len(adapter.sent) == n, timeout=3.0)
        assert len(seen_histories) == 3
        assert seen_histories[0] == []
        assert len(seen_histories[1]) == 1 and "进展怎么样" in seen_histories[1][0]["user"]
        assert len(seen_histories[2]) == 2
        assert adapter.sent[0].text != adapter.sent[1].text
        assert adapter.sent[1].text != adapter.sent[2].text
        assert ctrl.sent_calls == []
    finally:
        gw.stop()


def test_genuine_steer_defer_and_question_fallback(tmp_path, monkeypatch):
    decisions: list[Any] = [
        {"route": "steer", "ack": "", "reply": ""},
        {"route": "defer", "ack": "", "reply": ""},
        None,
    ]

    def _triage(*_a, **_kw):
        return decisions.pop(0)

    gw, ctrl, adapter, _stream = _setup_busy_gw(tmp_path, monkeypatch, lang="zh", triage_fn=_triage)
    try:
        # 1. Genuine supplement -> steer with steered_note and concise natural ack.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="顺便把英文版也改一下", message_id="om_s1",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 1 and len(adapter.sent) == 1, timeout=3.0)
        assert ctrl.sent_calls[0]["mode"] == "steer"
        assert adapter.sent[0].text != _OLD_BOILERPLATE
        assert "英文版" in adapter.sent[0].text
        wait_until(lambda: "已听取补充：顺便把英文版也改一下" in _cot_texts(adapter), timeout=3.0)

        # 2. Separate heavy task -> defer (queue), no steered_note.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="帮我新建一个独立报表脚本并跑全量导出", message_id="om_d1",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 2 and len(adapter.sent) == 2, timeout=3.0)
        assert ctrl.sent_calls[1]["mode"] == "queue"
        assert "新建一个独立报表脚本" not in _cot_texts(adapter)

        # 3. Unrelated question on LLM failure -> defer (NEVER steer, NEVER steered_note).
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="顺便问下 Docker 镜像怎么瘦身？", message_id="om_q1",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 3 and len(adapter.sent) == 3, timeout=3.0)
        assert ctrl.sent_calls[2]["mode"] == "queue"
        assert "Docker" not in _cot_texts(adapter)
        assert "已补充进当前任务" not in adapter.sent[2].text
        assert "问题" in adapter.sent[2].text
    finally:
        gw.stop()


def test_reasoning_json_parsing_and_provider_cfg_sanitization(tmp_path):
    raw_think = (
        '<think>Maybe {"route":"steer","ack":"wrong"} or not?</think>\n'
        '```json\n{"route":"answer_now","ack":"","reply":"自然回复"}\n```'
    )
    assert triage._parse_triage_json(raw_think) == {"route": "quick_reply", "ack": "", "reply": "自然回复"}

    unrelated_brace = 'note {foo: 1} then {"other": 2} and {"route":"defer","ack":"先记下","reply":""}'
    assert triage._parse_triage_json(unrelated_brace) == {"route": "defer", "ack": "先记下", "reply": ""}

    # Reasoning field fallback via real FakeChat when content is empty.
    srv = FakeChat([{"content": "", "reasoning": '{"route":"quick_reply","ack":"","reply":"从思考提取"}'}])
    try:
        ctrl = SimpleNamespace(
            dir=tmp_path / "r-sess",
            agent=SimpleNamespace(cfg={"provider": "openai-chat", "model": "mock-r", "api_base": srv.url}),
        )
        out = triage.classify_and_maybe_reply(ctrl, "能给我解释下这个概念吗", timeout_s=5.0)
        assert out == {"route": "quick_reply", "ack": "", "reply": "从思考提取"}
    finally:
        srv.close()

    # Conflicting request_extra keys stripped; Copilot omits max_output_tokens & request_extra.
    noisy_cfg = {
        "provider": "openai-chat",
        "model": "m",
        "request_extra": {"tools": [1], "response_format": {"type": "json_object"}, "temperature": 0.2},
    }
    sanitized = triage._build_triage_agent_cfg(noisy_cfg, str(tmp_path), timeout_s=7.5)
    assert sanitized["max_output_tokens"] == 2048
    assert sanitized["mid_turn_steering"] == "off"
    assert sanitized["stream_idle_timeout_ms"] == 7500
    assert "tools" not in sanitized["request_extra"]
    assert "response_format" not in sanitized["request_extra"]
    assert sanitized["request_extra"]["temperature"] == 0.2

    cop = triage._build_triage_agent_cfg(
        {"provider": "copilot", "model": "auto", "max_output_tokens": 500, "request_extra": {"x": 1}},
        str(tmp_path),
        timeout_s=5.0,
    )
    assert "max_output_tokens" not in cop
    assert "request_extra" not in cop


def test_triage_failure_logs_are_redacted_and_bridge_guards_work(tmp_path, caplog, monkeypatch):
    fake_secret = "sk-" + "dummy" * 4
    private_text = "我的私密备注XYZ999"
    ctrl = _FakeController(tmp_path / "log-sess")
    caplog.set_level(logging.WARNING, logger="freehand.gateway.triage")

    def _err(_prompt: str) -> str:
        raise RuntimeError(f"upstream failed with {fake_secret}")

    assert triage.classify_and_maybe_reply(ctrl, private_text, timeout_s=2.0, runner=_err) is None
    assert triage.classify_and_maybe_reply(
        ctrl, private_text, timeout_s=2.0, runner=lambda _p: "not valid json at all"
    ) is None
    assert triage.classify_and_maybe_reply(
        ctrl, private_text, timeout_s=0.08, runner=lambda _p: (time.sleep(0.5) or "")
    ) is None

    joined = "\n".join(r.getMessage() for r in caplog.records)
    assert "provider_error" in joined
    assert "parse_failed" in joined
    assert "timeout" in joined
    assert fake_secret not in joined
    assert private_text not in joined

    # sub_bridge._resolve_bridge_timeout_s clamps cleanly.
    assert sub_bridge._resolve_bridge_timeout_s({"freehand_bridge": {"timeout_s": 9.0}}, 180.0) == 9.0
    assert sub_bridge._resolve_bridge_timeout_s({"freehand_bridge": {"timeout_s": 999.0}}, 180.0) == 180.0
    assert sub_bridge._resolve_bridge_timeout_s({"freehand_bridge": {"timeout_s": True}}, 180.0) == 180.0
    assert sub_bridge._resolve_bridge_timeout_s({}, 180.0) == 180.0

    # _BRIDGE_TRIAGE_SEM fail-fast when saturated.
    bridge_ctrl = SimpleNamespace(
        dir=tmp_path / "b-sess",
        agent=SimpleNamespace(cfg={
            "provider": "openai-chat",
            "model": "agy-sub/default",
            "profile_auth": "subscription_bridge",
            "api_base": "http://127.0.0.1:18790/api/bridge/v1",
        }),
    )
    caplog.clear()
    acquired = [triage._BRIDGE_TRIAGE_SEM.acquire(blocking=False) for _ in range(2)]
    try:
        assert all(acquired)
        assert triage.classify_and_maybe_reply(bridge_ctrl, "能解释一下吗", timeout_s=2.0) is None
        assert any("bridge_busy" in r.getMessage() for r in caplog.records)
    finally:
        for ok in acquired:
            if ok:
                triage._BRIDGE_TRIAGE_SEM.release()


def test_peer_bot_keeps_isolation_and_english_natural_copy(tmp_path, monkeypatch):
    gw, ctrl, adapter, _stream = _setup_busy_gw(
        tmp_path, monkeypatch, lang="en", triage_fn=lambda *_a, **_kw: None
    )
    try:
        # Peer bot sending status query must NOT trigger human fast-path; fails back to defer/queue.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_group", sender_id="ou_peer", is_dm=False,
            text="what are you doing?", mentioned_bot=True, is_bot=True, sender_name="PeerBot",
            message_id="om_peer_q",
        ))
        wait_until(lambda: len(ctrl.sent_calls) == 1, timeout=3.0)
        assert ctrl.sent_calls[0]["mode"] == "queue"
        assert "[Peer bot @mention | PeerBot]" in ctrl.sent_calls[0]["text"]

        # Human English status query + complaint stay natural and non-repeating.
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="what are you doing?", message_id="om_en1",
        ))
        wait_until(lambda: len(adapter.sent) >= 2, timeout=3.0)
        gw.handle_inbound(InboundMessage(
            platform="feishu", chat_id="oc_dm", sender_id="ou_owner", is_dm=True,
            text="why did you add that to the task?", message_id="om_en2",
        ))
        wait_until(lambda: len(adapter.sent) >= 3, timeout=3.0)
        en_replies = [m.text for m in adapter.sent[-2:]]
        assert en_replies[0] != en_replies[1]
        assert "won't add this" in en_replies[1] or "out of the task" in en_replies[1] or "folded" in en_replies[1]
        assert len(ctrl.sent_calls) == 1
    finally:
        gw.stop()


def test_controller_tracks_reasoning_steps_and_side_exchanges(tmp_path):
    sdir = tmp_path / "ctrl_sess"
    sdir.mkdir()
    (sdir / "config.json").write_text('{"provider":"openai-chat","model":"mock-m","auth":"none"}', encoding="utf-8")
    (sdir / "prompt.md").write_text("hi", encoding="utf-8")
    ctrl = Controller(sdir, tmp_path)
    try:
        ctrl.emit({"type": "model_call", "turn": 1})
        ctrl.emit({"type": "reasoning", "delta": "Checking reconnect timeout"})
        ctrl.emit({"type": "tool_start", "name": "bash", "args": {"description": "Run gateway tests"}})
        ctrl.emit({
            "type": "tool_end",
            "name": "bash",
            "ok": False,
            "status": "exit 1",
            "output": "AssertionError: boom",
        })
        ctrl.record_side_exchange("你在干什么", "正在跑测试", source="gateway:feishu")
        snap = ctrl.busy_context_snapshot()
        assert "Checking reconnect timeout" in snap["reasoning"]
        assert snap["tool_count"] == 1
        assert snap["recent_steps"] and "Run gateway tests" in snap["recent_steps"][0]
        assert "exit 1" in snap["recent_steps"][0]
        assert len(snap["recent_side_exchanges"]) == 1
        assert snap["recent_side_exchanges"][0]["route"] == "quick_reply"
    finally:
        ctrl.close()
